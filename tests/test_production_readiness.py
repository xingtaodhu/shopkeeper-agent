"""
生产级能力升级全链路行为测试套件（HTTP / SSE 主接缝）

覆盖 Tickets 01–05 的核心端到端行为，仅在系统外边界注入测试替身。
"""

from __future__ import annotations

import asyncio
import contextlib
import json
from contextlib import asynccontextmanager
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from app.agent.llm_gateway import CircuitBreaker, LLMGateway, ProviderEntry
from app.api.dependencies import get_query_service
from app.conf.app_config import (
    CircuitBreakerConfig,
    LLMProviderConfig,
    LLMTimeoutConfig,
    SQLSecurityConfig,
)
from app.core.sql_security import SQLSecurityGuard
from app.repositories.mysql.dw.dw_mysql_repository import DWMySQLRepository
from app.services.query_service import QueryService
from main import app
from tests.test_intent_and_observability import (
    FakeColumnQdrantRepository,
    FakeDWRepository,
    FakeMetaRepository,
    FakeMetricQdrantRepository,
    FakeValueESRepository,
    InMemoryObservabilitySink,
    ScriptedFakeLLM,
    parse_sse_events,
)


class FakeBatchEmbeddingClient:
    """支持 aembed_documents 批处理的 Embedding 测试替身"""

    def __init__(self) -> None:
        self.batch_calls: list[list[str]] = []

    async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
        self.batch_calls.append(list(texts))
        return [[0.1, 0.2, 0.3] for _ in texts]

    async def aembed_query(self, text: str) -> list[float]:
        return [0.1, 0.2, 0.3]


class RaisingScriptedLLM(BaseChatModel):
    """可按规则抛出指定异常（如 429/401/Timeout）或返回响应的假大模型"""

    handlers: list[tuple[str, Any]] = []
    calls: list[str] = []

    @property
    def _llm_type(self) -> str:
        return "raising-scripted-llm"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        prompt_text = "\n".join(str(m.content) for m in messages)
        self.calls.append(prompt_text)
        for marker, action in self.handlers:
            if marker in prompt_text:
                if callable(action):
                    res = action(prompt_text)
                    if isinstance(res, Exception):
                        raise res
                    content = str(res)
                elif isinstance(action, Exception):
                    raise action
                else:
                    content = str(action)
                return ChatResult(
                    generations=[
                        ChatGeneration(
                            message=AIMessage(
                                content=content,
                                usage_metadata={
                                    "input_tokens": 50,
                                    "output_tokens": 20,
                                    "total_tokens": 70,
                                },
                            )
                        )
                    ]
                )
        raise AssertionError(f"RaisingScriptedLLM 未匹配: {prompt_text[:150]}")

    async def _agenerate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        return self._generate(messages, stop=stop, run_manager=run_manager, **kwargs)


class FakeHTTPStatusError(Exception):
    def __init__(self, status_code: int, message: str, retry_after: str | None = None):
        super().__init__(message)
        self.status_code = status_code
        self.headers = {"Retry-After": retry_after} if retry_after else {}


def _mount_gateway_service(
    *,
    gateway: LLMGateway,
    dw_repo: FakeDWRepository | None = None,
    sink: InMemoryObservabilitySink | None = None,
):
    meta_repo = FakeMetaRepository()
    dw = dw_repo or FakeDWRepository()
    col_repo = FakeColumnQdrantRepository(meta_repo)
    metric_repo = FakeMetricQdrantRepository(meta_repo)
    es_repo = FakeValueESRepository()
    embedding = FakeBatchEmbeddingClient()
    obs = sink or InMemoryObservabilitySink()

    def _override():
        return QueryService(
            meta_mysql_repository=meta_repo,
            embedding_client=embedding,
            dw_mysql_repository=dw,
            column_qdrant_repository=col_repo,
            metric_qdrant_repository=metric_repo,
            value_es_repository=es_repo,
            llm_gateway=gateway,
            observability_sink=obs,
        )

    app.dependency_overrides[get_query_service] = _override
    return {
        "meta_repo": meta_repo,
        "dw_repo": dw,
        "embedding": embedding,
        "sink": obs,
    }


@pytest.fixture(autouse=True)
def _cleanup_overrides():
    yield
    app.dependency_overrides.clear()


# =============================================================================
# Ticket 01: 统一 LLM 韧性网关（结构化纠错、降级、429/切备、批量 Embedding）
# =============================================================================


@pytest.mark.asyncio
async def test_gateway_repairs_invalid_json_and_degrades_safely():
    # filter_table 先返回幻觉字段触发 1 次纠错重试并成功恢复；
    # recall_value 连续输出非 JSON 触发降级（回退基础分词，不阻断主链路）
    filter_attempts = {"n": 0}

    def _filter_table_handler(prompt: str) -> str:
        filter_attempts["n"] += 1
        if filter_attempts["n"] == 1:
            return json.dumps({"fact_order": ["hallucinated_col"]})
        assert "hallucinated_col" in prompt
        return json.dumps({"fact_order": ["order_amount"], "dim_region": ["region_name"]})

    llm = RaisingScriptedLLM(
        handlers=[
            ("意图识别", json.dumps({"intent": "data_query"})),
            ("字段语义", json.dumps(["order_amount", "region_name"])),
            ("指标概念", json.dumps(["GMV"])),
            ("字段值层面", "NOT_JSON_AT_ALL"),
            ("候选表及字段信息", _filter_table_handler),
            ("候选指标信息", json.dumps(["GMV"])),
            ("数据边界核查", json.dumps({"action": "proceed"})),
            ("资深的数据库专家", "```sql\nSELECT region_name, SUM(order_amount) AS gmv FROM fact_order GROUP BY region_name\n```"),
        ]
    )
    gw = LLMGateway.from_model(llm)
    deps = _mount_gateway_service(gateway=gw)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://testserver"
    ) as client:
        resp = await client.post("/api/query", json={"query": "统计华北地区销售总额"})

    assert resp.status_code == 200
    events = parse_sse_events(resp.text)
    result_events = [e for e in events if e.get("type") == "result"]
    assert len(result_events) == 1
    assert filter_attempts["n"] == 2
    assert len(deps["embedding"].batch_calls) >= 2  # recall_column 与 recall_metric 批量请求

    trace = [e for e in events if e.get("type") == "trace"][0]
    assert "recall_value" in trace["degraded_nodes"]


@pytest.mark.asyncio
async def test_gateway_429_retry_circuit_breaker_failover_and_status_notice():
    # 主通道连续返回 429 触发退避重试并熔断，自动切换至备用通道并下发 status_notice
    primary_llm = RaisingScriptedLLM(
        handlers=[
            ("", FakeHTTPStatusError(429, "Rate limit exceeded", retry_after="0.01")),
        ]
    )
    backup_llm = ScriptedFakeLLM(
        rules=[
            ("意图识别", json.dumps({"intent": "data_query"})),
            ("字段语义", json.dumps(["order_amount"])),
            ("指标概念", json.dumps(["GMV"])),
            ("字段值层面", json.dumps(["华北"])),
            ("候选表及字段信息", json.dumps({"fact_order": ["order_amount"], "dim_region": ["region_name"]})),
            ("候选指标信息", json.dumps(["GMV"])),
            ("数据边界核查", json.dumps({"action": "proceed"})),
            ("资深的数据库专家", "SELECT region_name, SUM(order_amount) AS total_sales FROM fact_order GROUP BY region_name"),
        ]
    )

    primary_entry = ProviderEntry(
        config=LLMProviderConfig(
            name="primary-ds",
            max_retries=1,
            timeout_sec=LLMTimeoutConfig(fast=5.0, strong=5.0),
            circuit_breaker=CircuitBreakerConfig(failure_threshold=1, recovery_timeout_sec=30.0),
        ),
        fast_model=primary_llm,
        strong_model=primary_llm,
        breaker=CircuitBreaker(failure_threshold=1, recovery_timeout_sec=30.0),
    )
    backup_entry = ProviderEntry(
        config=LLMProviderConfig(
            name="backup-gw",
            max_retries=1,
            timeout_sec=LLMTimeoutConfig(fast=5.0, strong=5.0),
            circuit_breaker=CircuitBreakerConfig(failure_threshold=3, recovery_timeout_sec=30.0),
        ),
        fast_model=backup_llm,
        strong_model=backup_llm,
        breaker=CircuitBreaker(failure_threshold=3, recovery_timeout_sec=30.0),
    )

    gw = LLMGateway([primary_entry, backup_entry])
    _mount_gateway_service(gateway=gw)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://testserver"
    ) as client:
        resp = await client.post("/api/query", json={"query": "统计华北销售总额"})

    assert resp.status_code == 200
    events = parse_sse_events(resp.text)
    notices = [e for e in events if e.get("type") == "status_notice"]
    assert any("退避重试" in n["message"] for n in notices)
    assert any("backup-gw" in n["message"] for n in notices)
    assert primary_entry.breaker.state == "open"
    assert any(e.get("type") == "result" for e in events)


@pytest.mark.asyncio
async def test_gateway_401_fails_fast_without_retry():
    calls = {"n": 0}

    def _auth_fail(_prompt: str) -> Any:
        calls["n"] += 1
        return FakeHTTPStatusError(401, "Invalid API key")

    primary_llm = RaisingScriptedLLM(handlers=[("", _auth_fail)])
    gw = LLMGateway.from_model(primary_llm, max_retries=3)
    _mount_gateway_service(gateway=gw)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://testserver"
    ) as client:
        resp = await client.post("/api/query", json={"query": "统计华北销售总额"})

    assert resp.status_code == 200
    events = parse_sse_events(resp.text)
    errors = [e for e in events if e.get("type") == "error"]
    assert len(errors) == 1
    assert errors[0]["error_category"] == "auth_or_bad_request"
    assert calls["n"] == 1


# =============================================================================
# Ticket 02: 全链路前后端真中断取消（含 MySQL KILL QUERY 与观测隔离）
# =============================================================================


@pytest.mark.asyncio
async def test_explicit_cancel_aborts_slow_llm_and_records_cancelled_outcome():
    in_llm = asyncio.Event()
    subsequent_called = {"v": False}

    class SlowFakeLLM(BaseChatModel):
        @property
        def _llm_type(self) -> str:
            return "slow-fake-llm"

        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            raise NotImplementedError

        async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):
            prompt = "\n".join(str(m.content) for m in messages)
            if "意图识别" in prompt:
                in_llm.set()
                await asyncio.sleep(10)
            subsequent_called["v"] = True
            return ChatResult(
                generations=[ChatGeneration(message=AIMessage(content="{}"))]
            )

    sink = InMemoryObservabilitySink()
    gw = LLMGateway.from_model(SlowFakeLLM(), fast_timeout_sec=15.0)
    _mount_gateway_service(gateway=gw, sink=sink)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://testserver"
    ) as client:
        req_id = "cancel-slow-llm-001"
        stream_task = asyncio.create_task(
            client.post(
                "/api/query",
                json={"query": "统计华北销售总额"},
                headers={"X-Request-ID": req_id},
            )
        )
        await in_llm.wait()
        cancel_resp = await client.post(f"/api/query/{req_id}/cancel")
        assert cancel_resp.status_code == 200
        assert cancel_resp.json()["status"] == "cancelling"

        resp = await stream_task

    assert resp.status_code == 200
    events = parse_sse_events(resp.text)
    assert events[0]["type"] == "meta"
    assert events[0]["request_id"] == req_id
    assert any(e.get("type") == "cancelled" for e in events)
    assert subsequent_called["v"] is False
    assert sink.finalized_traces[-1]["outcome"] == "cancelled"


@pytest.mark.asyncio
async def test_cancel_during_slow_dw_sql_triggers_mysql_kill_query():
    sql_started = asyncio.Event()
    kill_queries: list[tuple[str, dict[str, Any]]] = []

    class FakeSession:
        def __init__(self) -> None:
            self.rolled_back = False

        async def execute(self, stmt, params=None):
            sql_text = str(stmt)
            if "CONNECTION_ID()" in sql_text:
                res = MagicMock()
                res.scalar.return_value = 98765
                return res
            if "SET SESSION max_execution_time" in sql_text:
                return MagicMock()
            sql_started.set()
            await asyncio.sleep(10)
            return MagicMock()

        async def rollback(self):
            self.rolled_back = True

    class FakeKillSession:
        async def execute(self, stmt, params=None):
            kill_queries.append((str(stmt), dict(params or {})))
            return MagicMock()

    @asynccontextmanager
    async def _kill_factory():
        yield FakeKillSession()

    main_session = FakeSession()
    guard = SQLSecurityGuard(SQLSecurityConfig(enforce_table_whitelist=False))
    dw_repo = DWMySQLRepository(
        session=main_session,  # type: ignore[arg-type]
        sql_guard=guard,
        kill_session_factory=_kill_factory,
    )
    # 兼容 graph validate_sql 节点调用
    dw_repo.validate = AsyncMock(  # type: ignore[method-assign]
        return_value="SELECT region_name, SUM(order_amount) AS total_sales FROM fact_order GROUP BY region_name LIMIT 1000"
    )
    dw_repo.get_db_info = AsyncMock(  # type: ignore[method-assign]
        return_value={"dialect": "mysql", "version": "8.0.40"}
    )

    fake_llm = ScriptedFakeLLM(
        rules=[
            ("意图识别", json.dumps({"intent": "data_query"})),
            ("字段语义", json.dumps(["order_amount"])),
            ("指标概念", json.dumps(["GMV"])),
            ("字段值层面", json.dumps([])),
            ("候选表及字段信息", json.dumps({"fact_order": ["order_amount"]})),
            ("候选指标信息", json.dumps(["GMV"])),
            ("数据边界核查", json.dumps({"action": "proceed"})),
            (
                "资深的数据库专家",
                "SELECT region_name, SUM(order_amount) AS total_sales FROM fact_order GROUP BY region_name",
            ),
        ]
    )
    sink = InMemoryObservabilitySink()
    _mount_gateway_service(
        gateway=LLMGateway.from_model(fake_llm),
        dw_repo=dw_repo,  # type: ignore[arg-type]
        sink=sink,
    )

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://testserver"
    ) as client:
        req_id = "cancel-slow-sql-002"
        stream_task = asyncio.create_task(
            client.post(
                "/api/query",
                json={"query": "统计华北销售总额"},
                headers={"X-Request-ID": req_id},
            )
        )
        await sql_started.wait()
        cancel_resp = await client.post(f"/api/query/{req_id}/cancel")
        assert cancel_resp.status_code == 200
        with contextlib.suppress(Exception):
            resp = await stream_task
            events = parse_sse_events(resp.text)
            assert any(e.get("type") == "cancelled" for e in events)

    assert len(kill_queries) == 1
    assert "KILL QUERY" in kill_queries[0][0]
    assert kill_queries[0][1]["conn_id"] == 98765
    assert main_session.rolled_back is True
    assert sink.finalized_traces[-1]["outcome"] == "cancelled"
