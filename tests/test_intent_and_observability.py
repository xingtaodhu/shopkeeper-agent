"""
意图识别、HITL 澄清与拒答及 LLMOps 可观测性行为测试套件

所有业务测试均通过 FastAPI HTTP / SSE 入口层（POST /api/query 与 POST /api/feedback）驱动，
仅在系统外边界注入测试替身（仓储替身、ScriptedFakeLLM、InMemoryObservabilitySink）。
"""

from __future__ import annotations

import asyncio
import copy
import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from langchain_core.callbacks import AsyncCallbackHandler
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from app.api.dependencies import get_query_service
from app.entities.column_info import ColumnInfo
from app.entities.metric_info import MetricInfo
from app.entities.table_info import TableInfo
from app.entities.value_info import ValueInfo
from app.services.query_service import QueryService
from main import app


class ScriptedFakeLLM(BaseChatModel):
    """按输入提示词关键字或预设队列返回确定性响应的假大模型，天然兼容 LCEL 与 AsyncCallbackHandler"""

    responses: list[str] | None = None
    rules: list[tuple[str, str]] | None = None
    calls: list[str] = []

    @property
    def _llm_type(self) -> str:
        return "scripted-fake-chat-model"

    def _next_content(self, prompt_text: str) -> str:
        self.calls.append(prompt_text)
        if self.rules:
            for marker, reply in self.rules:
                if marker in prompt_text:
                    return reply
        if self.responses:
            return self.responses.pop(0)
        raise AssertionError(f"ScriptedFakeLLM 未匹配到预设响应：{prompt_text[:200]}")

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        prompt_text = "\n".join(str(m.content) for m in messages)
        content = self._next_content(prompt_text)
        msg = AIMessage(
            content=content,
            usage_metadata={
                "input_tokens": 100,
                "output_tokens": 40,
                "total_tokens": 140,
            },
        )
        return ChatResult(generations=[ChatGeneration(message=msg)])

    async def _agenerate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        return self._generate(messages, stop=stop, run_manager=run_manager, **kwargs)


class FakeMetaRepository:
    """元数据库仓储测试替身"""

    def __init__(self) -> None:
        self.tables = {
            "fact_order": TableInfo(
                id="fact_order",
                name="fact_order",
                role="fact",
                description="订单事实表，记录订单数量和金额等核心指标。",
            ),
            "dim_region": TableInfo(
                id="dim_region",
                name="dim_region",
                role="dim",
                description="地区维度表，用于描述订单发生的地理区域信息。",
            ),
            "dim_product": TableInfo(
                id="dim_product",
                name="dim_product",
                role="dim",
                description="商品维度表，描述商品品类、品牌和名称。",
            ),
        }
        self.columns = {
            "fact_order.order_id": ColumnInfo(
                id="fact_order.order_id",
                table_id="fact_order",
                name="order_id",
                type="varchar",
                role="primary_key",
                examples=["O001"],
                description="订单唯一标识",
                alias=["订单ID"],
            ),
            "fact_order.region_id": ColumnInfo(
                id="fact_order.region_id",
                table_id="fact_order",
                name="region_id",
                type="varchar",
                role="foreign_key",
                examples=["R001"],
                description="地区外键",
                alias=["地区ID"],
            ),
            "fact_order.product_id": ColumnInfo(
                id="fact_order.product_id",
                table_id="fact_order",
                name="product_id",
                type="varchar",
                role="foreign_key",
                examples=["P001"],
                description="商品外键",
                alias=["商品ID"],
            ),
            "fact_order.order_amount": ColumnInfo(
                id="fact_order.order_amount",
                table_id="fact_order",
                name="order_amount",
                type="decimal",
                role="measure",
                examples=[199.0],
                description="订单金额",
                alias=["销售额", "成交金额"],
            ),
            "fact_order.order_quantity": ColumnInfo(
                id="fact_order.order_quantity",
                table_id="fact_order",
                name="order_quantity",
                type="int",
                role="measure",
                examples=[2],
                description="购买数量",
                alias=["销量", "件数"],
            ),
            "dim_region.region_id": ColumnInfo(
                id="dim_region.region_id",
                table_id="dim_region",
                name="region_id",
                type="varchar",
                role="primary_key",
                examples=["R001"],
                description="地区主键",
                alias=["地区ID"],
            ),
            "dim_region.region_name": ColumnInfo(
                id="dim_region.region_name",
                table_id="dim_region",
                name="region_name",
                type="varchar",
                role="dimension",
                examples=["华北", "华东"],
                description="大区名称",
                alias=["地区", "大区"],
            ),
            "dim_product.product_id": ColumnInfo(
                id="dim_product.product_id",
                table_id="dim_product",
                name="product_id",
                type="varchar",
                role="primary_key",
                examples=["P001"],
                description="商品主键",
                alias=["商品ID"],
            ),
            "dim_product.product_name": ColumnInfo(
                id="dim_product.product_name",
                table_id="dim_product",
                name="product_name",
                type="varchar",
                role="dimension",
                examples=["无线耳机"],
                description="商品名称",
                alias=["商品名"],
            ),
            "dim_product.category": ColumnInfo(
                id="dim_product.category",
                table_id="dim_product",
                name="category",
                type="varchar",
                role="dimension",
                examples=["数码配件"],
                description="商品品类",
                alias=["品类"],
            ),
        }
        self.metrics = [
            MetricInfo(
                id="GMV",
                name="GMV",
                description="所有订单的成交金额总和",
                relevant_columns=["fact_order.order_amount"],
                alias=["成交总额", "销售总额"],
            ),
            MetricInfo(
                id="AOV",
                name="AOV",
                description="平均订单金额",
                relevant_columns=["fact_order.order_amount"],
                alias=["客单价"],
            ),
        ]

    async def get_column_info_by_id(self, id: str) -> ColumnInfo | None:
        col = self.columns.get(id)
        return copy.deepcopy(col) if col else None

    async def get_table_info_by_id(self, id: str) -> TableInfo | None:
        tbl = self.tables.get(id)
        return copy.deepcopy(tbl) if tbl else None

    async def get_key_columns_by_table_id(self, table_id: str) -> list[ColumnInfo]:
        return [
            copy.deepcopy(col)
            for col in self.columns.values()
            if col.table_id == table_id and col.role in ("primary_key", "foreign_key")
        ]

    async def get_capability_summary(self) -> dict[str, Any]:
        return {
            "tables": [
                {
                    "name": t.name,
                    "role": t.role,
                    "description": t.description,
                    "columns": [
                        c.name for c in self.columns.values() if c.table_id == t.id
                    ],
                }
                for t in self.tables.values()
            ],
            "metrics": [
                {
                    "name": m.name,
                    "description": m.description,
                    "alias": m.alias,
                }
                for m in self.metrics
            ],
            "sample_queries": [
                "统计华北地区的销售总额",
                "查询各商品品类的销量和销售额",
            ],
        }


class FakeDWRepository:
    """数仓仓储测试替身"""

    def __init__(self, rows: list[dict[str, Any]] | None = None) -> None:
        self.rows = (
            rows
            if rows is not None
            else [{"region_name": "华北", "total_sales": 12800.0}]
        )
        self.validated_sqls: list[str] = []
        self.executed_sqls: list[str] = []

    async def get_db_info(self) -> dict[str, str]:
        return {"dialect": "mysql", "version": "8.0.40"}

    async def validate(self, sql: str, allowed_tables: set[str] | None = None) -> str:
        clean_sql = (
            sql.strip()
            .removeprefix("```sql")
            .removeprefix("```")
            .removesuffix("```")
            .strip()
        )
        self.validated_sqls.append(clean_sql)
        return clean_sql

    async def run(
        self, sql: str, allowed_tables: set[str] | None = None
    ) -> list[dict[str, Any]]:
        self.executed_sqls.append(sql)
        return self.rows


class FakeColumnQdrantRepository:
    def __init__(self, meta_repo: FakeMetaRepository) -> None:
        self.meta_repo = meta_repo
        self.search_calls = 0

    async def search(self, embedding: list[float]) -> list[ColumnInfo]:
        self.search_calls += 1
        return [
            copy.deepcopy(self.meta_repo.columns["fact_order.order_amount"]),
            copy.deepcopy(self.meta_repo.columns["fact_order.order_quantity"]),
            copy.deepcopy(self.meta_repo.columns["dim_region.region_name"]),
            copy.deepcopy(self.meta_repo.columns["dim_product.product_name"]),
            copy.deepcopy(self.meta_repo.columns["dim_product.category"]),
        ]


class FakeMetricQdrantRepository:
    def __init__(self, meta_repo: FakeMetaRepository) -> None:
        self.meta_repo = meta_repo
        self.search_calls = 0

    async def search(self, embedding: list[float]) -> list[MetricInfo]:
        self.search_calls += 1
        return [copy.deepcopy(m) for m in self.meta_repo.metrics]


class FakeValueESRepository:
    def __init__(self) -> None:
        self.search_calls = 0

    async def search(self, query: str) -> list[ValueInfo]:
        self.search_calls += 1
        return [
            ValueInfo(
                id="dim_region.region_name.华北",
                column_id="dim_region.region_name",
                value="华北",
            )
        ]


class FakeEmbeddingClient:
    def __init__(self) -> None:
        self.calls = 0

    async def aembed_query(self, text: str) -> list[float]:
        self.calls += 1
        return [0.1, 0.2, 0.3]


def parse_sse_events(body: str) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for chunk in body.split("\n\n"):
        lines = [
            line[5:].lstrip() for line in chunk.split("\n") if line.startswith("data:")
        ]
        if not lines:
            continue
        events.append(json.loads("\n".join(lines)))
    return events


def build_test_harness(
    fake_llm: ScriptedFakeLLM,
    dw_rows: list[dict[str, Any]] | None = None,
    observability_sink: Any = None,
    compiled_graph: Any = None,
):
    meta_repo = FakeMetaRepository()
    dw_repo = FakeDWRepository(rows=dw_rows)
    col_repo = FakeColumnQdrantRepository(meta_repo)
    metric_repo = FakeMetricQdrantRepository(meta_repo)
    es_repo = FakeValueESRepository()
    embedding = FakeEmbeddingClient()

    def _override_query_service():
        kwargs: dict[str, Any] = {
            "meta_mysql_repository": meta_repo,
            "embedding_client": embedding,
            "dw_mysql_repository": dw_repo,
            "column_qdrant_repository": col_repo,
            "metric_qdrant_repository": metric_repo,
            "value_es_repository": es_repo,
            "llm": fake_llm,
        }
        if observability_sink is not None:
            kwargs["observability_sink"] = observability_sink
        if compiled_graph is not None:
            kwargs["compiled_graph"] = compiled_graph
        return QueryService(**kwargs)

    app.dependency_overrides[get_query_service] = _override_query_service
    return {
        "meta_repo": meta_repo,
        "dw_repo": dw_repo,
        "col_repo": col_repo,
        "metric_repo": metric_repo,
        "es_repo": es_repo,
        "embedding": embedding,
    }


@pytest.fixture(autouse=True)
def clear_dependency_overrides():
    yield
    app.dependency_overrides.clear()


# =============================================================================
# Slice 1: 前置意图路由（领域外拒答、越界写操作拒答、问候与能力引导）
# =============================================================================


@pytest.mark.asyncio
async def test_out_of_scope_chitchat_is_rejected_without_retrieval():
    fake_llm = ScriptedFakeLLM(
        rules=[
            (
                "意图识别",
                json.dumps(
                    {
                        "intent": "out_of_scope",
                        "reason": "out_of_scope",
                        "message": "抱歉，我是电商数据分析助手，暂不支持讲笑话等闲聊请求。",
                        "suggestions": [
                            "统计华北地区的销售总额",
                            "查询各商品品类的销量和销售额",
                        ],
                    },
                    ensure_ascii=False,
                ),
            )
        ]
    )
    deps = build_test_harness(fake_llm)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://testserver"
    ) as client:
        resp = await client.post("/api/query", json={"query": "给我讲个笑话"})

    assert resp.status_code == 200
    events = parse_sse_events(resp.text)
    reject_events = [e for e in events if e.get("type") == "reject"]
    assert len(reject_events) == 1
    assert reject_events[0]["reason"] == "out_of_scope"
    assert len(reject_events[0]["suggestions"]) >= 1

    # 非问数请求零召回、不执行 SQL
    assert deps["col_repo"].search_calls == 0
    assert deps["metric_repo"].search_calls == 0
    assert deps["es_repo"].search_calls == 0
    assert deps["dw_repo"].executed_sqls == []


@pytest.mark.asyncio
async def test_unsafe_write_request_is_rejected_at_intent_layer():
    fake_llm = ScriptedFakeLLM(
        rules=[
            (
                "意图识别",
                json.dumps(
                    {
                        "intent": "out_of_scope",
                        "reason": "unsafe_request",
                        "message": "抱歉，我仅支持只读数据分析，无法执行删除或修改数据操作。",
                        "suggestions": ["统计华北地区的销售总额"],
                    },
                    ensure_ascii=False,
                ),
            )
        ]
    )
    deps = build_test_harness(fake_llm)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://testserver"
    ) as client:
        resp = await client.post("/api/query", json={"query": "帮我删除昨天的测试订单"})

    assert resp.status_code == 200
    events = parse_sse_events(resp.text)
    reject_events = [e for e in events if e.get("type") == "reject"]
    assert len(reject_events) == 1
    assert reject_events[0]["reason"] == "unsafe_request"
    assert deps["col_repo"].search_calls == 0
    assert deps["dw_repo"].executed_sqls == []


# =============================================================================
# Slice 2: 明确问数直通（无时间范围默认直出结果，不误触发澄清）
# =============================================================================


@pytest.mark.asyncio
async def test_clear_data_query_without_time_range_executes_directly():
    fake_llm = ScriptedFakeLLM(
        rules=[
            ("意图识别", json.dumps({"intent": "data_query"})),
            ("字段语义", json.dumps(["order_amount", "region_name"])),
            ("指标概念", json.dumps(["GMV"])),
            ("字段值层面", json.dumps(["华北"])),
            (
                "候选表及字段信息",
                json.dumps(
                    {
                        "fact_order": ["order_amount", "region_id"],
                        "dim_region": ["region_id", "region_name"],
                    }
                ),
            ),
            ("候选指标信息", json.dumps(["GMV"])),
            ("数据边界核查", json.dumps({"action": "proceed"})),
            (
                "资深的数据库专家",
                "SELECT r.region_name, SUM(o.order_amount) AS total_sales "
                "FROM fact_order o JOIN dim_region r ON o.region_id = r.region_id "
                "WHERE r.region_name = '华北' GROUP BY r.region_name",
            ),
        ]
    )
    deps = build_test_harness(fake_llm)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://testserver"
    ) as client:
        resp = await client.post("/api/query", json={"query": "统计华北地区的销售总额"})

    assert resp.status_code == 200
    events = parse_sse_events(resp.text)
    assert not any(e.get("type") == "clarify" for e in events)
    result_events = [e for e in events if e.get("type") == "result"]
    assert len(result_events) == 1
    assert result_events[0]["data"] == [{"region_name": "华北", "total_sales": 12800.0}]
    assert len(deps["dw_repo"].executed_sqls) == 1


# =============================================================================
# Slice 3: HITL 澄清中断、断点恢复、2 轮上限防死循环与无效 thread_id 兜底
# =============================================================================


@pytest.mark.asyncio
async def test_ambiguous_query_pauses_for_clarification_and_resumes_to_result():
    fake_llm = ScriptedFakeLLM(
        rules=[
            (
                "补充说明",
                json.dumps(
                    {
                        "intent": "data_query",
                        "rewritten_query": "查询销售额最高的前5个商品",
                    },
                    ensure_ascii=False,
                ),
            ),
            (
                "意图识别",
                json.dumps(
                    {
                        "intent": "clarify",
                        "clarification_question": "请问“卖得最好”是指按销售额还是按销量统计？",
                        "clarification_options": ["按销售额", "按销量"],
                    },
                    ensure_ascii=False,
                ),
            ),
            ("字段语义", json.dumps(["order_amount", "product_name"])),
            ("指标概念", json.dumps(["GMV"])),
            ("字段值层面", json.dumps([])),
            (
                "候选表及字段信息",
                json.dumps(
                    {
                        "fact_order": ["order_amount", "product_id"],
                        "dim_product": ["product_id", "product_name"],
                    }
                ),
            ),
            ("候选指标信息", json.dumps(["GMV"])),
            ("数据边界核查", json.dumps({"action": "proceed"})),
            (
                "资深的数据库专家",
                "SELECT p.product_name, SUM(o.order_amount) AS gmv "
                "FROM fact_order o JOIN dim_product p ON o.product_id = p.product_id "
                "GROUP BY p.product_name ORDER BY gmv DESC LIMIT 5",
            ),
        ]
    )
    deps = build_test_harness(
        fake_llm, dw_rows=[{"product_name": "无线耳机", "gmv": 9900.0}]
    )

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://testserver"
    ) as client:
        resp1 = await client.post("/api/query", json={"query": "查一下卖得最好的商品"})
        assert resp1.status_code == 200
        events1 = parse_sse_events(resp1.text)
        clarify_events = [e for e in events1 if e.get("type") == "clarify"]
        assert len(clarify_events) == 1
        clarify = clarify_events[0]
        assert clarify["round"] == 1
        assert clarify["max_rounds"] == 2
        assert clarify["options"] == ["按销售额", "按销量"]
        thread_id = clarify["thread_id"]
        assert thread_id
        assert deps["dw_repo"].executed_sqls == []

        resp2 = await client.post(
            "/api/query",
            json={
                "query": "按销售额",
                "thread_id": thread_id,
                "is_clarification_reply": True,
            },
        )
        assert resp2.status_code == 200
        events2 = parse_sse_events(resp2.text)
        result_events = [e for e in events2 if e.get("type") == "result"]
        assert len(result_events) == 1
        assert result_events[0]["data"] == [{"product_name": "无线耳机", "gmv": 9900.0}]


@pytest.mark.asyncio
async def test_clarification_exhausted_after_max_rounds_terminates_politely():
    fake_llm = ScriptedFakeLLM(
        rules=[
            (
                "意图识别",
                json.dumps(
                    {
                        "intent": "clarify",
                        "clarification_question": "请明确要查询的指标和维度？",
                        "clarification_options": ["各地区销售额", "各品类销量"],
                    },
                    ensure_ascii=False,
                ),
            )
        ]
    )
    deps = build_test_harness(fake_llm)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://testserver"
    ) as client:
        # 第 1 轮触发澄清
        r1 = await client.post("/api/query", json={"query": "看看数据"})
        c1 = [e for e in parse_sse_events(r1.text) if e.get("type") == "clarify"][0]
        assert c1["round"] == 1
        thread_id = c1["thread_id"]

        # 第 1 次回复仍模糊 -> 第 2 轮澄清
        r2 = await client.post(
            "/api/query",
            json={
                "query": "随便",
                "thread_id": thread_id,
                "is_clarification_reply": True,
            },
        )
        c2 = [e for e in parse_sse_events(r2.text) if e.get("type") == "clarify"][0]
        assert c2["round"] == 2

        # 第 2 次回复仍模糊 -> 超过上限 2 轮，礼貌终止
        r3 = await client.post(
            "/api/query",
            json={
                "query": "还是随便",
                "thread_id": thread_id,
                "is_clarification_reply": True,
            },
        )
        events3 = parse_sse_events(r3.text)
        reject_events = [e for e in events3 if e.get("type") == "reject"]
        assert len(reject_events) == 1
        assert reject_events[0]["reason"] == "clarification_exhausted"
        assert deps["dw_repo"].executed_sqls == []


@pytest.mark.asyncio
async def test_resume_with_invalid_thread_id_returns_friendly_error_event():
    fake_llm = ScriptedFakeLLM(rules=[])
    build_test_harness(fake_llm)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://testserver"
    ) as client:
        resp = await client.post(
            "/api/query",
            json={
                "query": "按销售额",
                "thread_id": "non-existent-thread-id",
                "is_clarification_reply": True,
            },
        )

    assert resp.status_code == 200
    events = parse_sse_events(resp.text)
    error_events = [e for e in events if e.get("type") == "error"]
    assert len(error_events) == 1
    assert "未找到" in error_events[0]["message"]


# =============================================================================
# Slice 4: 过滤后数据边界兜底（check_data_sufficiency）
# =============================================================================


@pytest.mark.asyncio
async def test_missing_data_in_warehouse_is_rejected_after_filtering():
    fake_llm = ScriptedFakeLLM(
        rules=[
            ("意图识别", json.dumps({"intent": "data_query"})),
            ("字段语义", json.dumps(["category"])),
            ("指标概念", json.dumps(["退货率"])),
            ("字段值层面", json.dumps([])),
            ("候选表及字段信息", json.dumps({"dim_product": ["category"]})),
            ("候选指标信息", json.dumps([])),
            (
                "数据边界核查",
                json.dumps(
                    {
                        "action": "reject",
                        "reason": "missing_data",
                        "message": "抱歉，当前数仓仅包含订单成交金额与销量，缺少“退货/退款”相关字段，无法计算退货率。",
                        "suggestions": ["查询各商品品类的销量和销售额"],
                    },
                    ensure_ascii=False,
                ),
            ),
        ]
    )
    deps = build_test_harness(fake_llm)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://testserver"
    ) as client:
        resp = await client.post(
            "/api/query", json={"query": "统计上个月各品类的退货率"}
        )

    assert resp.status_code == 200
    events = parse_sse_events(resp.text)
    reject_events = [e for e in events if e.get("type") == "reject"]
    assert len(reject_events) == 1
    assert reject_events[0]["reason"] == "missing_data"
    assert "退货" in reject_events[0]["message"]
    assert deps["dw_repo"].executed_sqls == []


@pytest.mark.asyncio
async def test_missing_data_with_alternative_clarifies_and_resumes_to_result():
    fake_llm = ScriptedFakeLLM(
        rules=[
            (
                "改查各品类销售额",
                json.dumps(
                    {
                        "intent": "data_query",
                        "rewritten_query": "统计各商品品类的销售额",
                    },
                    ensure_ascii=False,
                ),
            ),
            ("意图识别", json.dumps({"intent": "data_query"})),
            ("字段语义", json.dumps(["category", "order_amount"])),
            ("指标概念", json.dumps(["GMV"])),
            ("字段值层面", json.dumps([])),
            (
                "候选表及字段信息",
                json.dumps(
                    {
                        "fact_order": ["order_amount", "product_id"],
                        "dim_product": ["product_id", "category"],
                    }
                ),
            ),
            ("候选指标信息", json.dumps(["GMV"])),
            (
                "数据边界核查",
                json.dumps(
                    {
                        "action": "clarify",
                        "clarification_question": "当前数仓暂无成本与利润率字段，是否改查各品类的销售额或销量？",
                        "clarification_options": ["改查各品类销售额", "改查各品类销量"],
                    },
                    ensure_ascii=False,
                ),
            ),
            (
                "资深的数据库专家",
                "SELECT p.category, SUM(o.order_amount) AS gmv "
                "FROM fact_order o JOIN dim_product p ON o.product_id = p.product_id "
                "GROUP BY p.category",
            ),
        ]
    )
    # 注意：第二轮恢复后，rewritten_query="统计各商品品类的销售额"，数据边界核查应放行
    # 用自定义条件在数据边界核查里区分第一轮（利润率）与第二轮（销售额）
    orig_next = fake_llm._next_content

    def dynamic_next(prompt_text: str) -> str:
        if "数据边界核查" in prompt_text and "统计各商品品类的销售额" in prompt_text:
            fake_llm.calls.append(prompt_text)
            return json.dumps({"action": "proceed"})
        return orig_next(prompt_text)

    fake_llm._next_content = dynamic_next  # type: ignore[method-assign]
    deps = build_test_harness(
        fake_llm, dw_rows=[{"category": "数码配件", "gmv": 6400.0}]
    )

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://testserver"
    ) as client:
        r1 = await client.post("/api/query", json={"query": "统计各商品品类的利润率"})
        c1 = [e for e in parse_sse_events(r1.text) if e.get("type") == "clarify"][0]
        assert "利润率" in c1["question"]
        assert deps["dw_repo"].executed_sqls == []

        r2 = await client.post(
            "/api/query",
            json={
                "query": "改查各品类销售额",
                "thread_id": c1["thread_id"],
                "is_clarification_reply": True,
            },
        )
        events2 = parse_sse_events(r2.text)
        res = [e for e in events2 if e.get("type") == "result"]
        assert len(res) == 1
        assert res[0]["data"] == [{"category": "数码配件", "gmv": 6400.0}]


# =============================================================================
# Slice 5: 结构化 JSONL 日志、请求上下文隔离与脱敏、节点耗时与 trace SSE 事件
# =============================================================================


@pytest.mark.asyncio
async def test_request_id_header_context_isolation_and_trace_event():
    from app.core.context import request_id_ctx_var

    def make_clear_llm() -> ScriptedFakeLLM:
        return ScriptedFakeLLM(
            rules=[
                ("意图识别", json.dumps({"intent": "data_query"})),
                ("字段语义", json.dumps(["order_amount"])),
                ("指标概念", json.dumps(["GMV"])),
                ("字段值层面", json.dumps([])),
                ("候选表及字段信息", json.dumps({"fact_order": ["order_amount"]})),
                ("候选指标信息", json.dumps(["GMV"])),
                ("数据边界核查", json.dumps({"action": "proceed"})),
                ("资深的数据库专家", "SELECT SUM(order_amount) AS gmv FROM fact_order"),
            ]
        )

    before_req_id = request_id_ctx_var.get()
    build_test_harness(make_clear_llm())

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://testserver"
    ) as client:
        r1, r2 = await asyncio.gather(
            client.post("/api/query", json={"query": "查总销售额1"}),
            client.post("/api/query", json={"query": "查总销售额2"}),
        )

    assert r1.status_code == 200
    assert r2.status_code == 200
    req_id_1 = r1.headers.get("X-Request-ID")
    req_id_2 = r2.headers.get("X-Request-ID")
    assert req_id_1 and req_id_2 and req_id_1 != req_id_2
    assert request_id_ctx_var.get() == before_req_id

    events1 = parse_sse_events(r1.text)
    progress_done = [
        e
        for e in events1
        if e.get("type") == "progress" and e.get("status") == "success"
    ]
    assert progress_done and all("duration_ms" in e for e in progress_done)

    trace_events = [e for e in events1 if e.get("type") == "trace"]
    assert len(trace_events) == 1
    trace = trace_events[0]
    assert trace["request_id"] == req_id_1
    assert trace["trace_id"]
    assert trace["thread_id"]
    assert trace["intent"] == "data_query"
    assert "SELECT SUM(order_amount)" in (trace["sql"] or "")
    assert trace["total_duration_ms"] >= 0
    assert trace["token_usage"]["total_tokens"] > 0
    assert isinstance(trace["node_timings"], dict) and len(trace["node_timings"]) > 0


@pytest.mark.asyncio
async def test_jsonl_file_logging_and_sql_result_redaction(tmp_path: Path):
    from app.core.log import configure_logging, logger

    log_file = tmp_path / "structured.jsonl"
    sink_id = configure_logging(file_path=log_file, file_format="jsonl")
    try:
        fake_llm = ScriptedFakeLLM(
            rules=[
                ("意图识别", json.dumps({"intent": "data_query"})),
                ("字段语义", json.dumps(["order_id", "order_amount"])),
                ("指标概念", json.dumps(["GMV"])),
                ("字段值层面", json.dumps([])),
                (
                    "候选表及字段信息",
                    json.dumps({"fact_order": ["order_id", "order_amount"]}),
                ),
                ("候选指标信息", json.dumps(["GMV"])),
                ("数据边界核查", json.dumps({"action": "proceed"})),
                ("资深的数据库专家", "SELECT order_id, order_amount FROM fact_order"),
            ]
        )
        build_test_harness(
            fake_llm,
            dw_rows=[{"order_id": "SECRET_ORDER_999", "order_amount": 888.0}],
        )

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://testserver"
        ) as client:
            resp = await client.post("/api/query", json={"query": "查看订单金额明细"})
        assert resp.status_code == 200
        req_id = resp.headers.get("X-Request-ID")
    finally:
        logger.remove(sink_id)

    lines = [
        line.strip()
        for line in log_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(lines) > 0
    records = [json.loads(line) for line in lines]
    assert any(
        r.get("request_id") == req_id
        and r.get("trace_id")
        and r.get("thread_id")
        and "node" in r
        for r in records
    )
    raw_log_text = log_file.read_text(encoding="utf-8")
    assert "SECRET_ORDER_999" not in raw_log_text
    assert any("row_count=1" in r.get("message", "") for r in records)


# =============================================================================
# Slice 6: Langfuse 开关集成、静默降级、SQLite 检查点持久化与 POST /api/feedback
# =============================================================================


class InMemoryObservabilitySink:
    """用于验证 Langfuse 上报契约与 Session 聚合的内存版 Sink"""

    def __init__(self, *, should_fail: bool = False) -> None:
        self.should_fail = should_fail
        self.handler_calls: list[dict[str, Any]] = []
        self.finalized_traces: list[dict[str, Any]] = []
        self.scores: list[dict[str, Any]] = []

    def is_enabled(self) -> bool:
        return True

    def get_langfuse_client(self) -> Any | None:
        return None

    def build_trace_url(self, trace_id: str) -> str | None:
        return f"https://langfuse.local/trace/{trace_id}"

    def get_langfuse_handler(
        self,
        *,
        trace_id: str,
        session_id: str,
        user_id: str | None = None,
        metadata: dict[str, Any] | None = None,
        tags: list[str] | None = None,
    ) -> Any | None:
        if self.should_fail:
            raise RuntimeError("langfuse unavailable")
        self.handler_calls.append(
            {
                "trace_id": trace_id,
                "session_id": session_id,
                "user_id": user_id,
                "metadata": metadata or {},
                "tags": tags or [],
            }
        )
        return AsyncCallbackHandler()

    async def finalize_trace(self, trace_summary: dict[str, Any]) -> None:
        if self.should_fail:
            raise RuntimeError("langfuse flush failed")
        self.finalized_traces.append(trace_summary)

    async def record_score(
        self,
        *,
        trace_id: str,
        name: str,
        value: float,
        comment: str | None = None,
    ) -> None:
        if self.should_fail:
            raise RuntimeError("langfuse score failed")
        self.scores.append(
            {
                "trace_id": trace_id,
                "name": name,
                "value": value,
                "comment": comment,
            }
        )


@pytest.mark.asyncio
async def test_langfuse_sink_aggregates_clarification_rounds_under_same_session():
    sink = InMemoryObservabilitySink()
    fake_llm = ScriptedFakeLLM(
        rules=[
            (
                "补充说明",
                json.dumps(
                    {
                        "intent": "data_query",
                        "rewritten_query": "统计华北地区销售额",
                    },
                    ensure_ascii=False,
                ),
            ),
            (
                "意图识别",
                json.dumps(
                    {
                        "intent": "clarify",
                        "clarification_question": "请问您想看哪个指标？",
                        "clarification_options": ["销售额", "销量"],
                    },
                    ensure_ascii=False,
                ),
            ),
            ("字段语义", json.dumps(["order_amount", "region_name"])),
            ("指标概念", json.dumps(["GMV"])),
            ("字段值层面", json.dumps(["华北"])),
            (
                "候选表及字段信息",
                json.dumps(
                    {
                        "fact_order": ["order_amount", "region_id"],
                        "dim_region": ["region_id", "region_name"],
                    }
                ),
            ),
            ("候选指标信息", json.dumps(["GMV"])),
            ("数据边界核查", json.dumps({"action": "proceed"})),
            ("资深的数据库专家", "SELECT SUM(order_amount) AS gmv FROM fact_order"),
        ]
    )
    build_test_harness(fake_llm, observability_sink=sink)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://testserver"
    ) as client:
        r1 = await client.post("/api/query", json={"query": "统计华北地区数据"})
        events1 = parse_sse_events(r1.text)
        clarify = [e for e in events1 if e.get("type") == "clarify"][0]
        trace1 = [e for e in events1 if e.get("type") == "trace"][0]
        assert trace1["langfuse_url"].endswith(trace1["trace_id"])

        r2 = await client.post(
            "/api/query",
            json={
                "query": "销售额",
                "thread_id": clarify["thread_id"],
                "is_clarification_reply": True,
            },
        )
        events2 = parse_sse_events(r2.text)
        trace2 = [e for e in events2 if e.get("type") == "trace"][0]

    assert len(sink.handler_calls) == 2
    assert sink.handler_calls[0]["session_id"] == clarify["thread_id"]
    assert sink.handler_calls[1]["session_id"] == clarify["thread_id"]
    assert trace1["trace_id"] != trace2["trace_id"]
    assert len(sink.finalized_traces) == 2


@pytest.mark.asyncio
async def test_langfuse_failure_degrades_silently_without_blocking_query_or_feedback():
    from app.api.dependencies import get_feedback_service
    from app.services.feedback_service import FeedbackService

    failing_sink = InMemoryObservabilitySink(should_fail=True)
    fake_llm = ScriptedFakeLLM(
        rules=[
            (
                "意图识别",
                json.dumps(
                    {
                        "intent": "chat_or_help",
                        "message": "您好，可以帮您分析电商销售数据。",
                        "suggestions": ["统计华北地区的销售总额"],
                    },
                    ensure_ascii=False,
                ),
            )
        ]
    )
    build_test_harness(fake_llm, observability_sink=failing_sink)
    app.dependency_overrides[get_feedback_service] = lambda: FeedbackService(
        observability_sink=failing_sink
    )

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://testserver"
    ) as client:
        q_resp = await client.post("/api/query", json={"query": "你好"})
        assert q_resp.status_code == 200
        q_events = parse_sse_events(q_resp.text)
        assert any(e.get("type") == "answer" for e in q_events)

        f_resp = await client.post(
            "/api/feedback",
            json={"trace_id": "t-123", "score": 0, "comment": "口径不对"},
        )
        assert f_resp.status_code == 200
        assert f_resp.json()["status"] == "ok"


@pytest.mark.asyncio
async def test_feedback_endpoint_records_score_and_validates_payload():
    from app.api.dependencies import get_feedback_service
    from app.services.feedback_service import FeedbackService

    sink = InMemoryObservabilitySink()
    app.dependency_overrides[get_feedback_service] = lambda: FeedbackService(
        observability_sink=sink
    )

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://testserver"
    ) as client:
        good_resp = await client.post(
            "/api/feedback",
            json={
                "trace_id": "trace-abc",
                "thread_id": "thread-xyz",
                "score": 1,
                "comment": "结果准确",
            },
        )
        bad_resp = await client.post(
            "/api/feedback",
            json={"trace_id": "", "score": 5},
        )

    assert good_resp.status_code == 200
    assert good_resp.json()["status"] == "ok"
    assert len(sink.scores) == 1
    assert sink.scores[0]["trace_id"] == "trace-abc"
    assert sink.scores[0]["value"] == 1.0
    assert sink.scores[0]["comment"] == "结果准确"
    assert bad_resp.status_code == 422


@pytest.mark.asyncio
async def test_sqlite_checkpointer_resumes_clarification_across_graph_instances(
    tmp_path: Path,
):
    from app.agent.checkpointer import create_checkpointer
    from app.agent.graph import build_graph

    db_path = tmp_path / "checkpoints.sqlite"

    def make_llm() -> ScriptedFakeLLM:
        return ScriptedFakeLLM(
            rules=[
                (
                    "补充说明",
                    json.dumps(
                        {
                            "intent": "data_query",
                            "rewritten_query": "统计华北地区销售额",
                        },
                        ensure_ascii=False,
                    ),
                ),
                (
                    "意图识别",
                    json.dumps(
                        {
                            "intent": "clarify",
                            "clarification_question": "请确认统计指标？",
                            "clarification_options": ["销售额", "销量"],
                        },
                        ensure_ascii=False,
                    ),
                ),
                ("字段语义", json.dumps(["order_amount", "region_name"])),
                ("指标概念", json.dumps(["GMV"])),
                ("字段值层面", json.dumps(["华北"])),
                (
                    "候选表及字段信息",
                    json.dumps(
                        {
                            "fact_order": ["order_amount", "region_id"],
                            "dim_region": ["region_id", "region_name"],
                        }
                    ),
                ),
                ("候选指标信息", json.dumps(["GMV"])),
                ("数据边界核查", json.dumps({"action": "proceed"})),
                ("资深的数据库专家", "SELECT SUM(order_amount) AS gmv FROM fact_order"),
            ]
        )

    cp1 = create_checkpointer(backend="sqlite", sqlite_path=db_path)
    g1 = build_graph(checkpointer=cp1)
    build_test_harness(make_llm(), compiled_graph=g1)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://testserver"
    ) as client:
        r1 = await client.post("/api/query", json={"query": "统计华北数据"})
    clarify = [e for e in parse_sse_events(r1.text) if e.get("type") == "clarify"][0]
    cp1.close()

    # 模拟服务重启：使用全新 Checkpointer + Graph 实例恢复同一 thread_id
    cp2 = create_checkpointer(backend="sqlite", sqlite_path=db_path)
    g2 = build_graph(checkpointer=cp2)
    build_test_harness(
        make_llm(),
        dw_rows=[{"gmv": 5432.1}],
        compiled_graph=g2,
    )

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://testserver"
    ) as client:
        r2 = await client.post(
            "/api/query",
            json={
                "query": "销售额",
                "thread_id": clarify["thread_id"],
                "is_clarification_reply": True,
            },
        )
    cp2.close()
    res = [e for e in parse_sse_events(r2.text) if e.get("type") == "result"]
    assert len(res) == 1
    assert res[0]["data"] == [{"gmv": 5432.1}]


@pytest.mark.asyncio
async def test_chat_or_help_returns_capability_guidance_with_dynamic_metadata():
    fake_llm = ScriptedFakeLLM(
        rules=[
            (
                "意图识别",
                json.dumps(
                    {
                        "intent": "chat_or_help",
                        "message": "你好！我可以帮你查询订单、商品、地区等维度的销售额（GMV）、客单价（AOV）和销量。",
                        "suggestions": [
                            "统计华北地区的销售总额",
                            "查询各商品品类的销量和销售额",
                        ],
                    },
                    ensure_ascii=False,
                ),
            )
        ]
    )
    deps = build_test_harness(fake_llm)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://testserver"
    ) as client:
        resp = await client.post("/api/query", json={"query": "你好，你能查什么数据？"})

    assert resp.status_code == 200
    events = parse_sse_events(resp.text)
    answer_events = [e for e in events if e.get("type") == "answer"]
    assert len(answer_events) == 1
    assert (
        "GMV" in answer_events[0]["message"] or "销售额" in answer_events[0]["message"]
    )
    assert len(answer_events[0]["suggestions"]) >= 1
    # 确认注入给意图识别 LLM 的能力摘要来自元数据库
    assert any("fact_order" in call and "GMV" in call for call in fake_llm.calls)
    assert deps["col_repo"].search_calls == 0
    assert deps["dw_repo"].executed_sqls == []
