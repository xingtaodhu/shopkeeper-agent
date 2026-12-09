"""
L1 确定性单元门禁测试（零模型成本）

覆盖：
- Pydantic Schema 业务域校验（候选集约束、SQL 围栏剥离与语法预检、clarify 追问校验）
- 熔断器状态机（Closed -> Open -> HalfOpen -> Closed）
- Embedding 批处理分片与并发信号量保护
"""

from __future__ import annotations

import asyncio

import pytest
from pydantic import ValidationError

from app.agent.llm_gateway import CircuitBreaker, embed_texts_batched
from app.agent.schemas import (
    FilteredMetricsSchema,
    FilteredTablesSchema,
    IntentDecisionSchema,
    KeywordListSchema,
    SQLOutputSchema,
    SufficiencySchema,
)
from app.core.cancellation import RequestCancellationRegistry


def test_schemas_domain_validation_and_fence_stripping():
    # SQL 围栏自动剥离与语法预检
    sql_obj = SQLOutputSchema.model_validate("```sql\nSELECT 1 AS ok\n```")
    assert sql_obj.sql == "SELECT 1 AS ok"

    with pytest.raises(ValidationError):
        SQLOutputSchema.model_validate("SELECT FROM WHERE (")

    # 候选集幻觉拦截
    with pytest.raises(ValidationError):
        FilteredTablesSchema.model_validate(
            {"fact_order": ["non_existent_col"]},
            context={"allowed_tables": {"fact_order": {"order_id", "order_amount"}}},
        )
    valid_tables = FilteredTablesSchema.model_validate(
        {"fact_order": ["order_amount"]},
        context={"allowed_tables": {"fact_order": {"order_id", "order_amount"}}},
    )
    assert valid_tables.tables == {"fact_order": ["order_amount"]}

    with pytest.raises(ValidationError):
        FilteredMetricsSchema.model_validate(
            ["FAKE_METRIC"],
            context={"allowed_metrics": {"GMV", "AOV"}},
        )

    # clarify 必带追问问题
    with pytest.raises(ValidationError):
        IntentDecisionSchema.model_validate({"intent": "clarify"})
    with pytest.raises(ValidationError):
        SufficiencySchema.model_validate({"action": "clarify", "clarification_question": "  "})

    kw = KeywordListSchema.model_validate(["GMV", "华东"])
    assert kw.keywords == ["GMV", "华东"]


def test_circuit_breaker_state_transitions():
    cb = CircuitBreaker(failure_threshold=2, recovery_timeout_sec=10.0)
    assert cb.state == "closed"
    assert cb.allow_request(now=0.0) is True

    assert cb.record_failure(now=1.0) is False
    assert cb.state == "closed"
    assert cb.record_failure(now=2.0) is True
    assert cb.state == "open"
    assert cb.allow_request(now=5.0) is False

    # 冷却期后进入 half_open 仅放行一次探测
    assert cb.allow_request(now=12.5) is True
    assert cb.state == "half_open"
    assert cb.allow_request(now=12.6) is False

    # 探测成功恢复 closed
    cb.record_success()
    assert cb.state == "closed"
    assert cb.consecutive_failures == 0

    # half_open 失败立即回到 open
    cb.record_failure(now=20.0)
    cb.record_failure(now=21.0)
    assert cb.allow_request(now=32.0) is True
    assert cb.record_failure(now=33.0) is True
    assert cb.state == "open"


@pytest.mark.asyncio
async def test_embed_texts_batched_chunks_and_respects_semaphore():
    class BatchEmbeddingClient:
        def __init__(self) -> None:
            self.batches: list[list[str]] = []
            self.active = 0
            self.max_active = 0

        async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
            await asyncio.sleep(0.01)
            self.batches.append(list(texts))
            self.active -= 1
            return [[float(len(t)), 1.0] for t in texts]

    client = BatchEmbeddingClient()
    vectors = await embed_texts_batched(
        client,
        ["a", "bb", "ccc", "dddd", "eeeee"],
        batch_size=2,
        semaphore=asyncio.Semaphore(1),
    )
    assert client.batches == [["a", "bb"], ["ccc", "dddd"], ["eeeee"]]
    assert client.max_active == 1
    assert len(vectors) == 5


@pytest.mark.asyncio
async def test_cancellation_registry_tracks_and_cancels_task():
    reg = RequestCancellationRegistry()
    started = asyncio.Event()
    cancelled = asyncio.Event()

    async def _worker():
        started.set()
        try:
            await asyncio.sleep(10)
        except asyncio.CancelledError:
            cancelled.set()
            raise

    task = asyncio.create_task(_worker())
    await started.wait()
    reg.register("req-1", thread_id="th-1", task=task)
    reg.set_dw_conn_id("req-1", 42)
    assert reg.get("req-1").active_dw_conn_id == 42

    assert reg.cancel("req-1") is True
    assert reg.is_cancelled("req-1") is True
    with pytest.raises(asyncio.CancelledError):
        await task
    assert cancelled.is_set()

    reg.unregister("req-1")
    assert reg.get("req-1") is None
    assert reg.cancel("missing") is False
