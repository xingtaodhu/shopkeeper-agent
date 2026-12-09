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

from app.agent.checkpointer import MySQLCheckpointSaver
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
from app.core.sql_explainer import extract_sql_facts
from app.entities.value_info import ValueInfo
from app.repositories.mysql.meta.conversation_repository import to_json_safe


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
        SufficiencySchema.model_validate(
            {"action": "clarify", "clarification_question": "  "}
        )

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


@pytest.mark.asyncio
async def test_mysql_checkpoint_saver_roundtrip_and_json_safe():
    import sqlite3
    from contextlib import asynccontextmanager
    from datetime import date
    from decimal import Decimal

    assert to_json_safe({"a": Decimal("12.50"), "d": date(2025, 1, 1)}) == {
        "a": 12.5,
        "d": "2025-01-01",
    }

    conn = sqlite3.connect(":memory:")
    conn.execute(
        """
        CREATE TABLE langgraph_checkpoints (
            thread_id TEXT NOT NULL,
            checkpoint_ns TEXT NOT NULL DEFAULT '',
            checkpoint_id TEXT NOT NULL,
            parent_checkpoint_id TEXT,
            type TEXT,
            checkpoint BLOB NOT NULL,
            metadata_type TEXT,
            metadata BLOB,
            PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id)
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE langgraph_checkpoint_writes (
            thread_id TEXT NOT NULL,
            checkpoint_ns TEXT NOT NULL DEFAULT '',
            checkpoint_id TEXT NOT NULL,
            task_id TEXT NOT NULL,
            idx INTEGER NOT NULL,
            channel TEXT NOT NULL,
            type TEXT,
            value BLOB NOT NULL,
            task_path TEXT NOT NULL DEFAULT '',
            PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id, task_id, idx)
        )
        """
    )

    class _FakeResult:
        def __init__(self, rows):
            self._rows = rows

        def fetchone(self):
            return self._rows[0] if self._rows else None

        def fetchall(self):
            return self._rows

    class _FakeAsyncSession:
        @asynccontextmanager
        async def begin(self):
            yield

        async def execute(self, stmt, params=None):
            sql = str(stmt)
            # 将 :param 转换为 sqlite :param 命名占位符
            cur = conn.execute(sql, params or {})
            if sql.lstrip().upper().startswith("SELECT"):
                return _FakeResult(cur.fetchall())
            conn.commit()
            return _FakeResult([])

    @asynccontextmanager
    async def _session_factory():
        yield _FakeAsyncSession()

    saver = MySQLCheckpointSaver(session_factory=_session_factory)
    cfg = {"configurable": {"thread_id": "t-mysql-1", "checkpoint_ns": ""}}
    ckpt = {
        "v": 1,
        "id": "ckpt-001",
        "ts": "2025-01-01T00:00:00Z",
        "channel_values": {"query": "统计销售额"},
        "channel_versions": {},
        "versions_seen": {},
    }
    saved_cfg = await saver.aput(cfg, ckpt, {"source": "loop", "step": 1}, {})
    await saver.aput_writes(saved_cfg, [("messages", "hello")], task_id="task-1")

    loaded = await saver.aget_tuple(cfg)
    assert loaded is not None
    assert loaded.checkpoint["id"] == "ckpt-001"
    assert loaded.pending_writes[0][2] == "hello"

    items = [item async for item in saver.alist(cfg)]
    assert len(items) == 1

    await saver.adelete_thread("t-mysql-1")
    assert await saver.aget_tuple(cfg) is None
    conn.close()


def test_sql_explainer_ast_fidelity_and_all_four_warnings():
    table_infos = [
        {
            "name": "fact_order",
            "columns": [
                {
                    "name": "order_amount",
                    "type": "decimal",
                    "role": "measure",
                    "alias": ["销售额"],
                },
                {
                    "name": "order_quantity",
                    "type": "int",
                    "role": "measure",
                    "alias": ["销量"],
                },
            ],
        },
        {
            "name": "dim_region",
            "columns": [
                {
                    "name": "region_name",
                    "type": "varchar",
                    "role": "dimension",
                    "alias": ["大区"],
                },
            ],
        },
    ]
    metric_infos = [
        {
            "name": "GMV",
            "description": "所有订单的成交金额总和",
            "relevant_columns": ["fact_order.order_amount"],
            "alias": [],
        }
    ]

    # 场景1：用户问了“华东 2025年”，但 SQL 实际没加 WHERE -> FILTER_GAP + HIGH_NULL
    sql_no_filter = (
        "SELECT region_name, SUM(order_amount) AS gmv, SUM(order_quantity) AS qty "
        "FROM fact_order JOIN dim_region ON fact_order.region_id = dim_region.region_id "
        "GROUP BY region_name ORDER BY gmv DESC LIMIT 1000"
    )
    rows_high_null = [
        {"region_name": "华北", "gmv": 1000.0, "qty": 10},
        {"region_name": None, "gmv": 200.0, "qty": 2},
        {"region_name": None, "gmv": 100.0, "qty": 1},
    ]
    card, col_meta, warnings = extract_sql_facts(
        safe_sql=sql_no_filter,
        query="统计华东 2025年各地区销售额",
        table_infos=table_infos,
        metric_infos=metric_infos,
        rows=rows_high_null,
        retrieved_value_infos=[
            ValueInfo(id="v1", column_id="dim_region.region_name", value="华东")
        ],
        max_limit=1000,
    )
    assert card["filters"] == []
    assert card["time_range"] is None
    assert card["metrics"][0]["certified"] is True
    assert set(card["source_tables"]) == {"fact_order", "dim_region"}
    codes = {w["code"] for w in warnings}
    assert "FILTER_GAP" in codes
    assert "HIGH_NULL" in codes

    fmt_map = {c["key"]: c["format"] for c in col_meta}
    assert fmt_map["gmv"] == "currency"
    assert fmt_map["qty"] == "integer"

    # 场景2：达到 max_limit 触发 TRUNCATED
    _, _, trunc_warnings = extract_sql_facts(
        safe_sql="SELECT region_name FROM dim_region LIMIT 5",
        query="查地区",
        table_infos=table_infos,
        metric_infos=[],
        rows=[{"region_name": "华北"}] * 5,
        max_limit=5,
    )
    assert any(w["code"] == "TRUNCATED" for w in trunc_warnings)

    # 场景3：0 行触发 EMPTY
    _, _, empty_warnings = extract_sql_facts(
        safe_sql="SELECT region_name FROM dim_region WHERE region_name = '未知' LIMIT 10",
        query="查未知地区",
        table_infos=table_infos,
        metric_infos=[],
        rows=[],
        max_limit=1000,
    )
    assert any(w["code"] == "EMPTY" for w in empty_warnings)

    # 场景4：CTE 中的 WHERE 条件应被抽取，且未在 SQL 中实际用到的指标不纳入 LogicCard.metrics
    cte_sql = (
        "WITH filtered AS ("
        "SELECT region_id, order_amount FROM fact_order WHERE order_amount > 100"
        ") SELECT region_id, SUM(order_amount) AS gmv FROM filtered GROUP BY region_id"
    )
    cte_card, _, _ = extract_sql_facts(
        safe_sql=cte_sql,
        query="查大额订单",
        table_infos=table_infos,
        metric_infos=[
            {
                "name": "GMV",
                "description": "成交总额",
                "relevant_columns": ["fact_order.order_amount"],
                "alias": [],
            },
            {
                "name": "AOV",
                "description": "平均订单量",
                "relevant_columns": ["fact_order.order_quantity"],
                "alias": [],
            },
        ],
        rows=[{"region_id": "R001", "gmv": 500.0}],
    )
    assert any("order_amount > 100" in f for f in cte_card["filters"])
    assert [m["name"] for m in cte_card["metrics"]] == ["GMV"]
