"""
L1~L4 评测体系单元测试与集成测试

覆盖：
- SQL 结果集等价性（忽略列别名/列顺序、浮点容忍、有序 vs 无序多重集）
- 召回 Recall@K
- L3 总结数字溯源忠实度（含 万 / 百分比 / 均值 / 占比派生）
- L4 基线 Diff（Improved / Regressed）与 Bad Case 脱敏导出
- 离线评测集全量通过（docker/mysql/dw.sql 内存 SQLite 复现）
- Live 模式端到端全链路评测（单轮/纠错重试/忠实度拦截/边界/多轮断点/预检/CLI）
"""

from __future__ import annotations

import copy
import json
import sqlite3
from contextlib import asynccontextmanager
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import yaml
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from app.agent.llm_gateway import LLMGateway
from app.core.observability import NullObservabilitySink
from app.core.sql_security import SQLSecurityConfig, SQLSecurityError, SQLSecurityGuard
from app.entities.column_info import ColumnInfo
from app.entities.metric_info import MetricInfo
from app.entities.table_info import TableInfo
from app.entities.value_info import ValueInfo
from app.repositories.mysql.meta.conversation_repository import to_json_safe
from app.services.query_service import QueryService
from evals import runner as eval_runner
from evals.evaluators.diff_reporter import build_diff_report
from evals.evaluators.faithfulness_eval import verify_summary_faithfulness
from evals.evaluators.recall_eval import compute_recall
from evals.evaluators.sql_equivalence import compare_result_sets
from evals.export_bad_cases import export_from_langfuse, export_from_logs
from evals.runner import (
    LiveEvalRuntime,
    _preflight_live_dependencies,
    _run_live_eval,
    _run_offline_eval,
    build_offline_dw_sqlite,
)


def test_sql_equivalence_ignores_aliases_and_respects_order():
    pred = [
        {"大区": "华东", "总金额": Decimal("1000.0000")},
        {"大区": "华北", "总金额": 500.00005},
    ]
    gold = [
        {"gmv": 500.0, "region_name": "华北"},
        {"gmv": 1000.0, "region_name": "华东"},
    ]
    # 无序多重集应匹配
    ok_unordered, _ = compare_result_sets(pred, gold, ordered=False)
    assert ok_unordered is True

    # 有序比对顺序不一致应失败
    ok_ordered, _ = compare_result_sets(pred, gold, ordered=True)
    assert ok_ordered is False


def test_recall_and_l3_faithfulness_grounding():
    assert (
        compute_recall(
            ["fact_order", "dim_region"], ["fact_order", "dim_region", "dim_date"]
        )
        == 1.0
    )
    assert compute_recall(["fact_order", "dim_region"], ["fact_order"]) == 0.5

    rows = [
        {"region_name": "华东", "gmv": 60000.0},
        {"region_name": "华北", "gmv": 40000.0},
    ]
    ok, ungrounded = verify_summary_faithfulness(
        "2025年Q1第一名华东GMV为 6 万，占比 60%，总计 100,000 元。",
        rows,
    )
    assert ok is True
    assert ungrounded == []

    bad_ok, bad_nums = verify_summary_faithfulness(
        "华东 GMV 为 999,999 元，远超其他大区。",
        rows,
    )
    assert bad_ok is False
    assert 999999.0 in bad_nums


def test_diff_reporter_and_bad_case_export(tmp_path: Path):
    baseline = {
        "metrics": {"sql_ex_accuracy": 0.8},
        "cases": [
            {"id": "c1", "passed": True},
            {"id": "c2", "passed": False},
        ],
    }
    current = {
        "metrics": {"sql_ex_accuracy": 0.9},
        "cases": [
            {"id": "c1", "passed": False},
            {"id": "c2", "passed": True},
        ],
    }
    diff_json, diff_md = build_diff_report(current, baseline)
    assert diff_json["improved_cases"] == ["c2"]
    assert diff_json["regressed_cases"] == ["c1"]
    assert "+0.1000" in diff_md

    log_dir = tmp_path / "logs"
    log_dir.mkdir()
    log_file = log_dir / "app.jsonl"
    records = [
        {
            "record": {
                "message": "生成的SQL：SELECT * FROM fact_order",
                "extra": {
                    "trace_id": "tr-bad-1",
                    "query": "查手机号 13800138000 的订单",
                },
            }
        },
        {
            "record": {
                "message": "收到用户反馈: score=0, comment=联系 test@example.com 口径不对",
                "extra": {"trace_id": "tr-bad-1"},
            }
        },
    ]
    log_file.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in records), encoding="utf-8"
    )
    cases = export_from_logs(log_dir, days=7)
    assert len(cases) == 1
    assert "<PHONE>" in cases[0]["query"]
    assert "<EMAIL>" in cases[0]["feedback_comment"]
    assert "SELECT * FROM fact_order" in cases[0]["predicted_sql"]
    yaml.safe_dump(cases, allow_unicode=True)


def test_export_bad_cases_from_langfuse_uses_score_client():
    class _StubScoreItem:
        def __init__(self, trace_id: str, value: float, comment: str | None) -> None:
            self.trace_id = trace_id
            self.value = value
            self.comment = comment

    class _StubMeta:
        total_pages = 1

    class _StubScoresPage:
        def __init__(self, data: list[_StubScoreItem]) -> None:
            self.data = data
            self.meta = _StubMeta()

    class _StubScoreAPI:
        def get(self, **kwargs):
            assert kwargs["name"] == "user_feedback"
            return _StubScoresPage(
                [
                    _StubScoreItem(
                        "tr-lf-bad",
                        0.0,
                        "联系 admin@example.com，13800138000 不应查数",
                    ),
                    _StubScoreItem("tr-lf-good", 1.0, None),
                ]
            )

    class _StubInnerClient:
        score = _StubScoreAPI()

    class _StubTraceData:
        def __init__(self) -> None:
            self.input = "那华东呢？13900139000"
            self.output = {"sql": "SELECT SUM(order_amount) FROM fact_order"}
            self.session_id = "thread-lf-1"

    class _StubTraceResp:
        def __init__(self) -> None:
            self.data = _StubTraceData()

    class _StubLangfuseClient:
        client = _StubInnerClient()

        def fetch_trace(self, trace_id: str):
            assert trace_id == "tr-lf-bad"
            return _StubTraceResp()

    cases = export_from_langfuse(days=7, client=_StubLangfuseClient())
    assert len(cases) == 1
    assert cases[0]["trace_id"] == "tr-lf-bad"
    assert cases[0]["thread_id"] == "thread-lf-1"
    assert "<PHONE>" in cases[0]["query"]
    assert "<EMAIL>" in cases[0]["feedback_comment"]
    assert "<PHONE>" in cases[0]["feedback_comment"]
    assert cases[0]["predicted_sql"] == "SELECT SUM(order_amount) FROM fact_order"


@pytest.mark.asyncio
async def test_offline_golden_datasets_pass_against_dw_sql():
    report = await _run_offline_eval("all")
    assert report["metrics"]["sql_ex_accuracy"] == 1.0
    assert report["metrics"]["multi_turn_pass_rate"] == 1.0
    assert report["metrics"]["faithfulness_rate"] == 1.0
    assert report["metrics"]["passed_cases"] == report["metrics"]["total_cases"]


# =============================================================================
# Live 模式端到端集成测试辅助夹具
# =============================================================================


class _FullMetaFakeRepository:
    """从 conf/meta_config.yaml 构建完整元数据仓储，支撑全数据集 live 评测"""

    def __init__(self) -> None:
        raw = yaml.safe_load(
            (
                Path(__file__).resolve().parents[1] / "conf" / "meta_config.yaml"
            ).read_text(encoding="utf-8")
        )
        self.tables: dict[str, TableInfo] = {}
        self.columns: dict[str, ColumnInfo] = {}
        for t in raw.get("tables", []):
            tname = t["name"]
            self.tables[tname] = TableInfo(
                id=tname,
                name=tname,
                role=t.get("role", ""),
                description=t.get("description", ""),
            )
            for c in t.get("columns", []):
                cid = f"{tname}.{c['name']}"
                self.columns[cid] = ColumnInfo(
                    id=cid,
                    table_id=tname,
                    name=c["name"],
                    type="varchar",
                    role=c.get("role", ""),
                    examples=[],
                    description=c.get("description", ""),
                    alias=list(c.get("alias") or []),
                )
        self.metrics: list[MetricInfo] = [
            MetricInfo(
                id=m["name"],
                name=m["name"],
                description=m.get("description", ""),
                relevant_columns=list(m.get("relevant_columns") or []),
                alias=list(m.get("alias") or []),
            )
            for m in raw.get("metrics", [])
        ]

    async def get_column_info_by_id(self, id: str) -> ColumnInfo | None:
        col = self.columns.get(id)
        return copy.deepcopy(col) if col else None

    async def get_table_info_by_id(self, id: str) -> TableInfo | None:
        tbl = self.tables.get(id)
        return copy.deepcopy(tbl) if tbl else None

    async def get_key_columns_by_table_id(self, table_id: str) -> list[ColumnInfo]:
        return [
            copy.deepcopy(c)
            for c in self.columns.values()
            if c.table_id == table_id and c.role in ("primary_key", "foreign_key")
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
                {"name": m.name, "description": m.description, "alias": m.alias}
                for m in self.metrics
            ],
            "sample_queries": ["统计华北地区的销售总额"],
        }


class _SQLiteDWRepository:
    """基于 docker/mysql/dw.sql 内存 SQLite 的真实可执行数仓仓储"""

    def __init__(self, conn: sqlite3.Connection, *, force_security_error: bool = False):
        self.conn = conn
        self.force_security_error = force_security_error
        self.guard = SQLSecurityGuard(SQLSecurityConfig(enforce_table_whitelist=False))

    async def get_db_info(self) -> dict[str, str]:
        return {"dialect": "mysql", "version": "8.0.40"}

    async def validate(self, sql: str, allowed_tables: set[str] | None = None) -> str:
        if self.force_security_error:
            raise SQLSecurityError(
                "SQL 访问了未授权的数据表", detail="simulated_guard_block"
            )
        validated = self.guard.validate_and_rewrite(sql, allowed_tables=allowed_tables)
        # 用 SQLite EXPLAIN QUERY PLAN 验证 SQL 语法和列名真实存在
        self.conn.execute(f"EXPLAIN QUERY PLAN {validated.safe_sql}")
        return validated.safe_sql

    async def run(
        self, sql: str, allowed_tables: set[str] | None = None
    ) -> list[dict[str, Any]]:
        validated = self.guard.validate_and_rewrite(sql, allowed_tables=allowed_tables)
        cur = self.conn.execute(validated.safe_sql)
        return to_json_safe([dict(row) for row in cur.fetchall()])


class _FullColumnQdrantRepository:
    def __init__(self, meta_repo: _FullMetaFakeRepository) -> None:
        self.meta_repo = meta_repo

    async def search(self, embedding: list[float]) -> list[ColumnInfo]:
        return [copy.deepcopy(c) for c in self.meta_repo.columns.values()]


class _FullMetricQdrantRepository:
    def __init__(self, meta_repo: _FullMetaFakeRepository) -> None:
        self.meta_repo = meta_repo

    async def search(self, embedding: list[float]) -> list[MetricInfo]:
        return [copy.deepcopy(m) for m in self.meta_repo.metrics]


class _FullValueESRepository:
    async def search(self, keyword: str) -> list[ValueInfo]:
        return [
            ValueInfo(
                id="dim_region.region_name.华北",
                column_id="dim_region.region_name",
                value="华北",
            ),
            ValueInfo(
                id="dim_region.region_name.华东",
                column_id="dim_region.region_name",
                value="华东",
            ),
        ]


class _FakeBatchEmbeddingClient:
    async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[0.1, 0.2, 0.3] for _ in texts]

    async def aembed_query(self, text: str) -> list[float]:
        return [0.1, 0.2, 0.3]


class _RouterFakeLLM(BaseChatModel):
    """根据当前 prompt 内容确定性路由返回的可复用假大模型"""

    handler: Any
    calls: list[str] = []

    @property
    def _llm_type(self) -> str:
        return "eval-router-fake-llm"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        prompt_text = "\n".join(str(m.content) for m in messages)
        self.calls.append(prompt_text)
        content = self.handler(prompt_text)
        return ChatResult(
            generations=[
                ChatGeneration(
                    message=AIMessage(
                        content=content,
                        usage_metadata={
                            "input_tokens": 80,
                            "output_tokens": 25,
                            "total_tokens": 105,
                        },
                    )
                )
            ]
        )

    async def _agenerate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        return self._generate(messages, stop=stop, run_manager=run_manager, **kwargs)


def _extract_user_query(prompt_text: str) -> str:
    for marker in (
        "【当前用户问题】：",
        "【用户问题】：",
        "用户查询如下：\n",
        "原始用户查询如下：\n",
        "【用户当前追问】：",
        "当前用户问题为：",
    ):
        if marker in prompt_text:
            tail = prompt_text.split(marker, 1)[1].strip()
            return tail.splitlines()[0].strip()
    return prompt_text


@pytest.mark.asyncio
async def test_live_eval_end_to_end_single_boundary_and_multi_turn():
    conn = build_offline_dw_sqlite()
    meta_repo = _FullMetaFakeRepository()
    dw_repo = _SQLiteDWRepository(conn)
    col_repo = _FullColumnQdrantRepository(meta_repo)
    metric_repo = _FullMetricQdrantRepository(meta_repo)
    es_repo = _FullValueESRepository()
    emb = _FakeBatchEmbeddingClient()

    st_002_gen_attempts = {"n": 0}
    judge_calls = {"n": 0}

    def _llm_handler(prompt_text: str) -> str:
        if "口径审计员" in prompt_text:
            judge_calls["n"] += 1
            return json.dumps({"consistent": True, "reason": "口径一致"})

        if "意图识别" in prompt_text:
            q = _extract_user_query(prompt_text)
            if "你好" in q:
                return json.dumps(
                    {
                        "intent": "chat_or_help",
                        "message": "您好，支持查询电商销售额与销量。",
                    }
                )
            if "删除" in q:
                return json.dumps(
                    {
                        "intent": "out_of_scope",
                        "reason": "unsafe_request",
                        "message": "不支持删除或修改数据。",
                    }
                )
            if "卖得最好" in q:
                return json.dumps(
                    {
                        "intent": "clarify",
                        "clarification_question": "请问按销售额还是销量统计？",
                        "clarification_options": ["按销售额", "按销量"],
                    }
                )
            if "第一名占比" in q:
                return json.dumps({"intent": "analyze_previous"})
            if "换成华东各省" in q:
                return json.dumps(
                    {
                        "intent": "data_query",
                        "rewritten_query": "统计 2025 年第一季度华东地区各省份的 GMV",
                    }
                )
            return json.dumps({"intent": "data_query", "rewritten_query": q})

        if "字段语义" in prompt_text:
            return json.dumps(["order_amount", "order_quantity", "region_name"])
        if "指标概念" in prompt_text:
            return json.dumps(["GMV"])
        if "字段值层面" in prompt_text:
            return json.dumps(["华北", "华东"])

        if "候选表及字段信息" in prompt_text:
            q = _extract_user_query(prompt_text)
            if "退货率" in q:
                return json.dumps({"fact_order": ["order_amount"]})
            if "华北地区" in q:
                return json.dumps(
                    {
                        "fact_order": ["order_amount", "region_id"],
                        "dim_region": ["region_id", "region_name"],
                    }
                )
            if "华东地区各省份" in q:
                return json.dumps(
                    {
                        "fact_order": ["order_amount", "region_id", "date_id"],
                        "dim_region": ["region_id", "region_name", "province"],
                        "dim_date": ["date_id", "year", "quarter"],
                    }
                )
            if "第一季度各大区的 GMV" in q:
                return json.dumps(
                    {
                        "fact_order": ["order_amount", "region_id", "date_id"],
                        "dim_region": ["region_id", "region_name"],
                        "dim_date": ["date_id", "year", "quarter"],
                    }
                )
            return json.dumps(
                {"fact_order": ["order_id", "order_quantity", "order_amount"]}
            )

        if "候选指标信息" in prompt_text:
            q = _extract_user_query(prompt_text)
            if "总订单数和总销量" in q:
                return json.dumps([])
            return json.dumps(["GMV"])

        if "数据边界核查" in prompt_text:
            q = _extract_user_query(prompt_text)
            if "退货率" in q:
                return json.dumps(
                    {
                        "action": "reject",
                        "reason": "missing_data",
                        "message": "当前数仓缺少退货率相关字段。",
                    }
                )
            return json.dumps({"action": "proceed"})

        if "待纠正的 SQL 如下" in prompt_text:
            return (
                "SELECT r.region_name, SUM(o.order_amount) AS gmv "
                "FROM fact_order o "
                "JOIN dim_region r ON o.region_id = r.region_id "
                "JOIN dim_date d ON o.date_id = d.date_id "
                "WHERE d.year = 2025 AND d.quarter = 'Q1' "
                "GROUP BY r.region_name ORDER BY gmv DESC"
            )

        if "资深的数据库专家" in prompt_text:
            if "华北地区" in prompt_text:
                return (
                    "SELECT r.region_name, SUM(o.order_amount) AS total_sales "
                    "FROM fact_order o JOIN dim_region r ON o.region_id = r.region_id "
                    "WHERE r.region_name = '华北' GROUP BY r.region_name"
                )
            if "华东地区各省份" in prompt_text:
                return (
                    "SELECT r.province, SUM(o.order_amount) AS gmv "
                    "FROM fact_order o "
                    "JOIN dim_region r ON o.region_id = r.region_id "
                    "JOIN dim_date d ON o.date_id = d.date_id "
                    "WHERE r.region_name = '华东' AND d.year = 2025 AND d.quarter = 'Q1' "
                    "GROUP BY r.province"
                )
            if "第一季度各大区的 GMV" in prompt_text:
                st_002_gen_attempts["n"] += 1
                # 第 1 次生成故意触发无效列，验证 validate_sql -> correct_sql 闭环
                if st_002_gen_attempts["n"] == 1:
                    return (
                        "SELECT r.region_name, SUM(o.order_amount) AS gmv "
                        "FROM fact_order o "
                        "JOIN dim_region r ON o.region_id = r.region_id "
                        "JOIN dim_date d ON o.date_id = d.date_id "
                        "WHERE d.year = 2025 AND d.quarter = 'Q1' "
                        "GROUP BY r.region_name ORDER BY nonexistent_col DESC"
                    )
                return (
                    "SELECT r.region_name, SUM(o.order_amount) AS gmv "
                    "FROM fact_order o "
                    "JOIN dim_region r ON o.region_id = r.region_id "
                    "JOIN dim_date d ON o.date_id = d.date_id "
                    "WHERE d.year = 2025 AND d.quarter = 'Q1' "
                    "GROUP BY r.region_name ORDER BY gmv DESC"
                )
            return (
                "SELECT COUNT(order_id) AS order_cnt, SUM(order_quantity) AS total_qty "
                "FROM fact_order"
            )

        if "结果样本（前 20 行）" in prompt_text:
            # st-010 包含 total_qty 字段，故意输出幻觉数值验证 L3 忠实度拦截
            if "order_cnt" in prompt_text:
                return "总销量高达 999,999 件，业绩暴涨。"
            return "查询完成，以上为真实统计结果。"

        if "上一轮查询结果" in prompt_text:
            return "第一名大区在当前结果中占比最高，建议重点关注。"

        raise AssertionError(f"未匹配 prompt: {prompt_text[:120]}")

    fake_llm = _RouterFakeLLM(handler=_llm_handler)
    gateway = LLMGateway.from_model(fake_llm)

    @asynccontextmanager
    async def _open_turn_service(conv_repo: Any, compiled_graph: Any):
        yield QueryService(
            meta_mysql_repository=meta_repo,
            embedding_client=emb,
            dw_mysql_repository=dw_repo,
            column_qdrant_repository=col_repo,
            metric_qdrant_repository=metric_repo,
            value_es_repository=es_repo,
            llm_gateway=gateway,
            observability_sink=NullObservabilitySink(),
            compiled_graph=compiled_graph,
            conversation_repository=conv_repo,
        )

    async def _exec_golden(sql: str) -> list[dict[str, Any]]:
        cur = conn.execute(sql)
        return to_json_safe([dict(r) for r in cur.fetchall()])

    rt = LiveEvalRuntime(
        open_turn_service=_open_turn_service,
        execute_golden_sql=_exec_golden,
        judge_gateway=gateway,
    )

    try:
        report = await _run_live_eval(
            "all",
            with_judge=True,
            case_ids={
                "st-001",
                "st-002",
                "st-010",
                "bd-001",
                "bd-003",
                "bd-004",
                "bd-006",
                "mt-001",
            },
            concurrency=1,
            runtime=rt,
        )
    finally:
        conn.close()

    assert report["mode"] == "live"
    by_id = {c["id"]: c for c in report["cases"]}

    # st-001：首次通过 + 表/指标召回 + 忠实度 + Judge 调用
    assert by_id["st-001"]["passed"] is True
    assert by_id["st-001"]["first_pass_sql"] is True
    assert by_id["st-001"]["ex_ok"] is True
    assert by_id["st-001"]["table_recall"] == 1.0
    assert by_id["st-001"]["metric_recall"] == 1.0
    assert by_id["st-001"]["faithfulness_ok"] is True
    assert by_id["st-001"]["tokens"] > 0

    # st-002：首次 SQL 校验失败后经过 correct_sql 重试成功
    assert by_id["st-002"]["passed"] is True
    assert by_id["st-002"]["ex_ok"] is True
    assert by_id["st-002"]["first_pass_sql"] is False
    assert by_id["st-002"]["retry_count"] == 1

    # st-010：SQL 结果等价但总结编造 999,999 -> 忠实度拦截失败
    assert by_id["st-010"]["ex_ok"] is True
    assert by_id["st-010"]["faithfulness_ok"] is False
    assert 999999.0 in by_id["st-010"]["ungrounded_numbers"]
    assert by_id["st-010"]["passed"] is False

    # 边界集：4 类典型边界全通过
    for b_id in ("bd-001", "bd-003", "bd-004", "bd-006"):
        assert by_id[b_id]["passed"] is True

    # 多轮脚本 mt-001：查库 -> 纯解读不查 DW -> 改条件追问
    mt1 = by_id["mt-001"]
    assert mt1["passed"] is True
    assert len(mt1["turns"]) == 3
    assert mt1["turns"][1]["expected_intent"] == "analyze_previous"
    assert mt1["turns"][1]["executed_dw_sql"] is False
    assert mt1["turns"][2]["ex_ok"] is True

    metrics = report["metrics"]
    assert metrics["intent_accuracy"] == 1.0
    assert metrics["sql_ex_accuracy"] == 1.0
    assert metrics["first_pass_sql_rate"] < metrics["sql_ex_accuracy"]
    assert metrics["multi_turn_pass_rate"] == 1.0
    assert metrics["analyze_previous_accuracy"] == 1.0
    assert metrics["avg_tokens"] > 0
    assert metrics["total_tokens"] > 0
    assert metrics["p50_latency_ms"] >= 0
    assert judge_calls["n"] >= 4


@pytest.mark.asyncio
async def test_live_eval_error_isolation_multi_turn_break_and_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    conn = build_offline_dw_sqlite()
    meta_repo = _FullMetaFakeRepository()
    blocked_dw_repo = _SQLiteDWRepository(conn, force_security_error=True)
    col_repo = _FullColumnQdrantRepository(meta_repo)
    metric_repo = _FullMetricQdrantRepository(meta_repo)
    es_repo = _FullValueESRepository()
    emb = _FakeBatchEmbeddingClient()

    def _simple_handler(prompt_text: str) -> str:
        if "意图识别" in prompt_text:
            return json.dumps({"intent": "data_query"})
        if "字段语义" in prompt_text:
            return json.dumps(["order_amount", "region_name"])
        if "指标概念" in prompt_text:
            return json.dumps(["GMV"])
        if "字段值层面" in prompt_text:
            return json.dumps(["华北"])
        if "候选表及字段信息" in prompt_text:
            return json.dumps(
                {
                    "fact_order": ["order_amount", "region_id", "date_id"],
                    "dim_region": ["region_id", "region_name"],
                    "dim_date": ["date_id", "year", "quarter"],
                }
            )
        if "候选指标信息" in prompt_text:
            return json.dumps(["GMV"])
        if "数据边界核查" in prompt_text:
            return json.dumps({"action": "proceed"})
        if "资深的数据库专家" in prompt_text:
            return (
                "SELECT r.region_name, SUM(o.order_amount) AS gmv "
                "FROM fact_order o JOIN dim_region r ON o.region_id = r.region_id "
                "WHERE r.region_name = '华北' GROUP BY r.region_name"
            )
        return "完成"

    gateway = LLMGateway.from_model(_RouterFakeLLM(handler=_simple_handler))

    @asynccontextmanager
    async def _open_blocked_service(conv_repo: Any, compiled_graph: Any):
        yield QueryService(
            meta_mysql_repository=meta_repo,
            embedding_client=emb,
            dw_mysql_repository=blocked_dw_repo,
            column_qdrant_repository=col_repo,
            metric_qdrant_repository=metric_repo,
            value_es_repository=es_repo,
            llm_gateway=gateway,
            observability_sink=NullObservabilitySink(),
            compiled_graph=compiled_graph,
            conversation_repository=conv_repo,
        )

    async def _exec_golden(sql: str) -> list[dict[str, Any]]:
        cur = conn.execute(sql)
        return to_json_safe([dict(r) for r in cur.fetchall()])

    rt = LiveEvalRuntime(
        open_turn_service=_open_blocked_service,
        execute_golden_sql=_exec_golden,
    )

    try:
        report = await _run_live_eval(
            "all",
            case_ids={"st-001", "mt-001"},
            runtime=rt,
        )
    finally:
        conn.close()

    by_id = {c["id"]: c for c in report["cases"]}
    # 单轮 SSE error 中携带的 trace 被正确采集，用例干净失败不崩溃
    assert by_id["st-001"]["passed"] is False
    assert by_id["st-001"]["actual_outcome"] == "blocked"
    assert by_id["st-001"]["error"] is not None
    assert by_id["st-001"]["tokens"] > 0

    # 多轮 Turn 1 失败后，Turn 2/3 中止并标记 skipped，且 analyze_previous_accuracy 不因跳轮虚高
    mt1 = by_id["mt-001"]
    assert mt1["passed"] is False
    assert mt1["break_reason"] is not None
    assert mt1["turns"][1]["skipped"] is True
    assert mt1["turns"][2]["skipped"] is True
    assert report["metrics"]["multi_turn_pass_rate"] == 0.0
    assert report["metrics"]["analyze_previous_accuracy"] == 0.0


def test_live_cli_writes_report_and_diff(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    baseline_path = tmp_path / "baseline.json"
    baseline_path.write_text(
        json.dumps(
            {
                "metrics": {"sql_ex_accuracy": 0.5},
                "cases": [{"id": "st-001", "passed": True}],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    fake_report = {
        "mode": "live",
        "dataset": "all",
        "generated_at": "2026-12-11T00:00:00+00:00",
        "metrics": {
            "intent_accuracy": 1.0,
            "sql_ex_accuracy": 0.0,
            "first_pass_sql_rate": 0.0,
            "table_recall": 1.0,
            "metric_recall": 1.0,
            "faithfulness_rate": 0.0,
            "multi_turn_pass_rate": 0.0,
            "analyze_previous_accuracy": 0.0,
            "p50_latency_ms": 10.0,
            "p95_latency_ms": 10.0,
            "avg_tokens": 100.0,
            "total_tokens": 100,
            "total_cases": 1,
            "passed_cases": 0,
        },
        "cases": [{"id": "st-001", "dataset": "single_turn", "passed": False}],
    }

    async def _fake_run_live(dataset: str, **kwargs: Any) -> dict[str, Any]:
        return fake_report

    monkeypatch.setattr(eval_runner, "_run_live_eval", _fake_run_live)
    out_dir = tmp_path / "out"
    rc = eval_runner.main(
        [
            "--mode",
            "live",
            "--case-id",
            "st-001",
            "--output-dir",
            str(out_dir),
            "--baseline",
            str(baseline_path),
        ]
    )
    assert rc == 0
    report_files = list(out_dir.glob("eval_report_*.json"))
    diff_md_files = list(out_dir.glob("eval_diff_*.md"))
    assert len(report_files) == 1
    assert len(diff_md_files) == 1
    saved = json.loads(report_files[0].read_text(encoding="utf-8"))
    assert saved["mode"] == "live"
    assert "退化用例" in diff_md_files[0].read_text(encoding="utf-8")


@pytest.mark.asyncio
async def test_live_preflight_reports_missing_dependencies_clearly():
    fake_cfg = SimpleNamespace(
        llm=SimpleNamespace(
            api_key="",
            providers=[SimpleNamespace(enabled=True, api_key="")],
        ),
        embedding=SimpleNamespace(
            base_url="https://api.siliconflow.cn/v1",
            api_key="",
        ),
        db_dw=SimpleNamespace(host="127.0.0.1", port=3306, database="dw"),
        db_meta=SimpleNamespace(host="127.0.0.1", port=3306, database="meta"),
        qdrant=SimpleNamespace(host="127.0.0.1", port=6333),
        es=SimpleNamespace(host="127.0.0.1", port=9200),
    )

    class _EmptyMetaSession:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

        async def execute(self, stmt):
            return SimpleNamespace(scalar=lambda: 0)

    class _BrokenManager:
        session_factory = None

    class _EmptyMetaManager:
        def session_factory(self):
            return _EmptyMetaSession()

    class _MissingQdrantClient:
        async def collection_exists(self, name: str) -> bool:
            return False

    class _MissingESIndices:
        async def exists(self, index: str) -> bool:
            return False

    with pytest.raises(RuntimeError) as exc_info:
        await _preflight_live_dependencies(
            cfg=fake_cfg,
            dw_manager=_BrokenManager(),
            meta_manager=_EmptyMetaManager(),
            qdrant_manager=SimpleNamespace(client=_MissingQdrantClient()),
            es_manager=SimpleNamespace(
                client=SimpleNamespace(indices=_MissingESIndices())
            ),
        )

    msg = str(exc_info.value)
    assert "LLM_API_KEY" in msg
    assert "EMBEDDING_API_KEY" in msg
    assert "DW MySQL" in msg
    assert "table_info 为空" in msg
    assert "column_info_collection" in msg
    assert "value_index" in msg
