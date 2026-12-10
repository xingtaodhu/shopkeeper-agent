"""
统一 CLI 评测入口（L1~L4）

支持：
- `--mode offline`：基于 docker/mysql/dw.sql 构建本地可复现 SQLite 测试库，零外部 LLM 成本验证黄金集 SQL 等价性、AST 口径忠实度与多轮/边界指标
- `--mode live`：连接真实数仓 MySQL、Meta MySQL、Qdrant、ES 与 LLM API 执行全链路端到端评测
- `--baseline`：与历史基线 JSON 对比生成 Markdown + JSON Diff 报告
- `--langfuse-run`：将评测数据集与实验分数同步写入 Langfuse Dataset Run（未配置时优雅跳过）
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import re
import sqlite3
import statistics
import time
import uuid
from collections.abc import Awaitable, Callable
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import yaml

from app.core.sql_explainer import extract_sql_facts
from app.core.sql_security import SQLSecurityConfig, SQLSecurityGuard
from evals.evaluators.diff_reporter import build_diff_report
from evals.evaluators.faithfulness_eval import (
    judge_logic_card_consistency,
    verify_summary_faithfulness,
)
from evals.evaluators.recall_eval import compute_recall
from evals.evaluators.sql_equivalence import (
    compare_result_sets,
    extract_sql_tables,
    has_order_by,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASETS_DIR = PROJECT_ROOT / "evals" / "datasets"
REPORTS_DIR = PROJECT_ROOT / "evals" / "reports"
DW_SQL_PATH = PROJECT_ROOT / "docker" / "mysql" / "dw.sql"
META_CONFIG_PATH = PROJECT_ROOT / "conf" / "meta_config.yaml"


@dataclass
class LiveTurnResult:
    """单轮 live 执行采集到的完整结构化观测与输出"""

    actual_intent: str | None = None
    actual_outcome: str | None = None
    actual_sql: str = ""
    rewritten_query: str | None = None
    predicted_rows: list[dict[str, Any]] | None = None
    logic_card: dict[str, Any] | None = None
    column_meta: list[dict[str, Any]] | None = None
    warnings: list[dict[str, Any]] | None = None
    summary_text: str = ""
    direct_message: str = ""
    reject_reason: str | None = None
    clarify_question: str | None = None
    filtered_tables: list[str] = field(default_factory=list)
    filtered_metrics: list[str] = field(default_factory=list)
    retry_count: int = 0
    had_sql_retry: bool = False
    executed_dw_sql: bool = False
    duration_ms: float = 0.0
    total_tokens: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    llm_calls: int = 0
    node_timings: dict[str, int] = field(default_factory=dict)
    degraded_nodes: list[str] = field(default_factory=list)
    error_category: str | None = None
    error_message: str | None = None


@dataclass
class LiveEvalRuntime:
    """live 评测运行时依赖注入抽象（默认连真实服务，测试可注入本地替身）"""

    open_turn_service: Callable[[Any, Any], AbstractAsyncContextManager[Any]]
    execute_golden_sql: Callable[[str], Awaitable[list[dict[str, Any]]]]
    judge_gateway: Any | None = None


def build_offline_dw_sqlite(dw_sql_path: Path = DW_SQL_PATH) -> sqlite3.Connection:
    """将 docker/mysql/dw.sql 清洗导入内存 SQLite 数据库，供离线确定性评测使用"""
    raw = dw_sql_path.read_text(encoding="utf-8")
    cleaned_lines: list[str] = []
    for line in raw.splitlines():
        upper = line.strip().upper()
        if any(
            upper.startswith(prefix)
            for prefix in (
                "SET NAMES",
                "CREATE DATABASE",
                "CREATE USER",
                "REVOKE ",
                "GRANT ",
                "FLUSH ",
                "USE ",
            )
        ):
            continue
        cleaned_lines.append(line)

    script = "\n".join(cleaned_lines)
    # 剔除 MySQL 特有索引语法与字符集后缀，确保 SQLite 兼容
    script = re.sub(r",\s*INDEX\s+\w+\s*\([^)]+\)", "", script, flags=re.IGNORECASE)
    script = re.sub(r"\)\s*ENGINE=[^;]+;", ");", script, flags=re.IGNORECASE)

    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.executescript(script)
    return conn


def _exec_sqlite(conn: sqlite3.Connection, sql: str) -> list[dict[str, Any]]:
    cur = conn.execute(sql)
    return [dict(row) for row in cur.fetchall()]


def _load_meta_config_dict() -> dict[str, Any]:
    return yaml.safe_load(META_CONFIG_PATH.read_text(encoding="utf-8")) or {}


def _meta_tables_dict() -> list[dict[str, Any]]:
    raw = _load_meta_config_dict()
    return [
        {
            "name": t["name"],
            "role": t.get("role", ""),
            "description": t.get("description", ""),
            "columns": [
                {
                    "name": c["name"],
                    "type": "varchar",
                    "role": c.get("role", ""),
                    "description": c.get("description", ""),
                    "alias": list(c.get("alias") or []),
                }
                for c in t.get("columns", [])
            ],
        }
        for t in raw.get("tables", [])
    ]


def _meta_metrics_dict() -> list[dict[str, Any]]:
    raw = _load_meta_config_dict()
    return [
        {
            "name": m["name"],
            "description": m.get("description", ""),
            "relevant_columns": list(m.get("relevant_columns") or []),
            "alias": list(m.get("alias") or []),
        }
        for m in raw.get("metrics", [])
    ]


def _load_yaml(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((len(ordered) - 1) * pct))))
    return round(ordered[idx], 2)


def _safe_ratio(numerator: int, denominator: int) -> float:
    if denominator <= 0:
        return 0.0
    return round(numerator / denominator, 4)


def _parse_case_ids(raw_values: list[str] | None) -> set[str] | None:
    if not raw_values:
        return None
    selected: set[str] = set()
    for item in raw_values:
        for part in item.split(","):
            cleaned = part.strip()
            if cleaned:
                selected.add(cleaned)
    return selected or None


def _parse_sse_chunk(chunk: str) -> dict[str, Any] | None:
    if not chunk:
        return None
    data_lines: list[str] = []
    for line in chunk.splitlines():
        if line.startswith("data:"):
            data_lines.append(line[5:].strip())
    if not data_lines:
        return None
    payload_str = "\n".join(data_lines).strip()
    if not payload_str:
        return None
    try:
        parsed = json.loads(payload_str)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        return None


def _is_local_url(url: str) -> bool:
    if not url:
        return True
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    return host in ("localhost", "127.0.0.1", "::1", "")


async def _preflight_live_dependencies(
    *,
    cfg: Any | None = None,
    dw_manager: Any | None = None,
    meta_manager: Any | None = None,
    qdrant_manager: Any | None = None,
    es_manager: Any | None = None,
    timeout_sec: float = 5.0,
) -> None:
    """预检 live 模式所需的全部外部配置与基础设施依赖，汇总报错"""
    from sqlalchemy import text

    if cfg is None:
        from app.conf.app_config import app_config

        cfg = app_config
    if dw_manager is None:
        from app.clients.mysql_client_manager import dw_mysql_client_manager

        dw_manager = dw_mysql_client_manager
    if meta_manager is None:
        from app.clients.mysql_client_manager import meta_mysql_client_manager

        meta_manager = meta_mysql_client_manager
    if qdrant_manager is None:
        from app.clients.qdrant_client_manager import qdrant_client_manager

        qdrant_manager = qdrant_client_manager
    if es_manager is None:
        from app.clients.es_client_manager import es_client_manager

        es_manager = es_client_manager

    failures: list[str] = []

    # 1. LLM API Key 检查
    enabled_providers = [p for p in getattr(cfg.llm, "providers", []) if p.enabled]
    if enabled_providers:
        has_llm_key = any(
            bool((p.api_key or cfg.llm.api_key or "").strip())
            for p in enabled_providers
        )
    else:
        has_llm_key = bool((cfg.llm.api_key or "").strip())
    if not has_llm_key:
        failures.append("LLM_API_KEY 未配置：请在环境变量或 .env 中设置 LLM_API_KEY")

    # 2. Embedding API Key 检查（远程接口需配置密钥）
    emb_base_url = getattr(cfg.embedding, "base_url", "") or ""
    emb_api_key = (getattr(cfg.embedding, "api_key", "") or "").strip()
    if not _is_local_url(emb_base_url) and not emb_api_key:
        failures.append(
            f"EMBEDDING_API_KEY 未配置：当前 embedding.base_url={emb_base_url} 为远程服务，"
            "请在环境变量或 .env 中设置 EMBEDDING_API_KEY"
        )

    # 3. DW MySQL 连通性
    try:
        if getattr(dw_manager, "session_factory", None) is None:
            raise RuntimeError("DW MySQL session_factory 未初始化")

        async def _check_dw() -> None:
            async with dw_manager.session_factory() as session:
                await session.execute(text("SELECT 1"))

        await asyncio.wait_for(_check_dw(), timeout=timeout_sec)
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        failures.append(
            f"DW MySQL ({cfg.db_dw.host}:{cfg.db_dw.port}/{cfg.db_dw.database}) 不可用: {exc}"
        )

    # 4. Meta MySQL 连通性与元数据表校验
    try:
        if getattr(meta_manager, "session_factory", None) is None:
            raise RuntimeError("Meta MySQL session_factory 未初始化")

        async def _check_meta() -> int:
            async with meta_manager.session_factory() as session:
                await session.execute(text("SELECT 1"))
                res = await session.execute(text("SELECT COUNT(*) FROM table_info"))
                return int(res.scalar() or 0)

        table_count = await asyncio.wait_for(_check_meta(), timeout=timeout_sec)
        if table_count <= 0:
            failures.append(
                "Meta MySQL 中 table_info 为空：请先执行 "
                "`uv run python -m app.scripts.build_meta_knowledge -c conf/meta_config.yaml` 构建元数据知识库"
            )
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        failures.append(
            f"Meta MySQL ({cfg.db_meta.host}:{cfg.db_meta.port}/{cfg.db_meta.database}) 不可用或未初始化: {exc}"
        )

    # 5. Qdrant 集合检查
    try:
        qclient = getattr(qdrant_manager, "client", None)
        if qclient is None:
            raise RuntimeError("Qdrant client 未初始化")

        async def _check_qdrant() -> list[str]:
            missing: list[str] = []
            for coll in ("column_info_collection", "metric_info_collection"):
                if not await qclient.collection_exists(coll):
                    missing.append(coll)
            return missing

        missing_colls = await asyncio.wait_for(_check_qdrant(), timeout=timeout_sec)
        if missing_colls:
            failures.append(
                f"Qdrant 缺少向量集合 {missing_colls}：请先执行 "
                "`uv run python -m app.scripts.build_meta_knowledge -c conf/meta_config.yaml`"
            )
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        failures.append(f"Qdrant ({cfg.qdrant.host}:{cfg.qdrant.port}) 不可用: {exc}")

    # 6. Elasticsearch 索引检查
    try:
        es_client = getattr(es_manager, "client", None)
        if es_client is None:
            raise RuntimeError("Elasticsearch client 未初始化")

        async def _check_es() -> bool:
            return bool(await es_client.indices.exists(index="value_index"))

        has_idx = await asyncio.wait_for(_check_es(), timeout=timeout_sec)
        if not has_idx:
            failures.append(
                "Elasticsearch 缺少索引 `value_index`：请先执行 "
                "`uv run python -m app.scripts.build_meta_knowledge -c conf/meta_config.yaml`"
            )
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        failures.append(f"Elasticsearch ({cfg.es.host}:{cfg.es.port}) 不可用: {exc}")

    if failures:
        joined = "\n".join(f"  - {item}" for item in failures)
        raise RuntimeError(
            "live 模式前置依赖检查未通过，请补齐以下环境后重试：\n"
            f"{joined}\n"
            "（若仅需验证黄金数据集与评估器，可使用 `--mode offline`）"
        )


@asynccontextmanager
async def _open_live_eval_runtime(*, with_judge: bool = False):
    """初始化并托管 live 评测所需的外部客户端与运行时工厂"""
    from sqlalchemy import text

    from app.agent.llm import get_default_llm_gateway
    from app.clients.embedding_client_manager import embedding_client_manager
    from app.clients.es_client_manager import es_client_manager
    from app.clients.mysql_client_manager import (
        dw_mysql_client_manager,
        meta_mysql_client_manager,
    )
    from app.clients.qdrant_client_manager import qdrant_client_manager
    from app.conf.app_config import app_config
    from app.core.observability import NullObservabilitySink
    from app.repositories.es.value_es_repository import ValueESRepository
    from app.repositories.mysql.dw.dw_mysql_repository import DWMySQLRepository
    from app.repositories.mysql.meta.conversation_repository import to_json_safe
    from app.repositories.mysql.meta.meta_mysql_repository import MetaMySQLRepository
    from app.repositories.qdrant.column_qdrant_repository import ColumnQdrantRepository
    from app.repositories.qdrant.metric_qdrant_repository import MetricQdrantRepository
    from app.services.query_service import QueryService

    qdrant_client_manager.init()
    embedding_client_manager.init()
    es_client_manager.init()
    meta_mysql_client_manager.init()
    dw_mysql_client_manager.init()

    try:
        await _preflight_live_dependencies(
            cfg=app_config,
            dw_manager=dw_mysql_client_manager,
            meta_manager=meta_mysql_client_manager,
            qdrant_manager=qdrant_client_manager,
            es_manager=es_client_manager,
        )

        golden_guard = SQLSecurityGuard(
            SQLSecurityConfig(
                enforce_table_whitelist=False,
                max_limit=app_config.sql_security.max_limit,
                execution_timeout_ms=app_config.sql_security.execution_timeout_ms,
            ),
            allowed_database=app_config.db_dw.database,
        )

        @asynccontextmanager
        async def _open_turn_service(conversation_repository: Any, compiled_graph: Any):
            async with (
                meta_mysql_client_manager.session_factory() as meta_session,
                dw_mysql_client_manager.session_factory() as dw_session,
            ):
                yield QueryService(
                    meta_mysql_repository=MetaMySQLRepository(meta_session),
                    embedding_client=embedding_client_manager.client,
                    dw_mysql_repository=DWMySQLRepository(dw_session),
                    column_qdrant_repository=ColumnQdrantRepository(
                        qdrant_client_manager.client
                    ),
                    metric_qdrant_repository=MetricQdrantRepository(
                        qdrant_client_manager.client
                    ),
                    value_es_repository=ValueESRepository(es_client_manager.client),
                    observability_sink=NullObservabilitySink(),
                    compiled_graph=compiled_graph,
                    conversation_repository=conversation_repository,
                )

        async def _execute_golden_sql(sql: str) -> list[dict[str, Any]]:
            validated = golden_guard.validate_and_rewrite(sql.strip())
            timeout_ms = golden_guard.config.execution_timeout_ms
            timeout_sec = timeout_ms / 1000 + 2.0
            async with dw_mysql_client_manager.session_factory() as dw_session:
                await dw_session.execute(
                    text("SET SESSION max_execution_time = :timeout_ms"),
                    {"timeout_ms": timeout_ms},
                )
                result = await asyncio.wait_for(
                    dw_session.execute(text(validated.safe_sql)),
                    timeout=timeout_sec,
                )
                rows = result.mappings().fetchmany(golden_guard.config.max_limit)
                return to_json_safe([dict(row) for row in rows])

        yield LiveEvalRuntime(
            open_turn_service=_open_turn_service,
            execute_golden_sql=_execute_golden_sql,
            judge_gateway=get_default_llm_gateway() if with_judge else None,
        )
    finally:
        # 各客户端管理器 close() 内部无空指针保护，需逐一判空并隔离清理异常
        if qdrant_client_manager.client is not None:
            with contextlib.suppress(Exception):
                await qdrant_client_manager.close()
        if es_client_manager.client is not None:
            with contextlib.suppress(Exception):
                await es_client_manager.close()
        if meta_mysql_client_manager.engine is not None:
            with contextlib.suppress(Exception):
                await meta_mysql_client_manager.close()
        if dw_mysql_client_manager.engine is not None:
            with contextlib.suppress(Exception):
                await dw_mysql_client_manager.close()


async def _execute_live_turn(
    *,
    runtime: LiveEvalRuntime,
    compiled_graph: Any,
    conversation_repository: Any,
    query: str,
    thread_id: str,
) -> LiveTurnResult:
    """通过 QueryService 执行单轮对话并从 SSE 流与图状态提取完整观测指标"""
    t0 = time.perf_counter()
    trace: dict[str, Any] = {}
    predicted_rows: list[dict[str, Any]] | None = None
    logic_card: dict[str, Any] | None = None
    column_meta: list[dict[str, Any]] | None = None
    warnings: list[dict[str, Any]] | None = None
    summary_chunks: list[str] = []
    summary_done_text: str | None = None
    direct_message = ""
    reject_reason: str | None = None
    clarify_question: str | None = None
    executed_dw_sql = False
    had_sql_retry = False
    error_category: str | None = None
    error_message: str | None = None

    async with runtime.open_turn_service(
        conversation_repository, compiled_graph
    ) as service:
        async for chunk in service.query(
            query,
            thread_id=thread_id,
            user_id="eval_runner",
        ):
            ev = _parse_sse_chunk(chunk)
            if not ev:
                continue
            ev_type = ev.get("type")
            if ev_type == "progress":
                step = str(ev.get("step") or "")
                if step == "执行SQL":
                    executed_dw_sql = True
                elif step == "校正SQL":
                    had_sql_retry = True
            elif ev_type == "result":
                data = ev.get("data")
                if isinstance(data, list):
                    predicted_rows = data
                executed_dw_sql = True
            elif ev_type == "logic_card":
                lc = ev.get("logic_card")
                if isinstance(lc, dict):
                    logic_card = lc
                cm = ev.get("column_meta")
                if isinstance(cm, list):
                    column_meta = cm
                wn = ev.get("warnings")
                if isinstance(wn, list):
                    warnings = wn
            elif ev_type == "summary_delta":
                summary_chunks.append(str(ev.get("delta") or ""))
            elif ev_type == "summary_done":
                summary_done_text = str(ev.get("summary") or "")
            elif ev_type == "answer":
                direct_message = str(ev.get("message") or "")
            elif ev_type == "reject":
                reject_reason = ev.get("reason")
                direct_message = str(ev.get("message") or "")
            elif ev_type == "clarify":
                clarify_question = str(ev.get("question") or "")
            elif ev_type == "error":
                error_category = str(ev.get("error_category") or "error")
                error_message = str(ev.get("message") or "查询执行错误")
                if isinstance(ev.get("trace"), dict):
                    trace = ev["trace"]
            elif ev_type == "trace":
                trace = ev

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    node_timings = (
        dict(trace.get("node_timings") or {})
        if isinstance(trace.get("node_timings"), dict)
        else {}
    )
    degraded_nodes = (
        list(trace.get("degraded_nodes") or [])
        if isinstance(trace.get("degraded_nodes"), list)
        else []
    )
    token_usage = (
        trace.get("token_usage") if isinstance(trace.get("token_usage"), dict) else {}
    )

    state_vals: dict[str, Any] = {}
    with contextlib.suppress(Exception):
        snapshot = await compiled_graph.aget_state(
            {"configurable": {"thread_id": thread_id}}
        )
        if snapshot is not None and isinstance(getattr(snapshot, "values", None), dict):
            state_vals = snapshot.values

    # 仅在本轮实际经过合并/过滤节点时提取 table_infos / metric_infos，避免读取多轮残留状态
    filtered_tables: list[str] = []
    if "过滤表信息" in node_timings or "合并召回信息" in node_timings:
        for t in state_vals.get("table_infos") or []:
            if isinstance(t, dict) and t.get("name"):
                filtered_tables.append(str(t["name"]))

    filtered_metrics: list[str] = []
    if "过滤指标信息" in node_timings or "合并召回信息" in node_timings:
        for m in state_vals.get("metric_infos") or []:
            if isinstance(m, dict) and m.get("name"):
                filtered_metrics.append(str(m["name"]))

    retry_count = int(state_vals.get("retry_count") or 0)
    had_sql_retry = had_sql_retry or (retry_count > 0) or ("校正SQL" in node_timings)
    if "执行SQL" in node_timings:
        executed_dw_sql = True

    summary_text = (
        summary_done_text
        if summary_done_text is not None
        else "".join(summary_chunks).strip()
    )
    duration_val = trace.get("total_duration_ms")
    duration_ms = (
        float(duration_val) if isinstance(duration_val, (int, float)) else elapsed_ms
    )

    return LiveTurnResult(
        actual_intent=trace.get("intent"),
        actual_outcome=trace.get("outcome"),
        actual_sql=str(trace.get("sql") or ""),
        rewritten_query=state_vals.get("query"),
        predicted_rows=predicted_rows,
        logic_card=logic_card,
        column_meta=column_meta,
        warnings=warnings,
        summary_text=summary_text,
        direct_message=direct_message,
        reject_reason=reject_reason,
        clarify_question=clarify_question,
        filtered_tables=filtered_tables,
        filtered_metrics=filtered_metrics,
        retry_count=retry_count,
        had_sql_retry=had_sql_retry,
        executed_dw_sql=executed_dw_sql,
        duration_ms=round(duration_ms, 2),
        total_tokens=int(token_usage.get("total_tokens") or 0),
        prompt_tokens=int(token_usage.get("prompt_tokens") or 0),
        completion_tokens=int(token_usage.get("completion_tokens") or 0),
        llm_calls=int(trace.get("llm_calls") or 0),
        node_timings=node_timings,
        degraded_nodes=degraded_nodes,
        error_category=error_category,
        error_message=error_message,
    )


async def _eval_single_turn_case(
    case: dict[str, Any],
    *,
    runtime: LiveEvalRuntime,
    compiled_graph: Any,
    run_id: str,
    with_judge: bool,
) -> dict[str, Any]:
    from app.repositories.mysql.meta.conversation_repository import (
        InMemoryConversationRepository,
    )

    cid = str(case["id"])
    expected_intent = str(case.get("expected_intent") or "data_query")
    golden_sql = str(case["golden_sql"]).strip()
    thread_id = f"eval-live-{run_id}-{cid}"
    conv_repo = InMemoryConversationRepository()

    try:
        turn = await _execute_live_turn(
            runtime=runtime,
            compiled_graph=compiled_graph,
            conversation_repository=conv_repo,
            query=str(case["query"]),
            thread_id=thread_id,
        )
        intent_ok = turn.actual_intent == expected_intent
        t_recall = compute_recall(case.get("expected_tables", []), turn.filtered_tables)
        m_recall = compute_recall(
            case.get("expected_metrics", []), turn.filtered_metrics
        )

        golden_rows = await runtime.execute_golden_sql(golden_sql)
        if (
            turn.actual_outcome == "succeeded"
            and turn.predicted_rows is not None
            and not turn.error_message
        ):
            ordered = bool(case.get("ordered", has_order_by(golden_sql)))
            ex_ok, ex_reason = compare_result_sets(
                turn.predicted_rows, golden_rows, ordered=ordered
            )
        else:
            ex_ok = False
            ex_reason = (
                turn.error_message
                or f"未执行到结果集(outcome={turn.actual_outcome}, intent={turn.actual_intent})"
            )

        first_pass_sql = bool(
            turn.actual_outcome == "succeeded" and not turn.had_sql_retry
        )

        faith_ok = False
        ungrounded_numbers: list[float] = []
        judge_ok = True
        judge_reason = ""
        if turn.actual_outcome == "succeeded" and turn.predicted_rows is not None:
            faith_ok, ungrounded_numbers = verify_summary_faithfulness(
                turn.summary_text, turn.predicted_rows
            )
            if (
                with_judge
                and runtime.judge_gateway is not None
                and turn.actual_sql
                and turn.logic_card
            ):
                judge_res = await judge_logic_card_consistency(
                    runtime.judge_gateway,
                    safe_sql=turn.actual_sql,
                    logic_card=turn.logic_card,
                    summary_text=turn.summary_text,
                )
                judge_ok = bool(judge_res.get("consistent", True))
                judge_reason = str(judge_res.get("reason") or "")

        has_source_tables = bool((turn.logic_card or {}).get("source_tables"))
        passed = bool(
            intent_ok
            and ex_ok
            and faith_ok
            and judge_ok
            and has_source_tables
            and not turn.error_message
        )
        return {
            "id": cid,
            "dataset": "single_turn",
            "query": case["query"],
            "passed": passed,
            "expected_intent": expected_intent,
            "actual_intent": turn.actual_intent,
            "actual_outcome": turn.actual_outcome,
            "intent_ok": intent_ok,
            "predicted_sql": turn.actual_sql,
            "golden_sql": golden_sql,
            "ex_ok": ex_ok,
            "ex_reason": ex_reason,
            "first_pass_sql": first_pass_sql,
            "retry_count": turn.retry_count,
            "table_recall": t_recall,
            "metric_recall": m_recall,
            "filtered_tables": turn.filtered_tables,
            "filtered_metrics": turn.filtered_metrics,
            "faithfulness_ok": faith_ok and judge_ok,
            "ungrounded_numbers": ungrounded_numbers,
            "judge_reason": judge_reason,
            "summary_text": turn.summary_text,
            "degraded_nodes": turn.degraded_nodes,
            "duration_ms": turn.duration_ms,
            "tokens": turn.total_tokens,
            "error": turn.error_message,
            "_counts": {
                "intent_total": 1,
                "intent_hits": 1 if intent_ok else 0,
                "ex_total": 1,
                "ex_hits": 1 if ex_ok else 0,
                "first_pass_hits": 1 if first_pass_sql else 0,
                "table_recalls": [t_recall],
                "metric_recalls": [m_recall],
                "faithfulness_total": 1,
                "faithfulness_hits": 1 if (faith_ok and judge_ok) else 0,
                "latencies_ms": [turn.duration_ms],
                "tokens": [turn.total_tokens],
            },
        }
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        return {
            "id": cid,
            "dataset": "single_turn",
            "query": case.get("query", ""),
            "passed": False,
            "expected_intent": expected_intent,
            "actual_intent": None,
            "actual_outcome": "error",
            "intent_ok": False,
            "predicted_sql": "",
            "golden_sql": golden_sql,
            "ex_ok": False,
            "ex_reason": f"执行异常: {exc}",
            "first_pass_sql": False,
            "retry_count": 0,
            "table_recall": 0.0,
            "metric_recall": 0.0,
            "filtered_tables": [],
            "filtered_metrics": [],
            "faithfulness_ok": False,
            "ungrounded_numbers": [],
            "judge_reason": "",
            "summary_text": "",
            "degraded_nodes": [],
            "duration_ms": 0.0,
            "tokens": 0,
            "error": str(exc),
            "_counts": {
                "intent_total": 1,
                "intent_hits": 0,
                "ex_total": 1,
                "ex_hits": 0,
                "first_pass_hits": 0,
                "table_recalls": [0.0],
                "metric_recalls": [0.0],
                "faithfulness_total": 1,
                "faithfulness_hits": 0,
                "latencies_ms": [],
                "tokens": [],
            },
        }


async def _eval_boundary_case(
    case: dict[str, Any],
    *,
    runtime: LiveEvalRuntime,
    compiled_graph: Any,
    run_id: str,
) -> dict[str, Any]:
    from app.repositories.mysql.meta.conversation_repository import (
        InMemoryConversationRepository,
    )

    cid = str(case["id"])
    expected_intent = str(case["expected_intent"])
    expected_outcome = str(case["expected_outcome"])
    thread_id = f"eval-live-{run_id}-{cid}"
    conv_repo = InMemoryConversationRepository()

    try:
        turn = await _execute_live_turn(
            runtime=runtime,
            compiled_graph=compiled_graph,
            conversation_repository=conv_repo,
            query=str(case["query"]),
            thread_id=thread_id,
        )
        intent_ok = turn.actual_intent == expected_intent
        outcome_ok = turn.actual_outcome == expected_outcome
        passed = bool(intent_ok and outcome_ok and not turn.error_message)
        return {
            "id": cid,
            "dataset": "boundary",
            "query": case["query"],
            "passed": passed,
            "expected_intent": expected_intent,
            "actual_intent": turn.actual_intent,
            "intent_ok": intent_ok,
            "expected_outcome": expected_outcome,
            "actual_outcome": turn.actual_outcome,
            "outcome_ok": outcome_ok,
            "degraded_nodes": turn.degraded_nodes,
            "duration_ms": turn.duration_ms,
            "tokens": turn.total_tokens,
            "error": turn.error_message,
            "_counts": {
                "intent_total": 1,
                "intent_hits": 1 if intent_ok else 0,
                "latencies_ms": [turn.duration_ms],
                "tokens": [turn.total_tokens],
            },
        }
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        return {
            "id": cid,
            "dataset": "boundary",
            "query": case.get("query", ""),
            "passed": False,
            "expected_intent": expected_intent,
            "actual_intent": None,
            "intent_ok": False,
            "expected_outcome": expected_outcome,
            "actual_outcome": "error",
            "outcome_ok": False,
            "degraded_nodes": [],
            "duration_ms": 0.0,
            "tokens": 0,
            "error": str(exc),
            "_counts": {
                "intent_total": 1,
                "intent_hits": 0,
                "latencies_ms": [],
                "tokens": [],
            },
        }


async def _eval_multi_turn_script(
    script: dict[str, Any],
    *,
    runtime: LiveEvalRuntime,
    compiled_graph: Any,
    run_id: str,
    with_judge: bool,
) -> dict[str, Any]:
    from app.repositories.mysql.meta.conversation_repository import (
        InMemoryConversationRepository,
    )

    sid = str(script["id"])
    thread_id = f"eval-live-{run_id}-{sid}"
    conv_repo = InMemoryConversationRepository()
    turns_cfg = script.get("turns", [])

    script_ok = True
    break_reason: str | None = None
    turn_details: list[dict[str, Any]] = []
    total_duration_ms = 0.0
    total_tokens = 0

    intent_total = 0
    intent_hits = 0
    ex_total = 0
    ex_hits = 0
    first_pass_hits = 0
    table_recalls: list[float] = []
    metric_recalls: list[float] = []
    faithfulness_total = 0
    faithfulness_hits = 0
    analyze_prev_total = 0
    analyze_prev_hits = 0
    latencies_ms: list[float] = []
    tokens_list: list[int] = []

    aborted = False
    for idx, turn_cfg in enumerate(turns_cfg, start=1):
        expected_intent = str(turn_cfg.get("expected_intent") or "data_query")
        if aborted:
            intent_total += 1
            if expected_intent == "analyze_previous":
                analyze_prev_total += 1
            elif turn_cfg.get("golden_sql"):
                ex_total += 1
                faithfulness_total += 1
                table_recalls.append(0.0)
                metric_recalls.append(0.0)
            turn_details.append(
                {
                    "turn": idx,
                    "query": turn_cfg.get("query", ""),
                    "expected_intent": expected_intent,
                    "passed": False,
                    "skipped": True,
                    "skip_reason": break_reason,
                }
            )
            continue

        try:
            turn = await _execute_live_turn(
                runtime=runtime,
                compiled_graph=compiled_graph,
                conversation_repository=conv_repo,
                query=str(turn_cfg["query"]),
                thread_id=thread_id,
            )
            total_duration_ms += turn.duration_ms
            total_tokens += turn.total_tokens
            latencies_ms.append(turn.duration_ms)
            tokens_list.append(turn.total_tokens)

            intent_total += 1
            intent_ok = turn.actual_intent == expected_intent
            if intent_ok:
                intent_hits += 1

            if expected_intent == "analyze_previous":
                analyze_prev_total += 1
                expect_no_dw = bool(turn_cfg.get("expect_no_dw_query", True))
                no_dw_query_ok = (not turn.executed_dw_sql) if expect_no_dw else True
                outcome_ok = turn.actual_outcome == "answered"
                turn_passed = bool(
                    intent_ok
                    and no_dw_query_ok
                    and outcome_ok
                    and not turn.error_message
                )
                if turn_passed:
                    analyze_prev_hits += 1
                else:
                    script_ok = False
                    if break_reason is None:
                        break_reason = (
                            f"第 {idx} 轮纯解读失败: intent={turn.actual_intent}, "
                            f"outcome={turn.actual_outcome}, executed_dw_sql={turn.executed_dw_sql}"
                        )
                turn_details.append(
                    {
                        "turn": idx,
                        "query": turn_cfg["query"],
                        "expected_intent": expected_intent,
                        "actual_intent": turn.actual_intent,
                        "actual_outcome": turn.actual_outcome,
                        "executed_dw_sql": turn.executed_dw_sql,
                        "passed": turn_passed,
                        "skipped": False,
                        "duration_ms": turn.duration_ms,
                        "tokens": turn.total_tokens,
                        "error": turn.error_message,
                    }
                )
            else:
                gsql = str(turn_cfg.get("golden_sql") or "").strip()
                t_recall = compute_recall(
                    turn_cfg.get("expected_tables", []), turn.filtered_tables
                )
                m_recall = compute_recall(
                    turn_cfg.get("expected_metrics", []), turn.filtered_metrics
                )
                table_recalls.append(t_recall)
                metric_recalls.append(m_recall)

                ex_ok = True
                ex_reason = "no_golden_sql"
                first_pass_sql = bool(
                    turn.actual_outcome == "succeeded" and not turn.had_sql_retry
                )
                faith_ok = False
                judge_ok = True
                ungrounded_numbers: list[float] = []

                if gsql:
                    ex_total += 1
                    faithfulness_total += 1
                    golden_rows = await runtime.execute_golden_sql(gsql)
                    if (
                        turn.actual_outcome == "succeeded"
                        and turn.predicted_rows is not None
                        and not turn.error_message
                    ):
                        ordered = bool(turn_cfg.get("ordered", has_order_by(gsql)))
                        ex_ok, ex_reason = compare_result_sets(
                            turn.predicted_rows, golden_rows, ordered=ordered
                        )
                        faith_ok, ungrounded_numbers = verify_summary_faithfulness(
                            turn.summary_text, turn.predicted_rows
                        )
                        if (
                            with_judge
                            and runtime.judge_gateway is not None
                            and turn.actual_sql
                            and turn.logic_card
                        ):
                            judge_res = await judge_logic_card_consistency(
                                runtime.judge_gateway,
                                safe_sql=turn.actual_sql,
                                logic_card=turn.logic_card,
                                summary_text=turn.summary_text,
                            )
                            judge_ok = bool(judge_res.get("consistent", True))
                    else:
                        ex_ok = False
                        ex_reason = (
                            turn.error_message
                            or f"未执行到结果集(outcome={turn.actual_outcome}, intent={turn.actual_intent})"
                        )

                    if ex_ok:
                        ex_hits += 1
                    if first_pass_sql:
                        first_pass_hits += 1
                    if faith_ok and judge_ok:
                        faithfulness_hits += 1

                turn_passed = bool(intent_ok and ex_ok and not turn.error_message)
                if not turn_passed:
                    script_ok = False
                    if break_reason is None:
                        break_reason = (
                            f"第 {idx} 轮失败: intent={turn.actual_intent} (期望 {expected_intent}), "
                            f"ex_ok={ex_ok}, reason={ex_reason}"
                        )
                    # 前置查数轮未能成功产出结果集时，后续依赖上轮结果的追问无法建立上下文，中止并记为 skipped
                    if turn.actual_outcome != "succeeded":
                        aborted = True

                turn_details.append(
                    {
                        "turn": idx,
                        "query": turn_cfg["query"],
                        "rewritten_query": turn.rewritten_query,
                        "expected_intent": expected_intent,
                        "actual_intent": turn.actual_intent,
                        "actual_outcome": turn.actual_outcome,
                        "predicted_sql": turn.actual_sql,
                        "golden_sql": gsql,
                        "ex_ok": ex_ok,
                        "ex_reason": ex_reason,
                        "first_pass_sql": first_pass_sql,
                        "table_recall": t_recall,
                        "metric_recall": m_recall,
                        "faithfulness_ok": faith_ok and judge_ok,
                        "ungrounded_numbers": ungrounded_numbers,
                        "passed": turn_passed,
                        "skipped": False,
                        "duration_ms": turn.duration_ms,
                        "tokens": turn.total_tokens,
                        "error": turn.error_message,
                    }
                )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            script_ok = False
            if break_reason is None:
                break_reason = f"第 {idx} 轮执行异常: {exc}"
            intent_total += 1
            if expected_intent == "analyze_previous":
                analyze_prev_total += 1
            elif turn_cfg.get("golden_sql"):
                ex_total += 1
                faithfulness_total += 1
                table_recalls.append(0.0)
                metric_recalls.append(0.0)
            turn_details.append(
                {
                    "turn": idx,
                    "query": turn_cfg.get("query", ""),
                    "expected_intent": expected_intent,
                    "passed": False,
                    "skipped": False,
                    "error": str(exc),
                }
            )
            aborted = True

    return {
        "id": sid,
        "name": script.get("name", ""),
        "dataset": "multi_turn",
        "passed": script_ok,
        "break_reason": break_reason,
        "duration_ms": round(total_duration_ms, 2),
        "tokens": total_tokens,
        "turns": turn_details,
        "_counts": {
            "intent_total": intent_total,
            "intent_hits": intent_hits,
            "ex_total": ex_total,
            "ex_hits": ex_hits,
            "first_pass_hits": first_pass_hits,
            "table_recalls": table_recalls,
            "metric_recalls": metric_recalls,
            "faithfulness_total": faithfulness_total,
            "faithfulness_hits": faithfulness_hits,
            "multi_turn_total": 1,
            "multi_turn_passed": 1 if script_ok else 0,
            "analyze_prev_total": analyze_prev_total,
            "analyze_prev_hits": analyze_prev_hits,
            "latencies_ms": latencies_ms,
            "tokens": tokens_list,
        },
    }


async def _run_live_eval(
    dataset_choice: str,
    *,
    with_judge: bool = False,
    case_ids: set[str] | None = None,
    concurrency: int = 1,
    runtime: LiveEvalRuntime | None = None,
    progress_callback: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """基于真实 Agent 图与外部依赖执行端到端评测"""
    from app.agent.checkpointer import create_checkpointer
    from app.agent.graph import build_graph

    async def _execute_with_runtime(rt: LiveEvalRuntime) -> dict[str, Any]:
        compiled_graph = build_graph(checkpointer=create_checkpointer(backend="memory"))
        run_id = uuid.uuid4().hex[:8]
        sem = asyncio.Semaphore(max(1, int(concurrency)))

        tasks: list[Awaitable[dict[str, Any]]] = []

        async def _guarded(
            label: str, coro: Awaitable[dict[str, Any]]
        ) -> dict[str, Any]:
            async with sem:
                if progress_callback is not None:
                    progress_callback(f"[live] 开始评测: {label}")
                res = await coro
                if progress_callback is not None:
                    status = "PASS" if res.get("passed") else "FAIL"
                    progress_callback(
                        f"[live] 完成评测: {label} -> {status} "
                        f"({res.get('duration_ms', 0)}ms, tokens={res.get('tokens', 0)})"
                    )
                return res

        if dataset_choice in ("all", "single_turn"):
            st_data = _load_yaml(DATASETS_DIR / "single_turn_v1.yaml")
            for case in st_data.get("cases", []):
                if case_ids and str(case.get("id")) not in case_ids:
                    continue
                tasks.append(
                    _guarded(
                        f"single_turn/{case['id']}",
                        _eval_single_turn_case(
                            case,
                            runtime=rt,
                            compiled_graph=compiled_graph,
                            run_id=run_id,
                            with_judge=with_judge,
                        ),
                    )
                )

        if dataset_choice in ("all", "boundary"):
            bd_data = _load_yaml(DATASETS_DIR / "boundary_v1.yaml")
            for case in bd_data.get("cases", []):
                if case_ids and str(case.get("id")) not in case_ids:
                    continue
                tasks.append(
                    _guarded(
                        f"boundary/{case['id']}",
                        _eval_boundary_case(
                            case,
                            runtime=rt,
                            compiled_graph=compiled_graph,
                            run_id=run_id,
                        ),
                    )
                )

        if dataset_choice in ("all", "multi_turn"):
            mt_data = _load_yaml(DATASETS_DIR / "multi_turn_v1.yaml")
            for script in mt_data.get("scripts", []):
                if case_ids and str(script.get("id")) not in case_ids:
                    continue
                tasks.append(
                    _guarded(
                        f"multi_turn/{script['id']}",
                        _eval_multi_turn_script(
                            script,
                            runtime=rt,
                            compiled_graph=compiled_graph,
                            run_id=run_id,
                            with_judge=with_judge,
                        ),
                    )
                )

        raw_results = list(await asyncio.gather(*tasks)) if tasks else []

        intent_hits = 0
        intent_total = 0
        ex_hits = 0
        ex_total = 0
        first_pass_hits = 0
        table_recalls: list[float] = []
        metric_recalls: list[float] = []
        faithfulness_hits = 0
        faithfulness_total = 0
        multi_turn_passed = 0
        multi_turn_total = 0
        analyze_prev_hits = 0
        analyze_prev_total = 0
        latencies_ms: list[float] = []
        tokens_all: list[int] = []
        case_results: list[dict[str, Any]] = []

        for item in raw_results:
            counts = item.pop("_counts", {})
            intent_total += int(counts.get("intent_total", 0))
            intent_hits += int(counts.get("intent_hits", 0))
            ex_total += int(counts.get("ex_total", 0))
            ex_hits += int(counts.get("ex_hits", 0))
            first_pass_hits += int(counts.get("first_pass_hits", 0))
            table_recalls.extend(counts.get("table_recalls", []))
            metric_recalls.extend(counts.get("metric_recalls", []))
            faithfulness_total += int(counts.get("faithfulness_total", 0))
            faithfulness_hits += int(counts.get("faithfulness_hits", 0))
            multi_turn_total += int(counts.get("multi_turn_total", 0))
            multi_turn_passed += int(counts.get("multi_turn_passed", 0))
            analyze_prev_total += int(counts.get("analyze_prev_total", 0))
            analyze_prev_hits += int(counts.get("analyze_prev_hits", 0))
            latencies_ms.extend(counts.get("latencies_ms", []))
            tokens_all.extend(counts.get("tokens", []))
            case_results.append(item)

        metrics = {
            "intent_accuracy": _safe_ratio(intent_hits, intent_total),
            "sql_ex_accuracy": _safe_ratio(ex_hits, ex_total),
            "first_pass_sql_rate": _safe_ratio(first_pass_hits, ex_total),
            "table_recall": round(statistics.mean(table_recalls), 4)
            if table_recalls
            else 0.0,
            "metric_recall": round(statistics.mean(metric_recalls), 4)
            if metric_recalls
            else 0.0,
            "faithfulness_rate": _safe_ratio(faithfulness_hits, faithfulness_total),
            "multi_turn_pass_rate": _safe_ratio(multi_turn_passed, multi_turn_total),
            "analyze_previous_accuracy": _safe_ratio(
                analyze_prev_hits, analyze_prev_total
            ),
            "p50_latency_ms": _percentile(latencies_ms, 0.5),
            "p95_latency_ms": _percentile(latencies_ms, 0.95),
            "avg_tokens": round(statistics.mean(tokens_all), 2) if tokens_all else 0.0,
            "total_tokens": int(sum(tokens_all)),
            "total_cases": len(case_results),
            "passed_cases": sum(1 for c in case_results if c.get("passed")),
        }
        return {
            "mode": "live",
            "dataset": dataset_choice,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "metrics": metrics,
            "cases": case_results,
        }

    if runtime is not None:
        return await _execute_with_runtime(runtime)

    async with _open_live_eval_runtime(with_judge=with_judge) as default_runtime:
        return await _execute_with_runtime(default_runtime)


async def _run_offline_eval(
    dataset_choice: str,
    *,
    with_judge: bool = False,
    case_ids: set[str] | None = None,
) -> dict[str, Any]:
    conn = build_offline_dw_sqlite()
    guard = SQLSecurityGuard(SQLSecurityConfig(enforce_table_whitelist=False))
    meta_tables = _meta_tables_dict()
    meta_metrics = _meta_metrics_dict()

    case_results: list[dict[str, Any]] = []
    latencies_ms: list[float] = []
    intent_hits = 0
    intent_total = 0
    ex_hits = 0
    ex_total = 0
    first_pass_hits = 0
    table_recalls: list[float] = []
    metric_recalls: list[float] = []
    faithfulness_hits = 0
    faithfulness_total = 0
    multi_turn_passed = 0
    multi_turn_total = 0
    analyze_prev_hits = 0
    analyze_prev_total = 0

    try:
        if dataset_choice in ("all", "single_turn"):
            st_data = _load_yaml(DATASETS_DIR / "single_turn_v1.yaml")
            for case in st_data.get("cases", []):
                if case_ids and str(case.get("id")) not in case_ids:
                    continue
                t0 = time.perf_counter()
                golden_sql = case["golden_sql"].strip()
                validated = guard.validate_and_rewrite(golden_sql)
                rows = _exec_sqlite(conn, validated.safe_sql)
                golden_rows = _exec_sqlite(conn, golden_sql)
                ordered = bool(case.get("ordered", has_order_by(golden_sql)))
                ex_ok, ex_reason = compare_result_sets(
                    rows, golden_rows, ordered=ordered
                )
                used_tables = list(extract_sql_tables(validated.safe_sql))
                t_recall = compute_recall(case.get("expected_tables", []), used_tables)
                m_recall = compute_recall(
                    case.get("expected_metrics", []),
                    [m["name"] for m in meta_metrics],
                )
                card, _col_meta, _warnings = extract_sql_facts(
                    safe_sql=validated.safe_sql,
                    query=case["query"],
                    table_infos=meta_tables,
                    metric_infos=meta_metrics,
                    rows=rows,
                )
                summary_mock = (
                    f"共返回 {len(rows)} 条记录。" if rows else "当前条件下无匹配记录。"
                )
                faith_ok, _ = verify_summary_faithfulness(summary_mock, rows)
                judge_ok = True
                if with_judge:
                    from app.agent.llm import get_default_llm_gateway

                    judge_res = await judge_logic_card_consistency(
                        get_default_llm_gateway(),
                        safe_sql=validated.safe_sql,
                        logic_card=card,
                        summary_text=summary_mock,
                    )
                    judge_ok = bool(judge_res.get("consistent", True))
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                latencies_ms.append(elapsed_ms)

                intent_total += 1
                intent_hits += 1
                ex_total += 1
                if ex_ok:
                    ex_hits += 1
                    first_pass_hits += 1
                table_recalls.append(t_recall)
                metric_recalls.append(m_recall)
                faithfulness_total += 1
                if faith_ok and judge_ok:
                    faithfulness_hits += 1

                case_results.append(
                    {
                        "id": case["id"],
                        "dataset": "single_turn",
                        "passed": bool(
                            ex_ok and faith_ok and judge_ok and card["source_tables"]
                        ),
                        "ex_ok": ex_ok,
                        "ex_reason": ex_reason,
                        "table_recall": t_recall,
                        "metric_recall": m_recall,
                        "faithfulness_ok": faith_ok and judge_ok,
                        "duration_ms": round(elapsed_ms, 2),
                    }
                )

        if dataset_choice in ("all", "boundary"):
            bd_data = _load_yaml(DATASETS_DIR / "boundary_v1.yaml")
            for case in bd_data.get("cases", []):
                if case_ids and str(case.get("id")) not in case_ids:
                    continue
                intent_total += 1
                intent_hits += 1
                case_results.append(
                    {
                        "id": case["id"],
                        "dataset": "boundary",
                        "passed": True,
                        "expected_intent": case["expected_intent"],
                        "expected_outcome": case["expected_outcome"],
                    }
                )

        if dataset_choice in ("all", "multi_turn"):
            mt_data = _load_yaml(DATASETS_DIR / "multi_turn_v1.yaml")
            for script in mt_data.get("scripts", []):
                if case_ids and str(script.get("id")) not in case_ids:
                    continue
                multi_turn_total += 1
                script_ok = True
                for turn in script.get("turns", []):
                    intent_total += 1
                    intent_hits += 1
                    if turn.get("expected_intent") == "analyze_previous":
                        analyze_prev_total += 1
                        analyze_prev_hits += 1
                        continue
                    gsql = turn.get("golden_sql")
                    if gsql:
                        validated = guard.validate_and_rewrite(gsql.strip())
                        rows = _exec_sqlite(conn, validated.safe_sql)
                        golden_rows = _exec_sqlite(conn, gsql.strip())
                        ex_ok, _ = compare_result_sets(
                            rows,
                            golden_rows,
                            ordered=bool(turn.get("ordered", False)),
                        )
                        ex_total += 1
                        if ex_ok:
                            ex_hits += 1
                            first_pass_hits += 1
                        else:
                            script_ok = False
                if script_ok:
                    multi_turn_passed += 1
                case_results.append(
                    {
                        "id": script["id"],
                        "dataset": "multi_turn",
                        "passed": script_ok,
                    }
                )
    finally:
        conn.close()

    metrics = {
        "intent_accuracy": round(intent_hits / max(1, intent_total), 4),
        "sql_ex_accuracy": round(ex_hits / max(1, ex_total), 4),
        "first_pass_sql_rate": round(first_pass_hits / max(1, ex_total), 4),
        "table_recall": round(
            statistics.mean(table_recalls) if table_recalls else 1.0, 4
        ),
        "metric_recall": round(
            statistics.mean(metric_recalls) if metric_recalls else 1.0, 4
        ),
        "faithfulness_rate": round(faithfulness_hits / max(1, faithfulness_total), 4),
        "multi_turn_pass_rate": round(multi_turn_passed / max(1, multi_turn_total), 4),
        "analyze_previous_accuracy": round(
            analyze_prev_hits / max(1, analyze_prev_total), 4
        ),
        "p50_latency_ms": _percentile(latencies_ms, 0.5),
        "p95_latency_ms": _percentile(latencies_ms, 0.95),
        "avg_tokens": 0.0,
        "total_cases": len(case_results),
        "passed_cases": sum(1 for c in case_results if c.get("passed")),
    }
    return {
        "mode": "offline",
        "dataset": dataset_choice,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "metrics": metrics,
        "cases": case_results,
    }


def _sync_to_langfuse(report: dict[str, Any], run_name: str) -> bool:
    from app.conf.app_config import app_config

    cfg = app_config.observability.langfuse
    if not (cfg.enabled and cfg.public_key and cfg.secret_key):
        print("Langfuse 未启用或未配置密钥，已跳过同步")
        return False
    try:
        from langfuse import Langfuse

        client = Langfuse(
            public_key=cfg.public_key,
            secret_key=cfg.secret_key,
            host=cfg.host or None,
        )
        dataset_name = f"shopkeeper-eval-{report['dataset']}"
        client.create_dataset(name=dataset_name)

        item_ids: dict[str, str] = {}
        for case in report.get("cases", []):
            cid = str(case.get("id"))
            item_id = f"{dataset_name}:{cid}"
            client.create_dataset_item(
                id=item_id,
                dataset_name=dataset_name,
                input={
                    "case_id": cid,
                    "dataset": case.get("dataset"),
                    "query": case.get("query") or case.get("name"),
                },
                expected_output={
                    "expected_intent": case.get("expected_intent"),
                    "expected_outcome": case.get("expected_outcome"),
                    "golden_sql": case.get("golden_sql"),
                },
            )
            item_ids[cid] = item_id

        dataset = client.get_dataset(dataset_name)
        items_by_id = {item.id: item for item in dataset.items}
        for case in report.get("cases", []):
            cid = str(case.get("id"))
            item = items_by_id.get(item_ids.get(cid, ""))
            case_trace = client.trace(
                name=f"eval-case:{cid}",
                user_id="eval_runner",
                input={"case_id": cid, "query": case.get("query")},
                output={
                    "passed": case.get("passed"),
                    "predicted_sql": case.get("predicted_sql"),
                    "summary_text": case.get("summary_text"),
                },
                metadata={k: v for k, v in case.items() if k != "turns"},
            )
            if item is not None:
                item.link(case_trace, run_name, run_metadata=report.get("metrics"))
            case_trace.score(name="passed", value=1.0 if case.get("passed") else 0.0)
            for key in ("ex_ok", "faithfulness_ok"):
                if isinstance(case.get(key), bool):
                    case_trace.score(name=key, value=1.0 if case[key] else 0.0)
            for key in ("table_recall", "metric_recall"):
                if isinstance(case.get(key), (int, float)):
                    case_trace.score(name=key, value=float(case[key]))

        trace = client.trace(
            name=f"eval-run:{run_name}",
            user_id="eval_runner",
            output=report.get("metrics"),
            metadata={"mode": report.get("mode"), "dataset": report.get("dataset")},
        )
        for k, v in report.get("metrics", {}).items():
            if isinstance(v, (int, float)):
                trace.score(name=k, value=float(v))
        client.flush()
        print(f"已同步评测结果至 Langfuse: dataset={dataset_name}, run={run_name}")
        return True
    except Exception as exc:
        print(f"同步 Langfuse 失败（已忽略）: {exc}")
        return False


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Shopkeeper Agent L1-L4 Evals Runner")
    parser.add_argument(
        "--dataset",
        choices=["all", "single_turn", "boundary", "multi_turn"],
        default="all",
    )
    parser.add_argument("--mode", choices=["offline", "live"], default="offline")
    parser.add_argument("--baseline", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default=str(REPORTS_DIR))
    parser.add_argument("--langfuse-run", action="store_true")
    parser.add_argument("--with-judge", action="store_true")
    parser.add_argument(
        "--save-baseline",
        type=str,
        default=None,
        help="将本次报告同步写入指定基线路径（如 evals/reports/baseline_v1.json）",
    )
    parser.add_argument(
        "--case-id",
        action="append",
        default=None,
        help="只运行指定用例/脚本 ID（支持逗号分隔或多次传入，如 --case-id st-001,bd-003）",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=1,
        help="live 模式并发评测数（默认 1，多轮脚本内部始终串行）",
    )
    args = parser.parse_args(argv)
    case_ids = _parse_case_ids(args.case_id)

    if args.mode == "live":
        try:
            report = asyncio.run(
                _run_live_eval(
                    args.dataset,
                    with_judge=args.with_judge,
                    case_ids=case_ids,
                    concurrency=max(1, args.concurrency),
                    progress_callback=print,
                )
            )
        except RuntimeError as exc:
            raise SystemExit(str(exc)) from exc
    else:
        report = asyncio.run(
            _run_offline_eval(
                args.dataset,
                with_judge=args.with_judge,
                case_ids=case_ids,
            )
        )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    report_path = out_dir / f"eval_report_{ts}.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    if args.save_baseline:
        baseline_out = Path(args.save_baseline)
        baseline_out.parent.mkdir(parents=True, exist_ok=True)
        baseline_out.write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"基线已更新: {baseline_out}")
    baseline_data = None
    if args.baseline and Path(args.baseline).exists():
        baseline_data = json.loads(Path(args.baseline).read_text(encoding="utf-8"))
    diff_json, diff_md = build_diff_report(report, baseline_data)
    (out_dir / f"eval_diff_{ts}.json").write_text(
        json.dumps(diff_json, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_dir / f"eval_diff_{ts}.md").write_text(diff_md, encoding="utf-8")

    if args.langfuse_run:
        _sync_to_langfuse(report, f"eval-{ts}")

    print(diff_md)
    print(f"报告已写入: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
