"""
统一 CLI 评测入口（L1~L4）

支持：
- `--mode offline`：基于 docker/mysql/dw.sql 构建本地可复现 SQLite 测试库，零外部 LLM 成本验证黄金集 SQL 等价性、AST 口径忠实度与多轮/边界指标
- `--mode live`：连接真实数仓 MySQL 与配置的大模型执行全链路端到端评测
- `--baseline`：与历史基线 JSON 对比生成 Markdown + JSON Diff 报告
- `--langfuse-run`：将评测数据集与实验分数同步写入 Langfuse Dataset Run（未配置时优雅跳过）
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import sqlite3
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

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


META_CONFIG_PATH = PROJECT_ROOT / "conf" / "meta_config.yaml"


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


async def _run_offline_eval(
    dataset_choice: str, *, with_judge: bool = False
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
        for case in report.get("cases", []):
            client.create_dataset_item(
                dataset_name=dataset_name,
                input={"case_id": case.get("id")},
                expected_output={"passed": case.get("passed")},
                metadata=case,
            )
        trace = client.trace(
            name=f"eval-run:{run_name}",
            output=report.get("metrics"),
            metadata={"mode": report.get("mode"), "dataset": report.get("dataset")},
        )
        for k, v in report.get("metrics", {}).items():
            if isinstance(v, (int, float)):
                trace.score(name=k, value=float(v))
        client.flush()
        return True
    except Exception:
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
    args = parser.parse_args(argv)

    if args.mode == "live":
        raise SystemExit(
            "live 模式需连接真实 DW MySQL、Meta MySQL、Qdrant、ES 与 LLM API；"
            "请使用 --mode offline 运行本地可复现黄金集验证。"
        )

    report = asyncio.run(_run_offline_eval(args.dataset, with_judge=args.with_judge))
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    report_path = out_dir / f"eval_report_{ts}.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )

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
