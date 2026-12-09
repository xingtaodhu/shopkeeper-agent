"""
L1~L4 评测体系单元测试与集成测试

覆盖：
- SQL 结果集等价性（忽略列别名/列顺序、浮点容忍、有序 vs 无序多重集）
- 召回 Recall@K
- L3 总结数字溯源忠实度（含 万 / 百分比 / 均值 / 占比派生）
- L4 基线 Diff（Improved / Regressed）与 Bad Case 脱敏导出
- 离线评测集全量通过（docker/mysql/dw.sql 内存 SQLite 复现）
"""

from __future__ import annotations

import json
from decimal import Decimal
from pathlib import Path

import pytest
import yaml

from evals.evaluators.diff_reporter import build_diff_report
from evals.evaluators.faithfulness_eval import verify_summary_faithfulness
from evals.evaluators.recall_eval import compute_recall
from evals.evaluators.sql_equivalence import compare_result_sets
from evals.export_bad_cases import export_from_logs
from evals.runner import _run_offline_eval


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


@pytest.mark.asyncio
async def test_offline_golden_datasets_pass_against_dw_sql():
    report = await _run_offline_eval("all")
    assert report["metrics"]["sql_ex_accuracy"] == 1.0
    assert report["metrics"]["multi_turn_pass_rate"] == 1.0
    assert report["metrics"]["faithfulness_rate"] == 1.0
    assert report["metrics"]["passed_cases"] == report["metrics"]["total_cases"]
