"""
L4 基线对比与 Markdown / JSON Diff 报告生成器
"""

from __future__ import annotations

from typing import Any


def build_diff_report(
    current: dict[str, Any],
    baseline: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], str]:
    """对比当前评测报告与历史基线，输出结构化 JSON 与人类可读 Markdown Diff"""
    curr_metrics = current.get("metrics", {})
    base_metrics = (baseline or {}).get("metrics", {})

    deltas: dict[str, dict[str, Any]] = {}
    for key, val in curr_metrics.items():
        if isinstance(val, (int, float)):
            base_val = base_metrics.get(key)
            deltas[key] = {
                "current": val,
                "baseline": base_val,
                "delta": round(val - base_val, 4)
                if isinstance(base_val, (int, float))
                else None,
            }

    curr_cases = {c["id"]: c for c in current.get("cases", []) if "id" in c}
    base_cases = {c["id"]: c for c in (baseline or {}).get("cases", []) if "id" in c}

    improved: list[str] = []
    regressed: list[str] = []
    for cid, curr_c in curr_cases.items():
        if cid not in base_cases:
            continue
        prev_ok = bool(base_cases[cid].get("passed"))
        curr_ok = bool(curr_c.get("passed"))
        if not prev_ok and curr_ok:
            improved.append(cid)
        elif prev_ok and not curr_ok:
            regressed.append(cid)

    diff_json = {
        "metrics_diff": deltas,
        "improved_cases": improved,
        "regressed_cases": regressed,
    }

    lines = [
        "# 评测基线对比报告",
        "",
        "| 指标 | 当前值 | 基线值 | 变化 (Delta) |",
        "| :--- | :---: | :---: | :---: |",
    ]
    for key, info in deltas.items():
        b_str = f"{info['baseline']}" if info["baseline"] is not None else "-"
        d_val = info["delta"]
        d_str = (
            f"{d_val:+.4f}"
            if isinstance(d_val, float)
            else (f"{d_val:+d}" if isinstance(d_val, int) else "-")
        )
        lines.append(f"| {key} | {info['current']} | {b_str} | {d_str} |")

    lines.append("")
    lines.append(
        f"- **新增通过 (Improved)**: {', '.join(improved) if improved else '无'}"
    )
    lines.append(
        f"- **退化用例 (Regressed)**: {', '.join(regressed) if regressed else '无'}"
    )
    return diff_json, "\n".join(lines) + "\n"
