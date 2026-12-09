"""
SQL 执行结果等价性（EX）评估器

比对生成 SQL 与黄金 SQL 的真实执行结果集：
1. 忽略列别名与列顺序（对每行的值做规范化排序签名）
2. 数值类型（Decimal / int / float）统一精确转换，浮点容忍 abs(a - b) <= 1e-4
3. 若标准 SQL 无 ORDER BY（或 ordered=False），按多重集（Multiset）无序比对；
   若有 ORDER BY（或 ordered=True），严格按行序比对。
"""

from __future__ import annotations

from decimal import Decimal
from typing import Any

import sqlglot
from sqlglot import exp


def has_order_by(sql: str) -> bool:
    try:
        stmt = sqlglot.parse_one(sql, read="mysql")
        return stmt is not None and stmt.args.get("order") is not None
    except Exception:
        return "order by" in sql.lower()


def _normalize_scalar(value: Any) -> tuple[str, Any]:
    if value is None:
        return ("null", None)
    if isinstance(value, bool):
        return ("bool", value)
    if isinstance(value, (int, float, Decimal)):
        return ("num", float(value))
    try:
        num = float(str(value).strip())
        return ("num", num)
    except (TypeError, ValueError):
        return ("str", str(value).strip())


def _scalars_equal(a: tuple[str, Any], b: tuple[str, Any], tol: float = 1e-4) -> bool:
    if a[0] != b[0]:
        return False
    if a[0] == "num":
        return abs(float(a[1]) - float(b[1])) <= tol
    return a[1] == b[1]


def _canonical_row(row: dict[str, Any]) -> list[tuple[str, Any]]:
    normed = [_normalize_scalar(v) for v in row.values()]
    # 按类型与值排序以忽略列顺序与列别名差异
    normed.sort(key=lambda item: (item[0], "" if item[1] is None else str(item[1])))
    return normed


def _rows_equal(
    r1: list[tuple[str, Any]],
    r2: list[tuple[str, Any]],
    *,
    tol: float = 1e-4,
) -> bool:
    if len(r1) != len(r2):
        return False
    return all(_scalars_equal(a, b, tol=tol) for a, b in zip(r1, r2))


def compare_result_sets(
    predicted_rows: list[dict[str, Any]],
    golden_rows: list[dict[str, Any]],
    *,
    ordered: bool = False,
    tol: float = 1e-4,
) -> tuple[bool, str]:
    """比对两组查询结果是否在数值语义上等价"""
    if len(predicted_rows) != len(golden_rows):
        return (
            False,
            f"行数不一致: predicted={len(predicted_rows)}, golden={len(golden_rows)}",
        )
    if not golden_rows:
        return True, "both_empty"

    pred_norm = [_canonical_row(r) for r in predicted_rows]
    gold_norm = [_canonical_row(r) for r in golden_rows]

    if ordered:
        for idx, (pr, gr) in enumerate(zip(pred_norm, gold_norm)):
            if not _rows_equal(pr, gr, tol=tol):
                return False, f"第 {idx + 1} 行不匹配: predicted={pr}, golden={gr}"
        return True, "ordered_exact_match"

    # 无序多重集贪心匹配（支持浮点容忍）
    used = [False] * len(pred_norm)
    for g_idx, gr in enumerate(gold_norm):
        matched = False
        for p_idx, pr in enumerate(pred_norm):
            if not used[p_idx] and _rows_equal(pr, gr, tol=tol):
                used[p_idx] = True
                matched = True
                break
        if not matched:
            return False, f"黄金结果第 {g_idx + 1} 行在预测结果中未找到等价行: {gr}"
    return True, "multiset_match"


def extract_sql_tables(sql: str) -> set[str]:
    try:
        stmt = sqlglot.parse_one(sql, read="mysql")
    except Exception:
        return set()
    if stmt is None:
        return set()
    cte_names = {
        cte.alias_or_name.lower()
        for cte in stmt.find_all(exp.CTE)
        if cte.alias_or_name
    }
    return {
        t.name.lower()
        for t in stmt.find_all(exp.Table)
        if t.name and t.name.lower() not in cte_names
    }
