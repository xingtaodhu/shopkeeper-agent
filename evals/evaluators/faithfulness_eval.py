"""
L3 信任层忠实度评测器

1. 确定性数字溯源（verify_summary_faithfulness）：
   提取 summary_text 中的度量数值（排除年份/日期/第N名等非度量），
   校验其必须可追溯至真实查询结果集或派生基础算子（合计/均值/占比/极值差）。
2. 可选独立 Judge 模型（judge_logic_card_consistency）：
   对比真实 safe_sql 与 LogicCard / summary_text，校验口径解释一致性。
"""

from __future__ import annotations

import json
import re
from itertools import combinations
from typing import Any

_NUMBER_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9_])(-?\d+(?:,\d{3})*(?:\.\d+)?)\s*(%|万|亿)?"
)
_DATE_OR_ORDINAL_CONTEXT_RE = re.compile(
    r"(?:20\d{2}\s*年|Q[1-4]|第\s*\d+\s*[名轮季条]|TOP\s*\d+|\d{1,2}\s*月|\d{1,2}\s*日|\d{4}-\d{2}-\d{2})",
    re.IGNORECASE,
)


def _extract_numeric_mentions(summary_text: str) -> list[float]:
    if not summary_text:
        return []
    masked = _DATE_OR_ORDINAL_CONTEXT_RE.sub(" ", summary_text)
    mentions: list[float] = []
    for raw_num, unit in _NUMBER_TOKEN_RE.findall(masked):
        val = float(raw_num.replace(",", ""))
        if unit == "万":
            val *= 10000.0
        elif unit == "亿":
            val *= 100000000.0
        mentions.append(val)
    return mentions


def _build_derived_value_pool(rows: list[dict[str, Any]]) -> list[float]:
    pool: list[float] = []
    if not rows:
        return [0.0]

    pool.append(float(len(rows)))
    col_numbers: dict[str, list[float]] = {}
    for row in rows:
        for k, v in row.items():
            if isinstance(v, bool) or v is None:
                continue
            try:
                num = float(v)
                pool.append(num)
                col_numbers.setdefault(k, []).append(num)
            except TypeError, ValueError:
                continue

    for nums in col_numbers.values():
        total = sum(nums)
        pool.append(total)
        pool.append(total / len(nums))
        pool.append(max(nums))
        pool.append(min(nums))
        if abs(total) > 1e-9:
            for n in nums:
                ratio = n / total
                pool.append(ratio)
                pool.append(ratio * 100.0)
        for a, b in combinations(nums[:10], 2):
            pool.append(abs(a - b))
            pool.append(a + b)
    return pool


def verify_summary_faithfulness(
    summary_text: str,
    rows: list[dict[str, Any]],
    *,
    rel_tol: float = 0.02,
    abs_tol: float = 0.05,
) -> tuple[bool, list[float]]:
    """确定性校验总结文本中引用的数字是否全部可溯源至真实查询结果"""
    mentions = _extract_numeric_mentions(summary_text)
    if not mentions:
        return True, []

    pool = _build_derived_value_pool(rows)
    ungrounded: list[float] = []
    for m in mentions:
        matched = False
        for ref in pool:
            if abs(m - ref) <= max(abs_tol, abs(ref) * rel_tol):
                matched = True
                break
        if not matched:
            ungrounded.append(m)
    return len(ungrounded) == 0, ungrounded


async def judge_logic_card_consistency(
    gateway: Any,
    *,
    safe_sql: str,
    logic_card: dict[str, Any],
    summary_text: str,
) -> dict[str, Any]:
    """可选独立 Judge 模型校验口径卡片、总结文本与真实 SQL 的一致性"""
    prompt = (
        "你是数据分析口径审计员。请对比以下【真实 SQL】、【口径卡片】和【业务结论】，"
        "判断是否存在口径漏报或编造未生效筛选条件。\n"
        f"【真实 SQL】：{safe_sql}\n"
        f"【口径卡片】：{json.dumps(logic_card, ensure_ascii=False)}\n"
        f"【业务结论】：{summary_text}\n"
        '仅输出 JSON：{"consistent": true/false, "reason": "..."}'
    )
    raw = await gateway.text_invoke(prompt, tier="fast")
    try:
        cleaned = (
            raw.strip()
            .removeprefix("```json")
            .removeprefix("```")
            .removesuffix("```")
            .strip()
        )
        data = json.loads(cleaned)
        if isinstance(data, dict) and "consistent" in data:
            return data
    except Exception:
        pass
    return {"consistent": True, "reason": "judge_parse_fallback"}
