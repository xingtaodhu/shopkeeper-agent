"""
召回与过滤阶段 Recall@K 评估器
"""

from __future__ import annotations


def compute_recall(expected: list[str], retrieved: list[str]) -> float:
    """计算预期项在召回/过滤结果中的覆盖率（Recall）"""
    exp_set = {item.strip().lower() for item in expected if item and item.strip()}
    if not exp_set:
        return 1.0
    ret_set = {item.strip().lower() for item in retrieved if item and item.strip()}
    return len(exp_set & ret_set) / len(exp_set)
