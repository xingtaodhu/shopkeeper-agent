"""
LLM 结构化输出 Schema 与业务域校验定义

集中管理全链路所有大模型调用节点的 Pydantic v2 输出模型与领域约束校验器，
配合 LLMGateway 实现自适应协议、纠错重试与节点级安全降级。
"""

from __future__ import annotations

import re
from typing import Any, Literal

import sqlglot
from pydantic import BaseModel, Field, ValidationInfo, model_validator
from sqlglot.errors import ParseError

_SQL_FENCE_RE = re.compile(
    r"^\s*```(?:sql|mysql)?\s*\n?(.*?)\n?```\s*$",
    re.IGNORECASE | re.DOTALL,
)


class IntentDecisionSchema(BaseModel):
    """意图识别与上下文改写输出 Schema"""

    intent: Literal[
        "data_query",
        "analyze_previous",
        "clarify",
        "chat_or_help",
        "out_of_scope",
    ]
    reason: str | None = None
    rewritten_query: str | None = None
    clarification_question: str | None = None
    clarification_options: list[str] = Field(default_factory=list)
    message: str | None = None
    suggestions: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_clarification(self) -> IntentDecisionSchema:
        if self.intent == "clarify" and not (self.clarification_question or "").strip():
            raise ValueError("intent 为 clarify 时必须提供非空 clarification_question")
        return self


class KeywordListSchema(BaseModel):
    """关键词扩展输出 Schema（兼容顶层 JSON 数组或字典包装）"""

    keywords: list[str] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def _coerce_list(cls, data: Any) -> Any:
        if isinstance(data, list):
            return {
                "keywords": [str(item).strip() for item in data if str(item).strip()]
            }
        if (
            isinstance(data, dict)
            and "keywords" in data
            and isinstance(data["keywords"], list)
        ):
            return {
                "keywords": [
                    str(item).strip() for item in data["keywords"] if str(item).strip()
                ]
            }
        return data


class FilteredTablesSchema(BaseModel):
    """表结构过滤输出 Schema，校验返回的表与字段必须属于候选集"""

    tables: dict[str, list[str]] = Field(default_factory=dict)

    @model_validator(mode="before")
    @classmethod
    def _coerce_mapping(cls, data: Any) -> Any:
        if isinstance(data, dict):
            if "tables" in data and isinstance(data["tables"], dict) and len(data) == 1:
                return data
            # 允许模型直接输出 {table_name: [col1, col2]}
            if all(isinstance(v, list) for v in data.values()):
                return {"tables": data}
        return data

    @model_validator(mode="after")
    def _validate_candidates(self, info: ValidationInfo) -> FilteredTablesSchema:
        ctx = info.context or {}
        allowed_tables: dict[str, set[str]] | None = ctx.get("allowed_tables")
        if allowed_tables is None:
            return self

        for table_name, cols in self.tables.items():
            if table_name not in allowed_tables:
                raise ValueError(f"表名 '{table_name}' 不在候选表集合中")
            allowed_cols = allowed_tables[table_name]
            for col in cols:
                if col not in allowed_cols:
                    raise ValueError(f"字段 '{table_name}.{col}' 不在候选字段集合中")
        return self


class FilteredMetricsSchema(BaseModel):
    """指标过滤输出 Schema，校验返回的指标必须属于候选集"""

    metrics: list[str] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def _coerce_list(cls, data: Any) -> Any:
        if isinstance(data, list):
            return {
                "metrics": [str(item).strip() for item in data if str(item).strip()]
            }
        if (
            isinstance(data, dict)
            and "metrics" in data
            and isinstance(data["metrics"], list)
        ):
            return {
                "metrics": [
                    str(item).strip() for item in data["metrics"] if str(item).strip()
                ]
            }
        return data

    @model_validator(mode="after")
    def _validate_candidates(self, info: ValidationInfo) -> FilteredMetricsSchema:
        ctx = info.context or {}
        allowed_metrics: set[str] | None = ctx.get("allowed_metrics")
        if allowed_metrics is None:
            return self

        for metric in self.metrics:
            if metric not in allowed_metrics:
                raise ValueError(f"指标 '{metric}' 不在候选指标集合中")
        return self


class SufficiencySchema(BaseModel):
    """数据边界核查输出 Schema"""

    action: Literal["proceed", "clarify", "reject"]
    reason: str | None = None
    message: str | None = None
    clarification_question: str | None = None
    clarification_options: list[str] = Field(default_factory=list)
    suggestions: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_clarification(self) -> SufficiencySchema:
        if self.action == "clarify" and not (self.clarification_question or "").strip():
            raise ValueError("action 为 clarify 时必须提供非空 clarification_question")
        return self


class SQLOutputSchema(BaseModel):
    """SQL 生成/修正输出 Schema：自动剥离 Markdown 代码块并执行 sqlglot 语法预检"""

    sql: str

    @model_validator(mode="before")
    @classmethod
    def _coerce_sql(cls, data: Any) -> Any:
        if isinstance(data, str):
            return {"sql": data}
        return data

    @model_validator(mode="after")
    def _strip_and_parse(self) -> SQLOutputSchema:
        cleaned = self.sql.strip()
        fence_match = _SQL_FENCE_RE.match(cleaned)
        if fence_match:
            cleaned = fence_match.group(1).strip()
        if not cleaned:
            raise ValueError("生成的 SQL 为空")
        try:
            parsed = sqlglot.parse_one(cleaned, read="mysql")
        except ParseError as exc:
            raise ValueError(f"SQL 语法预检失败: {exc}") from exc
        if parsed is None:
            raise ValueError("未能解析出有效 SQL 语句")
        self.sql = cleaned
        return self
