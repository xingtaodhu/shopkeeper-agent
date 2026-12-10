"""
电商问数 Agent 状态定义

State 是 LangGraph 各节点之间传递和更新的共享数据。
所有字段必须保持可序列化，以兼容 Checkpointer 断点快照与恢复。
"""

from typing import TypedDict

from app.entities.column_info import ColumnInfo
from app.entities.metric_info import MetricInfo
from app.entities.value_info import ValueInfo


class MetricInfoState(TypedDict):
    """面向 SQL 生成提示词的指标信息"""

    name: str
    description: str
    relevant_columns: list[str]
    alias: list[str]


class ColumnInfoState(TypedDict):
    """表上下文中的字段信息"""

    name: str
    type: str
    role: str
    examples: list
    description: str
    alias: list[str]


class TableInfoState(TypedDict):
    """SQL 生成阶段真正传给模型的表结构上下文"""

    name: str
    role: str
    description: str
    columns: list[ColumnInfoState]


class DateInfoState(TypedDict):
    """SQL 生成阶段使用的当前日期上下文"""

    date: str
    weekday: str
    quarter: str


class DBInfoState(TypedDict):
    """SQL 生成阶段使用的数据库环境信息"""

    dialect: str
    version: str


class ClarificationTurn(TypedDict):
    """单轮澄清问答记录"""

    question: str
    answer: str


class ConversationTurnSummary(TypedDict, total=False):
    """多轮历史摘要条目（仅包含最近 N 轮有效成功轮次）"""

    turn_index: int
    user_query: str
    rewritten_query: str
    intent: str
    metrics_used: list[str]
    sql: str
    result_preview: list[dict]
    row_count: int


class DataAgentState(TypedDict, total=False):
    """一次问数链路中的核心状态"""

    query: str  # 当前用于检索和 SQL 生成的查询（澄清后会融合补充信息）
    original_query: str  # 用户最初输入的问题

    # 多轮上下文与结果解读字段
    conversation_history: list[ConversationTurnSummary]
    previous_sql: str | None
    previous_metrics: list[str]
    previous_result_rows: list[dict] | None

    # 意图识别与直接回复/拒答字段
    intent: str  # data_query | analyze_previous | clarify | chat_or_help | out_of_scope
    intent_reason: str  # 意图/拒答细分原因
    direct_response: str  # chat_or_help / out_of_scope 面向用户的回复文案
    suggestions: list[str]  # 可点击的推荐问法

    # HITL 澄清字段
    clarification_question: str
    clarification_options: list[str]
    clarification_round: int
    clarification_history: list[ClarificationTurn]
    clarification_source: str  # pre_intent | data_sufficiency

    # 召回与上下文字段
    keywords: list[str]
    retrieved_column_infos: list[ColumnInfo]
    retrieved_metric_infos: list[MetricInfo]
    retrieved_value_infos: list[ValueInfo]

    table_infos: list[TableInfoState]
    metric_infos: list[MetricInfoState]
    date_info: DateInfoState
    db_info: DBInfoState

    # 过滤后数据边界核查字段
    data_sufficient: bool
    missing_data_reason: str

    # SQL 闭环字段
    sql: str
    error: str | None
    retry_count: int

    # 信任层与结果字段
    sql_result: list[dict]
    logic_card: dict
    column_meta: list[dict]
    warnings: list[dict]
    summary_text: str
