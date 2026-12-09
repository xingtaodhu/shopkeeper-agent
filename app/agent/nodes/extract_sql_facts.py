"""
确定性 AST 口径抽取节点（0 LLM 成本）

基于真实执行的 safe_sql 与元数据生成人话版查询口径卡片、中文列映射与四类主动预警，
并即时通过 SSE logic_card 事件下发前端。
"""

from langgraph.runtime import Runtime

from app.agent.context import DataAgentContext
from app.agent.state import DataAgentState
from app.core.log import logger
from app.core.sql_explainer import extract_sql_facts


async def extract_sql_facts_node(
    state: DataAgentState, runtime: Runtime[DataAgentContext]
):
    """确定性抽取 SQL 口径卡片与主动风险预警"""

    step = "解析查询口径"
    writer = runtime.stream_writer
    writer({"type": "progress", "step": step, "status": "running"})

    try:
        safe_sql = state.get("sql") or ""
        query = state.get("original_query") or state.get("query") or ""
        table_infos = state.get("table_infos") or []
        metric_infos = state.get("metric_infos") or []
        rows = state.get("sql_result") or []
        retrieved_values = state.get("retrieved_value_infos") or []

        logic_card, column_meta, warnings = extract_sql_facts(
            safe_sql=safe_sql,
            query=query,
            table_infos=table_infos,
            metric_infos=metric_infos,
            rows=rows,
            retrieved_value_infos=retrieved_values,
        )

        writer({"type": "progress", "step": step, "status": "success"})
        writer(
            {
                "type": "logic_card",
                "logic_card": logic_card,
                "column_meta": column_meta,
                "warnings": warnings,
            }
        )
        return {
            "logic_card": logic_card,
            "column_meta": column_meta,
            "warnings": warnings,
        }
    except Exception as exc:
        logger.warning(f"解析查询口径失败（降级跳过）: {exc}")
        writer({"type": "progress", "step": step, "status": "error"})
        return {}
