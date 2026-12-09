"""
SQL 执行节点

负责执行最终 SQL，记录脱敏日志并下发结果事件与写回 sql_result 状态。
"""

from langgraph.runtime import Runtime

from app.agent.context import DataAgentContext
from app.agent.state import DataAgentState
from app.conf.app_config import app_config
from app.core.context import summarize_sql_result
from app.core.log import logger
from app.repositories.mysql.meta.conversation_repository import to_json_safe


async def run_sql(state: DataAgentState, runtime: Runtime[DataAgentContext]):
    """执行 SQL 并产出最终问数结果"""

    writer = runtime.stream_writer
    step = "执行SQL"
    writer({"type": "progress", "step": step, "status": "running"})

    try:
        sql = state["sql"]
        dw_mysql_repository = runtime.context["dw_mysql_repository"]

        allowed_tables = None
        if app_config.sql_security.enforce_table_whitelist:
            table_infos = state.get("table_infos") or []
            allowed_tables = {t["name"] for t in table_infos if t.get("name")}

        result = await dw_mysql_repository.run(sql, allowed_tables=allowed_tables)
        safe_rows = to_json_safe(result)
        if app_config.observability.redact_sql_results:
            logger.info(f"SQL执行完成：{summarize_sql_result(safe_rows)}")
        else:
            logger.info(f"SQL执行结果：{safe_rows}")
        writer({"type": "progress", "step": step, "status": "success"})
        writer({"type": "result", "data": safe_rows})
        return {"sql_result": safe_rows}

    except Exception as e:
        logger.error(f"{step} failed: {e}")
        writer({"type": "progress", "step": step, "status": "error"})
        raise
