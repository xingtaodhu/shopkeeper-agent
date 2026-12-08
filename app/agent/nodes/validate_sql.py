"""
SQL 校验节点

负责在真正执行查询前，先经过 AST 安全护栏校验与 LIMIT 改写，再用数据库 EXPLAIN
分析语法与扫描代价。校验结果通过 state["error"] 交给 graph.py 的条件边判断；
硬性安全违规会直接快速阻断，可重试错误受 max_sql_retries 上限保护。
"""

from langgraph.runtime import Runtime

from app.agent.context import DataAgentContext
from app.agent.state import DataAgentState
from app.conf.app_config import app_config
from app.core.log import logger
from app.core.sql_security import SQLSecurityError, SQLValidationError
from app.repositories.mysql.dw.dw_mysql_repository import DWMySQLRepository


def _extract_allowed_tables(state: DataAgentState) -> set[str] | None:
    """当开启表白名单时，从上下文表信息中提取允许查询的表名集合"""
    if not app_config.sql_security.enforce_table_whitelist:
        return None
    table_infos = state.get("table_infos") or []
    return {t["name"] for t in table_infos if t.get("name")}


async def validate_sql(state: DataAgentState, runtime: Runtime[DataAgentContext]):
    """校验 SQL，并返回更新后的安全 SQL 与 error 字段控制后续条件分支"""

    writer = runtime.stream_writer
    step = "校验SQL"
    writer({"type": "progress", "step": step, "status": "running"})

    try:
        # 读取 generate_sql 或 correct_sql 写入状态的候选 SQL
        sql = state["sql"]
        allowed_tables = _extract_allowed_tables(state)

        # SQL 可用性与安全校验统一交给 DW Repository
        dw_mysql_repository: DWMySQLRepository = runtime.context["dw_mysql_repository"]

        try:
            safe_sql = await dw_mysql_repository.validate(
                sql, allowed_tables=allowed_tables
            )
            writer({"type": "progress", "step": step, "status": "success"})
            logger.info(f"SQL 安全与语法校验通过：{safe_sql}")
            return {"sql": safe_sql, "error": None}
        except SQLSecurityError as e:
            # 硬性安全违规不进入纠错重试，立即阻断
            logger.warning(f"SQL 安全校验拦截：{e.detail}")
            writer({"type": "progress", "step": step, "status": "error"})
            raise
        except Exception as e:
            retry_count = state.get("retry_count", 0)
            max_retries = app_config.sql_security.max_sql_retries
            if retry_count >= max_retries:
                logger.error(f"SQL 校验失败且已达到最大重试次数 ({max_retries})：{e}")
                writer({"type": "progress", "step": step, "status": "error"})
                raise SQLValidationError(
                    "生成的 SQL 多次校验未通过，请尝试调整提问方式",
                    detail=str(e),
                ) from e

            # 不抛出异常中断图执行，而是把错误写入状态，供条件分支进入 correct_sql
            logger.info(
                f"SQL 校验未通过（第 {retry_count + 1}/{max_retries} 次重试准备）：{e}"
            )
            writer({"type": "progress", "step": step, "status": "success"})
            return {"error": str(e)}

    except SQLSecurityError:
        raise
    except SQLValidationError:
        raise
    except Exception as e:
        logger.error(f"{step} failed: {e}")
        writer({"type": "progress", "step": step, "status": "error"})
        raise
