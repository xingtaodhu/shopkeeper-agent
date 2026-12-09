"""
数仓 MySQL 仓储

这一层对应文档里的 DW Repository，职责是到真实数仓中补齐配置文件里
没有显式维护的信息，例如字段类型和字段示例值。Service 层只关心
“需要哪些信息”，具体怎样查数仓由仓储层统一封装
SQL 生成闭环中的数据库环境读取 SQL 校验和最终查询执行也集中放在这里
"""

import asyncio
from collections.abc import Callable
from typing import Any

from sqlalchemy import text
from sqlalchemy.exc import OperationalError
from sqlalchemy.ext.asyncio import AsyncSession

from app.clients.mysql_client_manager import dw_mysql_client_manager
from app.conf.app_config import app_config
from app.core.cancellation import cancellation_registry
from app.core.context import request_id_ctx_var
from app.core.log import logger
from app.core.sql_security import (
    SQLRiskError,
    SQLSecurityError,
    SQLSecurityGuard,
    analyze_explain_plan,
    validate_mysql_identifier,
)


def _is_mysql_timeout_error(exc: OperationalError) -> bool:
    """判断是否为 MySQL max_execution_time 超时错误（错误码 3024 / 1969）"""
    orig = getattr(exc, "orig", None)
    args = getattr(orig, "args", ())
    if args and isinstance(args[0], int) and args[0] in {3024, 1969}:
        return True
    msg = str(exc).lower()
    return "maximum statement execution time exceeded" in msg


class DWMySQLRepository:
    """负责查询数仓真实表结构、字段样例值及安全执行只读 SQL"""

    def __init__(
        self,
        session: AsyncSession,
        sql_guard: SQLSecurityGuard | None = None,
        kill_session_factory: Callable[[], Any] | None = None,
    ):
        self.session = session
        self.sql_guard = sql_guard or SQLSecurityGuard(
            app_config.sql_security,
            allowed_database=app_config.db_dw.database,
        )
        self._kill_session_factory = kill_session_factory

    async def get_column_types(self, table_name: str) -> dict[str, str]:
        """查询整张表的字段类型，作为 ColumnInfo.type 的真实来源"""
        safe_table = validate_mysql_identifier(table_name)
        sql = f"SHOW COLUMNS FROM `{safe_table}`"
        result = await self.session.execute(text(sql))
        result_dict = result.mappings().fetchall()
        return {row["Field"]: row["Type"] for row in result_dict}

    async def get_column_values(
        self, table_name: str, column_name: str, limit: int = 10
    ) -> list:
        """抽样查询字段示例值，供元数据入库和后续检索链路复用"""
        safe_table = validate_mysql_identifier(table_name)
        safe_column = validate_mysql_identifier(column_name)
        if not isinstance(limit, int) or limit <= 0:
            raise SQLSecurityError(
                "采样行数上限必须为正整数",
                detail=f"非法 limit 参数: {limit!r}",
            )
        sql = f"SELECT DISTINCT `{safe_column}` FROM `{safe_table}` LIMIT :limit"
        result = await self.session.execute(text(sql), {"limit": limit})
        return [row[0] for row in result.fetchall()]

    async def get_db_info(self):
        """读取当前数仓数据库的方言和版本，供 SQL 生成提示词使用"""
        sql = "select version()"
        result = await self.session.execute(text(sql))
        version = result.scalar()

        # dialect 来自 SQLAlchemy 当前绑定的数据库方言，例如 mysql
        dialect = self.session.bind.dialect.name
        return {"dialect": dialect, "version": version}

    async def validate(self, sql: str, allowed_tables: set[str] | None = None) -> str:
        """先做 AST 安全校验与 LIMIT 改写，再用 EXPLAIN 解析并评估执行计划风险"""
        validated = self.sql_guard.validate_and_rewrite(
            sql, allowed_tables=allowed_tables
        )
        timeout_sec = self.sql_guard.config.execution_timeout_ms / 1000 + 2.0

        try:
            result = await asyncio.wait_for(
                self.session.execute(text(f"EXPLAIN {validated.safe_sql}")),
                timeout=timeout_sec,
            )
        except asyncio.TimeoutError as exc:
            await self.session.rollback()
            raise SQLRiskError(
                "SQL 执行计划分析超时，请简化查询条件",
                detail=f"EXPLAIN 超时（>{timeout_sec}s）",
            ) from exc

        explain_rows = [dict(row) for row in result.mappings().fetchall()]
        analyze_explain_plan(explain_rows, self.sql_guard.config)
        return validated.safe_sql

    async def _fetch_connection_id(self) -> int | None:
        try:
            res = await self.session.execute(text("SELECT CONNECTION_ID()"))
            val = res.scalar()
            return int(val) if val is not None else None
        except asyncio.CancelledError:
            raise
        except Exception:
            return None

    async def _kill_query(self, conn_id: int) -> None:
        """通过独立数据库连接向数仓服务端发送 KILL QUERY，中断慢查询线程"""
        factory = self._kill_session_factory or dw_mysql_client_manager.session_factory
        if factory is None:
            return
        try:
            async with factory() as kill_session:
                await kill_session.execute(
                    text("KILL QUERY :conn_id"),
                    {"conn_id": int(conn_id)},
                )
            logger.info(f"已向数仓 MySQL 发送 KILL QUERY conn_id={conn_id}")
        except Exception as exc:
            # 1094 (Unknown thread id) 表示查询已自然结束，无需报警
            logger.debug(f"执行 KILL QUERY conn_id={conn_id} 结束: {exc}")

    async def run(self, sql: str, allowed_tables: set[str] | None = None) -> list[dict]:
        """纵深防御：执行前再次校验并改写 LIMIT，设置服务端超时并使用 fetchmany 限制行数"""
        validated = self.sql_guard.validate_and_rewrite(
            sql, allowed_tables=allowed_tables
        )
        timeout_ms = self.sql_guard.config.execution_timeout_ms
        timeout_sec = timeout_ms / 1000 + 2.0

        await self.session.execute(
            text("SET SESSION max_execution_time = :timeout_ms"),
            {"timeout_ms": timeout_ms},
        )

        request_id = request_id_ctx_var.get()
        conn_id: int | None = None
        if (
            request_id not in ("", "-")
            and cancellation_registry.get(request_id) is not None
        ):
            conn_id = await self._fetch_connection_id()
            if conn_id is not None:
                cancellation_registry.set_dw_conn_id(request_id, conn_id)

        try:
            result = await asyncio.wait_for(
                self.session.execute(text(validated.safe_sql)),
                timeout=timeout_sec,
            )
        except asyncio.CancelledError:
            if conn_id is not None:
                await asyncio.shield(self._kill_query(conn_id))
            try:
                await asyncio.shield(self.session.rollback())
            except Exception:
                pass
            raise
        except asyncio.TimeoutError as exc:
            await self.session.rollback()
            raise SQLRiskError(
                "SQL 查询执行超时，请缩小查询范围或增加筛选条件",
                detail=f"查询在 {timeout_sec}s 内未完成",
            ) from exc
        except OperationalError as exc:
            if _is_mysql_timeout_error(exc):
                await self.session.rollback()
                raise SQLRiskError(
                    "SQL 查询执行超时，请缩小查询范围或增加筛选条件",
                    detail=f"MySQL max_execution_time ({timeout_ms}ms) 超时: {exc}",
                ) from exc
            raise
        finally:
            if request_id not in ("", "-"):
                cancellation_registry.clear_dw_conn_id(request_id)

        rows = result.mappings().fetchmany(self.sql_guard.config.max_limit)
        return [dict(row) for row in rows]
