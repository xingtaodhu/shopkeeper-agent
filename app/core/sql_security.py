"""
SQL 安全护栏与执行计划风控模块

提供面向 NL2SQL 场景的纵深防御能力：
1. 词法与格式预检：剥离合法 Markdown 代码围栏，拦截 MySQL 条件注释（/*!）与优化器提示（/*+）及 INTO OUTFILE/DUMPFILE
2. AST 级只读校验：基于 sqlglot 解析 MySQL 方言，仅放行单条 SELECT / CTE / UNION / INTERSECT / EXCEPT
3. 危险能力拦截：禁止 DDL/DML、多语句、系统库、跨库访问、危险函数、系统变量/用户变量、加锁读与表白名单外访问
4. 防打爆改写与风控：强制补齐或截断 LIMIT / OFFSET，基于 EXPLAIN 分析全表扫描与笛卡尔积扇出风险
5. 安全标识符校验：防止 SHOW COLUMNS / 采样查询中的表名与列名拼接注入
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import sqlglot
from sqlglot import exp
from sqlglot.errors import ParseError
from sqlglot.tokens import Tokenizer, TokenType

from app.conf.app_config import SQLSecurityConfig

_IDENTIFIER_PATTERN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_MARKDOWN_FENCE_PATTERN = re.compile(
    r"^\s*```(?:sql|mysql)?\s*\n?(.*?)\n?```\s*$",
    re.IGNORECASE | re.DOTALL,
)


class SQLGuardError(Exception):
    """SQL 安全与校验异常基类，区分面向用户的脱敏文案与内部日志明细"""

    def __init__(self, user_message: str, detail: str | None = None):
        self.user_message = user_message
        self.detail = detail or user_message
        super().__init__(self.detail)


class SQLSecurityError(SQLGuardError):
    """硬性安全违规异常（不可重试，必须立即阻断执行）"""

    def __init__(
        self,
        user_message: str = "SQL 未通过安全策略校验，已拦截执行",
        detail: str | None = None,
    ):
        super().__init__(user_message=user_message, detail=detail)


class SQLSyntaxError(SQLGuardError):
    """SQL 语法或空语句异常（可进入纠错重试）"""

    def __init__(
        self,
        user_message: str = "生成的 SQL 语法无效，请尝试调整提问方式",
        detail: str | None = None,
    ):
        super().__init__(user_message=user_message, detail=detail)


class SQLRiskError(SQLGuardError):
    """高风险查询或执行超时异常（可进入纠错重试或安全降级）"""

    def __init__(
        self,
        user_message: str = "查询涉及过大扫描范围或执行超时，已拦截执行",
        detail: str | None = None,
    ):
        super().__init__(user_message=user_message, detail=detail)


class SQLValidationError(SQLGuardError):
    """SQL 经过多次校验/修正仍未通过的终态异常"""

    def __init__(
        self,
        user_message: str = "生成的 SQL 多次校验未通过，请尝试调整提问方式",
        detail: str | None = None,
    ):
        super().__init__(user_message=user_message, detail=detail)


@dataclass(frozen=True)
class ValidatedSQL:
    """AST 校验与安全改写后的结果"""

    original_sql: str
    safe_sql: str
    tables: list[str]
    limit_rewritten: bool


def validate_mysql_identifier(name: str) -> str:
    """严格校验 MySQL 表名或列名标识符，防止元数据查询拼接注入"""
    if not isinstance(name, str) or not _IDENTIFIER_PATTERN.fullmatch(name):
        raise SQLSecurityError(
            "包含非法的数据库标识符",
            detail=f"非法 MySQL 标识符: {name!r}",
        )
    return name


def extract_sql(raw_sql: str) -> str:
    """清洗模型输出的 SQL，并做词法级条件注释/Hint/文件导出预检"""
    if not isinstance(raw_sql, str):
        raise SQLSyntaxError(detail="SQL 内容必须为字符串")

    cleaned = raw_sql.strip()
    fence_match = _MARKDOWN_FENCE_PATTERN.match(cleaned)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    if not cleaned:
        raise SQLSyntaxError(detail="生成的 SQL 为空")

    try:
        tokens = Tokenizer(dialect="mysql").tokenize(cleaned)
    except Exception as exc:
        raise SQLSyntaxError(detail=f"SQL 词法解析失败: {exc}") from exc

    # 扫描 Token：拦截 INTO OUTFILE / INTO DUMPFILE，并检查源码中的条件注释与优化器 Hint
    for idx, token in enumerate(tokens):
        for comment in token.comments:
            stripped = comment.lstrip()
            if stripped.startswith("!") or stripped.startswith("+"):
                raise SQLSecurityError(
                    "禁止使用 MySQL 条件注释或优化器提示",
                    detail=f"检测到被禁止的注释指令: /*{comment}*/",
                )

        if (
            token.token_type == TokenType.INTO
            and idx + 1 < len(tokens)
            and tokens[idx + 1].text.upper() in {"OUTFILE", "DUMPFILE"}
        ):
            raise SQLSecurityError(
                "禁止执行文件导出操作",
                detail=f"检测到危险导出语法: INTO {tokens[idx + 1].text.upper()}",
            )

        if (
            token.text.upper() == "LOAD"
            and idx + 1 < len(tokens)
            and tokens[idx + 1].text.upper() in {"DATA", "XML"}
        ):
            raise SQLSecurityError(
                "禁止执行文件导入操作",
                detail=f"检测到危险导入语法: LOAD {tokens[idx + 1].text.upper()}",
            )

    return cleaned


def _build_forbidden_node_types() -> tuple[type[exp.Expression], ...]:
    """按当前 sqlglot 版本动态构建禁止出现的 AST 节点类型元组"""
    node_names = [
        "Insert",
        "Update",
        "Delete",
        "Drop",
        "Alter",
        "Create",
        "TruncateTable",
        "Merge",
        "Command",
        "Set",
        "SetItem",
        "Grant",
        "Revoke",
        "Transaction",
        "Commit",
        "Rollback",
        "Use",
        "Show",
        "Describe",
        "Explain",
        "Pragma",
        "Copy",
        "LoadData",
        "Lock",
        "Kill",
        "Cache",
        "Analyze",
        "Execute",
        "Prepare",
        "Deallocate",
        "Call",
        "Into",
        "LockingStatement",
        "LockingProperty",
        "Hint",
        "SessionParameter",
        "Parameter",
        "PropertyEQ",
        "CurrentUser",
        "CurrentSchema",
        "CurrentDatabase",
        "CurrentVersion",
        "SessionUser",
    ]
    return tuple(
        cls for name in node_names if (cls := getattr(exp, name, None)) is not None
    )


class SQLSecurityGuard:
    """基于 sqlglot AST 的 MySQL 只读安全护栏"""

    ALLOWED_TOP_LEVEL_TYPES = (exp.Select, exp.Union, exp.Intersect, exp.Except)
    FORBIDDEN_DATABASES = {
        "information_schema",
        "mysql",
        "performance_schema",
        "sys",
        "ndbinfo",
    }
    FORBIDDEN_FUNCTIONS = {
        "sleep",
        "benchmark",
        "load_file",
        "load_xml",
        "get_lock",
        "release_lock",
        "release_all_locks",
        "is_free_lock",
        "is_used_lock",
        "wait_for_executed_gtid_set",
        "wait_until_sql_thread_after_gtids",
        "user",
        "current_user",
        "session_user",
        "system_user",
        "version",
        "database",
        "schema",
        "connection_id",
        "uuid_short",
        "ps_current_thread_id",
        "ps_thread_id",
        "sys_eval",
        "sys_exec",
        "extractvalue",
        "updatexml",
    }
    FORBIDDEN_NODE_TYPES = _build_forbidden_node_types()

    def __init__(
        self,
        config: SQLSecurityConfig,
        allowed_database: str | None = None,
    ):
        self.config = config
        self.allowed_database = allowed_database.lower() if allowed_database else None

    def _resolve_allowed_tables(
        self, runtime_allowed_tables: set[str] | None
    ) -> set[str] | None:
        """合并静态配置白名单与运行时上下文表白名单"""
        cfg_tables = (
            {t.lower() for t in self.config.allowed_tables if t}
            if self.config.allowed_tables
            else None
        )
        rt_tables = (
            {t.lower() for t in runtime_allowed_tables}
            if runtime_allowed_tables is not None
            else None
        )

        if cfg_tables is not None and rt_tables is not None:
            return cfg_tables & rt_tables
        if cfg_tables is not None:
            return cfg_tables
        return rt_tables

    def _check_ast_nodes(
        self,
        stmt: exp.Expression,
        effective_allowed_tables: set[str] | None,
    ) -> list[str]:
        """遍历整棵 AST，拦截危险语句、函数、变量、系统库与未授权表"""
        cte_names = {
            cte.alias_or_name.lower()
            for cte in stmt.find_all(exp.CTE)
            if cte.alias_or_name
        }

        for node in stmt.walk():
            if isinstance(node, self.FORBIDDEN_NODE_TYPES):
                raise SQLSecurityError(
                    "SQL 包含被禁止的语法或操作",
                    detail=f"检测到禁止的 AST 节点: {type(node).__name__}",
                )

            if node.args.get("into") is not None or node.args.get("locks"):
                raise SQLSecurityError(
                    "禁止执行加锁读或 INTO 写入操作",
                    detail=f"检测到禁止的子句参数: {type(node).__name__}",
                )

            if isinstance(node, exp.Func):
                sql_name = node.sql_name().lower() if hasattr(node, "sql_name") else ""
                raw_name = str(getattr(node, "name", "") or "").lower()
                if (
                    sql_name in self.FORBIDDEN_FUNCTIONS
                    or raw_name in self.FORBIDDEN_FUNCTIONS
                ):
                    func_label = sql_name or raw_name
                    raise SQLSecurityError(
                        "禁止调用系统或高危函数",
                        detail=f"检测到禁止的函数调用: {func_label}",
                    )

        accessed_tables: list[str] = []
        seen_tables: set[str] = set()

        for table in stmt.find_all(exp.Table):
            if table.catalog:
                raise SQLSecurityError(
                    "禁止跨目录访问数据库对象",
                    detail=f"检测到非法 catalog 访问: {table.catalog}",
                )

            db_name = table.db.lower() if table.db else ""
            table_name = table.name.lower() if table.name else ""

            if db_name:
                if db_name in self.FORBIDDEN_DATABASES:
                    raise SQLSecurityError(
                        "禁止访问系统元数据表",
                        detail=f"禁止访问系统库: {db_name}",
                    )
                if self.allowed_database and db_name != self.allowed_database:
                    raise SQLSecurityError(
                        "禁止跨库访问未授权数据库",
                        detail=f"禁止跨库访问: {db_name}（仅允许 {self.allowed_database}）",
                    )

            if not db_name and table_name in cte_names:
                continue

            if not table_name:
                continue

            if (
                effective_allowed_tables is not None
                and table_name not in effective_allowed_tables
            ):
                raise SQLSecurityError(
                    "SQL 访问了未授权的数据表",
                    detail=f"表 {table_name} 不在允许访问的白名单内",
                )

            if table_name not in seen_tables:
                seen_tables.add(table_name)
                accessed_tables.append(table_name)

        return accessed_tables

    def _enforce_limit_and_offset(self, stmt: exp.Expression) -> bool:
        """强制检查 OFFSET 上限并补齐或截断顶层 LIMIT"""
        offset_node = stmt.args.get("offset")
        if offset_node is not None:
            offset_expr = offset_node.args.get("expression")
            if not isinstance(offset_expr, exp.Literal) or not offset_expr.is_int:
                raise SQLSecurityError(
                    "OFFSET 必须为非负整数常量",
                    detail=f"非法 OFFSET 表达式: {offset_node.sql(dialect='mysql')}",
                )
            offset_val = int(offset_expr.this)
            if offset_val < 0:
                raise SQLSecurityError(
                    "OFFSET 不能为负数",
                    detail=f"非法负数 OFFSET: {offset_val}",
                )
            if offset_val > self.config.max_offset:
                raise SQLRiskError(
                    f"分页偏移量超出安全上限（最大 {self.config.max_offset}）",
                    detail=f"OFFSET {offset_val} 超过上限 {self.config.max_offset}",
                )

        limit_node = stmt.args.get("limit")
        if limit_node is None:
            stmt.set(
                "limit", exp.Limit(expression=exp.Literal.number(self.config.max_limit))
            )
            return True

        limit_expr = limit_node.args.get("expression")
        if not isinstance(limit_expr, exp.Literal) or not limit_expr.is_int:
            raise SQLSecurityError(
                "LIMIT 必须为正整数常量",
                detail=f"非法 LIMIT 表达式: {limit_node.sql(dialect='mysql')}",
            )

        limit_val = int(limit_expr.this)
        if limit_val <= 0:
            raise SQLSecurityError(
                "LIMIT 必须为正整数",
                detail=f"非法 LIMIT 值: {limit_val}",
            )

        if limit_val > self.config.max_limit:
            stmt.set(
                "limit", exp.Limit(expression=exp.Literal.number(self.config.max_limit))
            )
            return True

        return False

    def validate_and_rewrite(
        self,
        raw_sql: str,
        allowed_tables: set[str] | None = None,
    ) -> ValidatedSQL:
        """校验 SQL 安全性并返回改写后的安全 SQL"""
        cleaned = extract_sql(raw_sql)

        try:
            statements = [
                s for s in sqlglot.parse(cleaned, read="mysql") if s is not None
            ]
        except ParseError as exc:
            raise SQLSyntaxError(detail=f"SQL 语法解析失败: {exc}") from exc

        if not statements:
            raise SQLSyntaxError(detail="未能解析出有效 SQL 语句")

        if len(statements) > 1:
            raise SQLSecurityError(
                "禁止执行多条 SQL 语句",
                detail=f"检测到 {len(statements)} 条 SQL 语句",
            )

        stmt = statements[0]
        if not isinstance(stmt, self.ALLOWED_TOP_LEVEL_TYPES):
            raise SQLSecurityError(
                "仅允许执行只读 SELECT 查询",
                detail=f"禁止的顶层语句类型: {type(stmt).__name__}",
            )

        effective_allowed_tables = self._resolve_allowed_tables(allowed_tables)
        tables = self._check_ast_nodes(stmt, effective_allowed_tables)
        limit_rewritten = self._enforce_limit_and_offset(stmt)
        safe_sql = stmt.sql(dialect="mysql", comments=False)

        return ValidatedSQL(
            original_sql=cleaned,
            safe_sql=safe_sql,
            tables=tables,
            limit_rewritten=limit_rewritten,
        )


def analyze_explain_plan(explain_rows: list[dict], config: SQLSecurityConfig) -> None:
    """分析 MySQL EXPLAIN 执行计划，拦截高代价全表扫描与笛卡尔积扇出"""
    if not explain_rows:
        return

    block_products: dict[object, int] = {}

    for row in explain_rows:
        block_id = row.get("id")
        table_name = str(row.get("table") or "")
        access_type = str(row.get("type") or "").upper()
        raw_rows = row.get("rows")
        est_rows = int(raw_rows) if raw_rows is not None else 0

        if est_rows > config.max_explain_rows:
            raise SQLRiskError(
                "查询预估扫描行数过大，请增加筛选条件",
                detail=f"表 {table_name} 预估扫描 {est_rows} 行，超过上限 {config.max_explain_rows}",
            )

        if access_type == "ALL" and est_rows > config.full_scan_row_threshold:
            raise SQLRiskError(
                "查询触发大表全表扫描，请补充索引字段或筛选条件",
                detail=(
                    f"表 {table_name} 触发全表扫描 (type=ALL, rows={est_rows})，"
                    f"超过阈值 {config.full_scan_row_threshold}"
                ),
            )

        if est_rows > 0:
            prev = block_products.get(block_id, 1)
            new_product = prev * est_rows
            if new_product > config.max_explain_join_rows:
                raise SQLRiskError(
                    "多表关联预估扫描组合数过大，可能存在缺少关联条件的笛卡尔积",
                    detail=(
                        f"查询块 {block_id} 预估连乘行数 {new_product} "
                        f"超过上限 {config.max_explain_join_rows}"
                    ),
                )
            block_products[block_id] = new_product
