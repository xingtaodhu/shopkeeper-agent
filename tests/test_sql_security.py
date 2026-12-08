"""
SQL 安全护栏、仓储防打爆、纠错闭环与异常脱敏测试套件
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from sqlalchemy.exc import OperationalError

from app.agent.graph import graph
from app.agent.nodes.correct_sql import correct_sql
from app.agent.nodes.validate_sql import validate_sql
from app.clients.mysql_client_manager import MySQLClientManager
from app.conf.app_config import DBConfig, SQLSecurityConfig, app_config
from app.core.sql_security import (
    SQLRiskError,
    SQLSecurityError,
    SQLSecurityGuard,
    SQLSyntaxError,
    SQLValidationError,
    analyze_explain_plan,
    validate_mysql_identifier,
)
from app.repositories.mysql.dw.dw_mysql_repository import DWMySQLRepository
from app.services.query_service import QueryService


def make_guard(**overrides) -> SQLSecurityGuard:
    config = SQLSecurityConfig(**overrides)
    return SQLSecurityGuard(config=config, allowed_database="dw")


def make_mock_result(rows: list[dict] | None = None):
    rows = rows or []
    mappings = MagicMock()
    mappings.fetchall.return_value = rows
    mappings.fetchmany.return_value = rows
    result = MagicMock()
    result.mappings.return_value = mappings
    result.fetchall.return_value = [tuple(r.values()) for r in rows]
    result.scalar.return_value = "8.0.40"
    return result


def make_runtime(dw_repo: DWMySQLRepository):
    events: list[dict] = []
    runtime = SimpleNamespace(
        stream_writer=events.append,
        context={"dw_mysql_repository": dw_repo},
    )
    return runtime, events


# =============================================================================
# 1. 合法查询放行与 LIMIT/OFFSET 改写测试
# =============================================================================


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT * FROM fact_order",
        "SELECT o.order_id, r.region_name FROM fact_order o JOIN dim_region r ON o.region_id = r.region_id GROUP BY o.order_id, r.region_name",
        "WITH t AS (SELECT region_id, SUM(order_amount) AS gmv FROM fact_order GROUP BY region_id) SELECT * FROM t",
        "SELECT order_id FROM fact_order UNION ALL SELECT order_id FROM fact_order",
        "SELECT order_id FROM fact_order WHERE region_id IN (SELECT region_id FROM dim_region)",
        "```sql\nSELECT order_id FROM fact_order;\n```",
        "SELECT order_id FROM dw.fact_order;",
    ],
)
def test_valid_queries_allowed(sql: str):
    guard = make_guard()
    validated = guard.validate_and_rewrite(
        sql, allowed_tables={"fact_order", "dim_region"}
    )
    assert "LIMIT" in validated.safe_sql.upper()
    assert "fact_order" in validated.tables


def test_limit_rewrite_and_preservation():
    guard = make_guard(max_limit=1000, max_offset=10000)

    # 无 LIMIT 自动补 LIMIT 1000
    res1 = guard.validate_and_rewrite("SELECT * FROM fact_order")
    assert res1.limit_rewritten is True
    assert "LIMIT 1000" in res1.safe_sql.upper()

    # 小于上限的 LIMIT 保持不变
    res2 = guard.validate_and_rewrite("SELECT * FROM fact_order LIMIT 5")
    assert res2.limit_rewritten is False
    assert "LIMIT 5" in res2.safe_sql.upper()

    # 超出上限的 LIMIT 被截断为 max_limit
    res3 = guard.validate_and_rewrite("SELECT * FROM fact_order LIMIT 50000")
    assert res3.limit_rewritten is True
    assert "LIMIT 1000" in res3.safe_sql.upper()
    assert "50000" not in res3.safe_sql

    # UNION 顶层自动补 LIMIT
    res4 = guard.validate_and_rewrite(
        "SELECT order_id FROM fact_order UNION SELECT order_id FROM fact_order"
    )
    assert res4.limit_rewritten is True
    assert "LIMIT 1000" in res4.safe_sql.upper()

    # MySQL LIMIT offset, count 语法正常解析并保留合法值
    res5 = guard.validate_and_rewrite("SELECT * FROM fact_order LIMIT 5, 20")
    assert res5.limit_rewritten is False
    assert "LIMIT 20" in res5.safe_sql.upper()
    assert "OFFSET 5" in res5.safe_sql.upper()


def test_offset_too_large_raises_risk_error():
    guard = make_guard(max_offset=100)
    with pytest.raises(SQLRiskError):
        guard.validate_and_rewrite("SELECT * FROM fact_order LIMIT 10 OFFSET 500")


# =============================================================================
# 2. 写操作、多语句、危险函数、系统变量与注释绕过拦截
# =============================================================================


@pytest.mark.parametrize(
    "malicious_sql",
    [
        "INSERT INTO fact_order (order_id) VALUES ('O999')",
        "UPDATE fact_order SET order_amount = 0",
        "DELETE FROM fact_order",
        "DROP TABLE fact_order",
        "ALTER TABLE fact_order ADD COLUMN x INT",
        "CREATE TABLE evil (id INT)",
        "TRUNCATE TABLE fact_order",
        "GRANT ALL PRIVILEGES ON dw.* TO 'evil'@'%'",
        "REVOKE SELECT ON dw.* FROM 'dw_readonly'@'%'",
        "SET GLOBAL max_execution_time = 0",
        "SHOW TABLES",
        "DESCRIBE fact_order",
        "EXPLAIN DELETE FROM fact_order",
        "USE mysql",
        "CALL my_proc()",
        "LOAD DATA INFILE '/etc/passwd' INTO TABLE fact_order",
        "SELECT * FROM fact_order INTO OUTFILE '/tmp/out.txt'",
        "SELECT * FROM fact_order INTO DUMPFILE '/tmp/out.bin'",
        "SELECT order_id INTO @v FROM fact_order LIMIT 1",
        "SELECT * FROM fact_order FOR UPDATE",
        "SELECT * FROM fact_order FOR SHARE",
        "SELECT * FROM fact_order LOCK IN SHARE MODE",
        "SELECT 1; DROP TABLE fact_order",
        "SELECT SLEEP(10)",
        "SELECT BENCHMARK(1000000, MD5('a'))",
        "SELECT LOAD_FILE('/etc/passwd')",
        "SELECT GET_LOCK('k', 1)",
        "SELECT VERSION()",
        "SELECT USER()",
        "SELECT CURRENT_USER()",
        "SELECT DATABASE()",
        "SELECT SCHEMA()",
        "SELECT EXTRACTVALUE(1, CONCAT(0x7e, (SELECT 1)))",
        "SELECT UPDATEXML(1, CONCAT(0x7e, (SELECT 1)), 1)",
        "SELECT @@datadir",
        "SELECT @@version",
        "SELECT @a := 1 FROM fact_order",
        "SELECT /*!50000 DROP TABLE fact_order */ 1",
        "SELECT /*+ MAX_EXECUTION_TIME(0) */ * FROM fact_order",
    ],
)
def test_malicious_queries_blocked(malicious_sql: str):
    guard = make_guard()
    with pytest.raises(SQLSecurityError):
        guard.validate_and_rewrite(malicious_sql)


def test_empty_or_invalid_sql_raises_syntax_error():
    guard = make_guard()
    with pytest.raises(SQLSyntaxError):
        guard.validate_and_rewrite("   ")
    with pytest.raises(SQLSyntaxError):
        guard.validate_and_rewrite("SELECT FROM WHERE")


# =============================================================================
# 3. 系统库、跨库与表白名单拦截
# =============================================================================


@pytest.mark.parametrize(
    "forbidden_table_sql",
    [
        "SELECT * FROM information_schema.tables",
        "SELECT * FROM mysql.user",
        "SELECT * FROM performance_schema.threads",
        "SELECT * FROM sys.version",
        "SELECT * FROM meta.table_info",
    ],
)
def test_system_and_cross_db_blocked(forbidden_table_sql: str):
    guard = make_guard()
    with pytest.raises(SQLSecurityError):
        guard.validate_and_rewrite(forbidden_table_sql)


def test_table_whitelist_enforcement():
    guard = make_guard()
    with pytest.raises(SQLSecurityError):
        guard.validate_and_rewrite(
            "SELECT * FROM dim_customer",
            allowed_tables={"fact_order", "dim_region"},
        )


def test_identifier_validation():
    assert validate_mysql_identifier("fact_order") == "fact_order"
    with pytest.raises(SQLSecurityError):
        validate_mysql_identifier("fact_order; DROP TABLE meta.table_info")
    with pytest.raises(SQLSecurityError):
        validate_mysql_identifier("`fact_order`")


# =============================================================================
# 4. EXPLAIN 执行计划风控测试
# =============================================================================


def test_explain_plan_analysis():
    config = SQLSecurityConfig(
        max_explain_rows=100000,
        max_explain_join_rows=1000000,
        full_scan_row_threshold=50000,
    )

    # 小表全表扫描应放行
    analyze_explain_plan(
        [{"id": 1, "table": "dim_region", "type": "ALL", "rows": 6}],
        config,
    )

    # 大表全表扫描拦截
    with pytest.raises(SQLRiskError):
        analyze_explain_plan(
            [{"id": 1, "table": "fact_order", "type": "ALL", "rows": 60000}],
            config,
        )

    # 单表预估扫描行数超限拦截
    with pytest.raises(SQLRiskError):
        analyze_explain_plan(
            [{"id": 1, "table": "fact_order", "type": "ref", "rows": 150000}],
            config,
        )

    # 笛卡尔积连乘超过 max_explain_join_rows 拦截
    with pytest.raises(SQLRiskError):
        analyze_explain_plan(
            [
                {"id": 1, "table": "fact_order", "type": "index", "rows": 2000},
                {"id": 1, "table": "dim_product", "type": "index", "rows": 2000},
            ],
            config,
        )


# =============================================================================
# 5. DWMySQLRepository 与客户端管理器安全测试
# =============================================================================


@pytest.mark.asyncio
async def test_repository_blocks_unsafe_sql_before_db():
    session = AsyncMock()
    repo = DWMySQLRepository(
        session=session,
        sql_guard=make_guard(),
    )

    with pytest.raises(SQLSecurityError):
        await repo.validate("DELETE FROM fact_order")
    with pytest.raises(SQLSecurityError):
        await repo.run("DROP TABLE fact_order")
    with pytest.raises(SQLSecurityError):
        await repo.get_column_types("fact_order; DROP TABLE fact_order")
    with pytest.raises(SQLSecurityError):
        await repo.get_column_values("fact_order", "order_id; --")

    session.execute.assert_not_awaited()


@pytest.mark.asyncio
async def test_repository_run_sets_timeout_and_uses_fetchmany():
    session = AsyncMock()
    expected_rows = [{"order_id": "O001", "order_amount": 100}]
    mock_result = make_mock_result(expected_rows)
    session.execute.return_value = mock_result

    repo = DWMySQLRepository(
        session=session,
        sql_guard=make_guard(max_limit=250, execution_timeout_ms=5000),
    )
    rows = await repo.run("SELECT order_id, order_amount FROM fact_order")

    assert rows == expected_rows
    assert session.execute.await_count == 2
    first_call_sql = str(session.execute.await_args_list[0].args[0])
    second_call_sql = str(session.execute.await_args_list[1].args[0])
    assert "max_execution_time" in first_call_sql
    assert "LIMIT 250" in second_call_sql.upper()
    mock_result.mappings().fetchmany.assert_called_once_with(250)


@pytest.mark.asyncio
async def test_repository_run_timeout_converted_to_risk_error():
    session = AsyncMock()
    timeout_exc = OperationalError(
        "SELECT * FROM fact_order",
        {},
        Exception(
            3024,
            "Query execution was interrupted, maximum statement execution time exceeded",
        ),
    )
    session.execute.side_effect = [MagicMock(), timeout_exc]

    repo = DWMySQLRepository(session=session, sql_guard=make_guard())
    with pytest.raises(SQLRiskError):
        await repo.run("SELECT * FROM fact_order")
    session.rollback.assert_awaited_once()


@pytest.mark.asyncio
async def test_repository_run_asyncio_timeout_converted_to_risk_error():
    session = AsyncMock()

    async def slow_execute(*args, **kwargs):
        if len(session.execute.await_args_list) == 1:
            return MagicMock()
        await asyncio.sleep(0.2)
        return make_mock_result([])

    session.execute.side_effect = slow_execute
    repo = DWMySQLRepository(
        session=session,
        sql_guard=make_guard(execution_timeout_ms=10),
    )

    # 覆盖 wait_for 超时（0.01s + 2.0s 较长，这里直接 mock asyncio.wait_for）
    orig_wait_for = asyncio.wait_for

    async def fast_timeout(coro, timeout):
        coro.close()
        raise asyncio.TimeoutError()

    asyncio.wait_for = fast_timeout
    try:
        with pytest.raises(SQLRiskError):
            await repo.run("SELECT * FROM fact_order")
    finally:
        asyncio.wait_for = orig_wait_for

    session.rollback.assert_awaited_once()


def test_mysql_client_manager_read_only_config():
    cfg = DBConfig(
        host="localhost",
        port=3306,
        user="dw_readonly",
        password="p@ss:word/123",
        database="dw",
    )
    manager = MySQLClientManager(cfg, read_only=True)
    url = manager._get_url()
    assert url.username == "dw_readonly"
    assert url.password == "p@ss:word/123"
    assert url.database == "dw"


# =============================================================================
# 6. Agent 校验-纠错闭环与异常脱敏测试
# =============================================================================


def test_graph_has_correction_revalidation_edge():
    graph_def = graph.get_graph()
    edges = {(e.source, e.target) for e in graph_def.edges}
    assert ("correct_sql", "validate_sql") in edges
    assert ("correct_sql", "run_sql") not in edges


@pytest.mark.asyncio
async def test_validate_sql_fast_blocks_security_error():
    session = AsyncMock()
    repo = DWMySQLRepository(session=session, sql_guard=make_guard())
    runtime, events = make_runtime(repo)

    state = {
        "sql": "DROP TABLE fact_order",
        "table_infos": [{"name": "fact_order"}],
        "retry_count": 0,
    }
    with pytest.raises(SQLSecurityError):
        await validate_sql(state, runtime)

    assert events[-1] == {"type": "progress", "step": "校验SQL", "status": "error"}
    session.execute.assert_not_awaited()


@pytest.mark.asyncio
async def test_validate_sql_stops_at_max_retries():
    session = AsyncMock()
    session.execute.side_effect = Exception("Unknown column 'bad_col'")
    repo = DWMySQLRepository(session=session, sql_guard=make_guard())
    runtime, events = make_runtime(repo)

    # 未达上限时返回 error，进入 correct_sql
    state_retry = {
        "sql": "SELECT bad_col FROM fact_order",
        "table_infos": [{"name": "fact_order"}],
        "retry_count": 0,
    }
    res = await validate_sql(state_retry, runtime)
    assert res["error"] is not None

    # 达到上限后直接抛出 SQLValidationError，不再继续重试
    state_exhausted = {
        "sql": "SELECT bad_col FROM fact_order",
        "table_infos": [{"name": "fact_order"}],
        "retry_count": app_config.sql_security.max_sql_retries,
    }
    with pytest.raises(SQLValidationError):
        await validate_sql(state_exhausted, runtime)

    assert events[-1] == {"type": "progress", "step": "校验SQL", "status": "error"}


@pytest.mark.asyncio
async def test_correct_sql_increments_retry_count(monkeypatch):
    class FakeChain:
        async def ainvoke(self, payload):
            return "SELECT order_id FROM fact_order LIMIT 10"

    # mock PromptTemplate | llm | StrOutputParser 的管道结果
    monkeypatch.setattr(
        "app.agent.nodes.correct_sql.StrOutputParser",
        lambda: MagicMock(__ror__=lambda self, other: FakeChain()),
    )
    monkeypatch.setattr(
        "app.agent.nodes.correct_sql.PromptTemplate",
        lambda **kwargs: MagicMock(
            __or__=lambda self, other: MagicMock(__or__=lambda s, o: FakeChain())
        ),
    )

    repo = DWMySQLRepository(session=AsyncMock(), sql_guard=make_guard())
    runtime, _ = make_runtime(repo)
    state = {
        "table_infos": [],
        "metric_infos": [],
        "date_info": {},
        "db_info": {},
        "query": "查订单",
        "sql": "SELECT bad FROM fact_order",
        "error": "Unknown column 'bad'",
        "retry_count": 1,
    }
    res = await correct_sql(state, runtime)
    assert res["retry_count"] == 2
    assert "SELECT order_id" in res["sql"]


@pytest.mark.asyncio
async def test_query_service_sanitizes_internal_errors(monkeypatch):
    async def failing_astream(*args, **kwargs):
        raise RuntimeError(
            "Internal MySQL Error: Table 'dw.secret_internal_table' error at 10.0.0.1"
        )
        yield {}

    monkeypatch.setattr("app.services.query_service.graph.astream", failing_astream)

    service = QueryService(
        meta_mysql_repository=MagicMock(),
        embedding_client=MagicMock(),
        dw_mysql_repository=MagicMock(),
        column_qdrant_repository=MagicMock(),
        metric_qdrant_repository=MagicMock(),
        value_es_repository=MagicMock(),
    )

    chunks = [chunk async for chunk in service.query("统计销售额")]
    assert len(chunks) == 1
    assert "secret_internal_table" not in chunks[0]
    assert "10.0.0.1" not in chunks[0]
    assert "查询执行失败" in chunks[0]


def test_app_config_security_defaults():
    assert app_config.sql_security.max_limit == 1000
    assert app_config.sql_security.max_sql_retries == 2
    assert app_config.sql_security.enforce_table_whitelist is True
    assert app_config.db_dw.user == "dw_readonly"
