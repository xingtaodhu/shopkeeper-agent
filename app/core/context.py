"""
请求与追踪上下文

保存并传递异步协程间的请求与链路上下文变量，以及日志脱敏辅助函数。
"""

from contextvars import ContextVar
from typing import Any

request_id_ctx_var: ContextVar[str] = ContextVar("request_id", default="-")
trace_id_ctx_var: ContextVar[str] = ContextVar("trace_id", default="-")
thread_id_ctx_var: ContextVar[str] = ContextVar("thread_id", default="-")
node_ctx_var: ContextVar[str] = ContextVar("node", default="-")
user_id_ctx_var: ContextVar[str] = ContextVar("user_id", default="-")
active_prompt_ctx_var: ContextVar[Any] = ContextVar("active_prompt", default=None)


def truncate_text(text: Any, max_length: int = 1000) -> str:
    """按配置长度截断超长文本，避免 Prompt 或错误堆栈刷屏"""
    value = str(text)
    if max_length > 0 and len(value) > max_length:
        return f"{value[:max_length]}...[truncated {len(value) - max_length} chars]"
    return value


def summarize_sql_result(result: Any) -> str:
    """脱敏摘要 SQL 执行结果：仅记录行数与列名，不输出明文业务行"""
    if isinstance(result, list):
        row_count = len(result)
        columns: list[str] = []
        if row_count > 0 and isinstance(result[0], dict):
            columns = list(result[0].keys())
        return f"row_count={row_count}, col_count={len(columns)}, columns={columns}"
    if isinstance(result, dict):
        columns = list(result.keys())
        return f"row_count=1, col_count={len(columns)}, columns={columns}"
    return f"result_type={type(result).__name__}"
