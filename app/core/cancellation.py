"""
请求级全链路取消注册表

维护在途问数请求的 (Task, asyncio.Event, active_dw_conn_id) 映射，
支持显式取消 API 与客户端断连探测在毫秒级中断 LangGraph 任务、LLM 请求与 MySQL 查询。
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field


@dataclass
class ActiveExecution:
    """单次在途问数请求的取消控制句柄"""

    request_id: str
    thread_id: str
    task: asyncio.Task | None = None
    cancel_event: asyncio.Event = field(default_factory=asyncio.Event)
    active_dw_conn_id: int | None = None
    cancelled: bool = False


class RequestCancellationRegistry:
    """进程内请求取消注册表"""

    def __init__(self) -> None:
        self._executions: dict[str, ActiveExecution] = {}

    def register(
        self,
        request_id: str,
        *,
        thread_id: str,
        task: asyncio.Task | None = None,
        cancel_event: asyncio.Event | None = None,
    ) -> ActiveExecution:
        execution = ActiveExecution(
            request_id=request_id,
            thread_id=thread_id,
            task=task,
            cancel_event=cancel_event or asyncio.Event(),
        )
        self._executions[request_id] = execution
        return execution

    def attach_task(self, request_id: str, task: asyncio.Task) -> None:
        execution = self._executions.get(request_id)
        if execution is not None:
            execution.task = task

    def unregister(self, request_id: str) -> None:
        self._executions.pop(request_id, None)

    def get(self, request_id: str) -> ActiveExecution | None:
        return self._executions.get(request_id)

    def set_dw_conn_id(self, request_id: str, conn_id: int | None) -> None:
        execution = self._executions.get(request_id)
        if execution is not None:
            execution.active_dw_conn_id = conn_id

    def clear_dw_conn_id(self, request_id: str) -> None:
        execution = self._executions.get(request_id)
        if execution is not None:
            execution.active_dw_conn_id = None

    def is_cancelled(self, request_id: str) -> bool:
        execution = self._executions.get(request_id)
        if execution is None:
            return False
        return execution.cancelled or execution.cancel_event.is_set()

    def cancel(self, request_id: str) -> bool:
        """触发指定请求的取消信号与 asyncio Task 中断"""
        execution = self._executions.get(request_id)
        if execution is None:
            return False
        execution.cancelled = True
        execution.cancel_event.set()
        if execution.task is not None and not execution.task.done():
            execution.task.cancel()
        return True


cancellation_registry = RequestCancellationRegistry()
