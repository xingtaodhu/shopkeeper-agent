"""
多轮会话管理与并发互斥保护服务

提供：
1. ThreadExecutionGuard：同一 thread_id 在上一轮尚未结束或未取消前拒绝并发写入（409 Conflict）
2. ConversationService：基于 X-User-Id 的历史会话列表、轮次明细、重命名与删除（联动清理 checkpointer）
"""

from __future__ import annotations

from typing import Any

from app.repositories.mysql.meta.conversation_repository import (
    ConversationRepositoryProtocol,
)


class ThreadExecutionGuard:
    """进程内会话级并发互斥保护"""

    def __init__(self) -> None:
        self._active_threads: set[str] = set()

    def try_acquire(self, thread_id: str) -> bool:
        if thread_id in self._active_threads:
            return False
        self._active_threads.add(thread_id)
        return True

    def release(self, thread_id: str) -> None:
        self._active_threads.discard(thread_id)

    def is_active(self, thread_id: str) -> bool:
        return thread_id in self._active_threads


thread_execution_guard = ThreadExecutionGuard()


class ConversationService:
    """会话管理业务逻辑"""

    def __init__(
        self,
        repository: ConversationRepositoryProtocol,
        checkpointer: Any = None,
    ) -> None:
        self.repository = repository
        self.checkpointer = checkpointer

    async def list_conversations(
        self, user_id: str, *, limit: int = 50, offset: int = 0
    ) -> list[dict[str, Any]]:
        return await self.repository.list_conversations(
            user_id, limit=limit, offset=offset
        )

    async def get_turns(
        self, thread_id: str, user_id: str
    ) -> list[dict[str, Any]] | None:
        conv = await self.repository.get_conversation(thread_id, user_id=user_id)
        if conv is None:
            return None
        return await self.repository.list_turns(thread_id, user_id=user_id)

    async def rename_conversation(
        self, thread_id: str, user_id: str, title: str
    ) -> dict[str, Any] | None:
        return await self.repository.rename_conversation(thread_id, user_id, title)

    async def delete_conversation(self, thread_id: str, user_id: str) -> bool:
        deleted = await self.repository.delete_conversation(thread_id, user_id)
        if deleted and self.checkpointer is not None:
            adelete = getattr(self.checkpointer, "adelete_thread", None)
            if callable(adelete):
                try:
                    await adelete(thread_id)
                except Exception:
                    pass
        return deleted
