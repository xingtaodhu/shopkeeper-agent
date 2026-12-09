"""
业务会话与轮次明细仓储

提供基于异步 SQLAlchemy (MySQL 8.0) 的持久化实现，以及面向本地内存模式与单元测试的
InMemoryConversationRepository 双实现，支持按 X-User-Id 隔离。
"""

from __future__ import annotations

import copy
from datetime import date, datetime, timezone
from decimal import Decimal
from typing import Any, Protocol

from sqlalchemy import delete, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.conversation import ConversationMySQL, ConversationTurnMySQL


def to_json_safe(value: Any) -> Any:
    """将 Decimal / date / datetime / bytes 等对象转为原生 JSON 可序列化类型"""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, dict):
        return {str(k): to_json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [to_json_safe(item) for item in value]
    return str(value)


def _derive_title(query: str) -> str:
    cleaned = " ".join((query or "").split()).strip()
    if not cleaned:
        return "新会话"
    return cleaned[:24] + ("…" if len(cleaned) > 24 else "")


class ConversationRepositoryProtocol(Protocol):
    """会话与轮次仓储协议"""

    async def ensure_conversation(
        self, thread_id: str, user_id: str, title_hint: str | None = None
    ) -> dict[str, Any]: ...

    async def get_conversation(
        self, thread_id: str, user_id: str | None = None
    ) -> dict[str, Any] | None: ...

    async def list_conversations(
        self, user_id: str, *, limit: int = 50, offset: int = 0
    ) -> list[dict[str, Any]]: ...

    async def rename_conversation(
        self, thread_id: str, user_id: str, title: str
    ) -> dict[str, Any] | None: ...

    async def delete_conversation(self, thread_id: str, user_id: str) -> bool: ...

    async def create_turn(
        self,
        *,
        thread_id: str,
        request_id: str,
        trace_id: str,
        user_query: str,
        status: str = "running",
    ) -> dict[str, Any]: ...

    async def update_turn(
        self, request_id: str, **fields: Any
    ) -> dict[str, Any] | None: ...

    async def list_turns(
        self, thread_id: str, user_id: str | None = None
    ) -> list[dict[str, Any]]: ...

    async def get_recent_succeeded_turns(
        self, thread_id: str, *, limit: int = 5
    ) -> list[dict[str, Any]]: ...

    async def update_turn_feedback(
        self, trace_id: str, *, score: int, comment: str | None = None
    ) -> bool: ...

    async def has_running_turn(self, thread_id: str) -> bool: ...


def _conv_to_dict(row: ConversationMySQL) -> dict[str, Any]:
    return {
        "thread_id": row.thread_id,
        "user_id": row.user_id,
        "title": row.title,
        "last_intent": row.last_intent,
        "turn_count": row.turn_count,
        "created_at": row.created_at.isoformat() if row.created_at else None,
        "updated_at": row.updated_at.isoformat() if row.updated_at else None,
    }


def _turn_to_dict(row: ConversationTurnMySQL) -> dict[str, Any]:
    return {
        "id": row.id,
        "thread_id": row.thread_id,
        "request_id": row.request_id,
        "trace_id": row.trace_id,
        "turn_index": row.turn_index,
        "user_query": row.user_query,
        "rewritten_query": row.rewritten_query,
        "intent": row.intent,
        "status": row.status,
        "final_sql": row.final_sql,
        "logic_card_json": row.logic_card_json,
        "summary_text": row.summary_text,
        "result_preview_json": row.result_preview_json,
        "steps_json": row.steps_json,
        "trace_json": row.trace_json,
        "feedback_score": row.feedback_score,
        "feedback_comment": row.feedback_comment,
        "created_at": row.created_at.isoformat() if row.created_at else None,
        "updated_at": row.updated_at.isoformat() if row.updated_at else None,
    }


class MySQLConversationRepository:
    """基于异步 SQLAlchemy Session 的 MySQL 会话仓储"""

    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def ensure_conversation(
        self, thread_id: str, user_id: str, title_hint: str | None = None
    ) -> dict[str, Any]:
        existing = await self.session.get(ConversationMySQL, thread_id)
        if existing is not None:
            return _conv_to_dict(existing)
        conv = ConversationMySQL(
            thread_id=thread_id,
            user_id=user_id or "anonymous",
            title=_derive_title(title_hint or ""),
            turn_count=0,
        )
        self.session.add(conv)
        await self.session.commit()
        await self.session.refresh(conv)
        return _conv_to_dict(conv)

    async def get_conversation(
        self, thread_id: str, user_id: str | None = None
    ) -> dict[str, Any] | None:
        stmt = select(ConversationMySQL).where(ConversationMySQL.thread_id == thread_id)
        if user_id is not None:
            stmt = stmt.where(ConversationMySQL.user_id == user_id)
        row = (await self.session.scalars(stmt)).first()
        return _conv_to_dict(row) if row else None

    async def list_conversations(
        self, user_id: str, *, limit: int = 50, offset: int = 0
    ) -> list[dict[str, Any]]:
        stmt = (
            select(ConversationMySQL)
            .where(ConversationMySQL.user_id == user_id)
            .order_by(ConversationMySQL.updated_at.desc())
            .limit(limit)
            .offset(offset)
        )
        rows = (await self.session.scalars(stmt)).all()
        return [_conv_to_dict(r) for r in rows]

    async def rename_conversation(
        self, thread_id: str, user_id: str, title: str
    ) -> dict[str, Any] | None:
        stmt = select(ConversationMySQL).where(
            ConversationMySQL.thread_id == thread_id,
            ConversationMySQL.user_id == user_id,
        )
        conv = (await self.session.scalars(stmt)).first()
        if conv is None:
            return None
        conv.title = title.strip()[:120] or conv.title
        await self.session.commit()
        await self.session.refresh(conv)
        return _conv_to_dict(conv)

    async def delete_conversation(self, thread_id: str, user_id: str) -> bool:
        conv = (
            await self.session.scalars(
                select(ConversationMySQL).where(
                    ConversationMySQL.thread_id == thread_id,
                    ConversationMySQL.user_id == user_id,
                )
            )
        ).first()
        if conv is None:
            return False
        await self.session.execute(
            delete(ConversationTurnMySQL).where(
                ConversationTurnMySQL.thread_id == thread_id
            )
        )
        await self.session.delete(conv)
        await self.session.commit()
        return True

    async def create_turn(
        self,
        *,
        thread_id: str,
        request_id: str,
        trace_id: str,
        user_query: str,
        status: str = "running",
    ) -> dict[str, Any]:
        max_idx = (
            await self.session.scalar(
                select(func.coalesce(func.max(ConversationTurnMySQL.turn_index), 0)).where(
                    ConversationTurnMySQL.thread_id == thread_id
                )
            )
            or 0
        )
        turn = ConversationTurnMySQL(
            thread_id=thread_id,
            request_id=request_id,
            trace_id=trace_id,
            turn_index=int(max_idx) + 1,
            user_query=user_query,
            status=status,
        )
        self.session.add(turn)
        await self.session.commit()
        await self.session.refresh(turn)
        return _turn_to_dict(turn)

    async def update_turn(
        self, request_id: str, **fields: Any
    ) -> dict[str, Any] | None:
        turn = (
            await self.session.scalars(
                select(ConversationTurnMySQL).where(
                    ConversationTurnMySQL.request_id == request_id
                )
            )
        ).first()
        if turn is None:
            return None
        for key, val in fields.items():
            if hasattr(turn, key):
                setattr(turn, key, to_json_safe(val))

        conv = await self.session.get(ConversationMySQL, turn.thread_id)
        if conv is not None:
            if fields.get("intent"):
                conv.last_intent = str(fields["intent"])
            if fields.get("status") in ("succeeded", "answered"):
                succeeded_cnt = (
                    await self.session.scalar(
                        select(func.count(ConversationTurnMySQL.id)).where(
                            ConversationTurnMySQL.thread_id == turn.thread_id,
                            ConversationTurnMySQL.status.in_(("succeeded", "answered")),
                        )
                    )
                    or 0
                )
                conv.turn_count = int(succeeded_cnt)
            conv.updated_at = datetime.now(timezone.utc).replace(tzinfo=None)

        await self.session.commit()
        await self.session.refresh(turn)
        return _turn_to_dict(turn)

    async def list_turns(
        self, thread_id: str, user_id: str | None = None
    ) -> list[dict[str, Any]]:
        if user_id is not None:
            conv = await self.get_conversation(thread_id, user_id=user_id)
            if conv is None:
                return []
        stmt = (
            select(ConversationTurnMySQL)
            .where(ConversationTurnMySQL.thread_id == thread_id)
            .order_by(ConversationTurnMySQL.turn_index.asc())
        )
        rows = (await self.session.scalars(stmt)).all()
        return [_turn_to_dict(r) for r in rows]

    async def get_recent_succeeded_turns(
        self, thread_id: str, *, limit: int = 5
    ) -> list[dict[str, Any]]:
        stmt = (
            select(ConversationTurnMySQL)
            .where(
                ConversationTurnMySQL.thread_id == thread_id,
                ConversationTurnMySQL.status == "succeeded",
            )
            .order_by(ConversationTurnMySQL.turn_index.desc())
            .limit(limit)
        )
        rows = list((await self.session.scalars(stmt)).all())
        rows.reverse()
        return [_turn_to_dict(r) for r in rows]

    async def update_turn_feedback(
        self, trace_id: str, *, score: int, comment: str | None = None
    ) -> bool:
        turn = (
            await self.session.scalars(
                select(ConversationTurnMySQL).where(
                    ConversationTurnMySQL.trace_id == trace_id
                )
            )
        ).first()
        if turn is None:
            return False
        turn.feedback_score = int(score)
        turn.feedback_comment = comment
        await self.session.commit()
        return True

    async def has_running_turn(self, thread_id: str) -> bool:
        cnt = (
            await self.session.scalar(
                select(func.count(ConversationTurnMySQL.id)).where(
                    ConversationTurnMySQL.thread_id == thread_id,
                    ConversationTurnMySQL.status == "running",
                )
            )
            or 0
        )
        return cnt > 0


class InMemoryConversationRepository:
    """面向本地 memory/sqlite 模式或测试的内存会话仓储"""

    def __init__(self) -> None:
        self._conversations: dict[str, dict[str, Any]] = {}
        self._turns: list[dict[str, Any]] = []
        self._next_turn_id = 1

    def clear(self) -> None:
        self._conversations.clear()
        self._turns.clear()
        self._next_turn_id = 1

    async def ensure_conversation(
        self, thread_id: str, user_id: str, title_hint: str | None = None
    ) -> dict[str, Any]:
        if thread_id in self._conversations:
            return copy.deepcopy(self._conversations[thread_id])
        now = datetime.now(timezone.utc).isoformat()
        conv = {
            "thread_id": thread_id,
            "user_id": user_id or "anonymous",
            "title": _derive_title(title_hint or ""),
            "last_intent": None,
            "turn_count": 0,
            "created_at": now,
            "updated_at": now,
        }
        self._conversations[thread_id] = conv
        return copy.deepcopy(conv)

    async def get_conversation(
        self, thread_id: str, user_id: str | None = None
    ) -> dict[str, Any] | None:
        conv = self._conversations.get(thread_id)
        if conv is None:
            return None
        if user_id is not None and conv["user_id"] != user_id:
            return None
        return copy.deepcopy(conv)

    async def list_conversations(
        self, user_id: str, *, limit: int = 50, offset: int = 0
    ) -> list[dict[str, Any]]:
        items = [
            copy.deepcopy(c)
            for c in self._conversations.values()
            if c["user_id"] == user_id
        ]
        items.sort(key=lambda x: x["updated_at"], reverse=True)
        return items[offset : offset + limit]

    async def rename_conversation(
        self, thread_id: str, user_id: str, title: str
    ) -> dict[str, Any] | None:
        conv = self._conversations.get(thread_id)
        if conv is None or conv["user_id"] != user_id:
            return None
        conv["title"] = title.strip()[:120] or conv["title"]
        conv["updated_at"] = datetime.now(timezone.utc).isoformat()
        return copy.deepcopy(conv)

    async def delete_conversation(self, thread_id: str, user_id: str) -> bool:
        conv = self._conversations.get(thread_id)
        if conv is None or conv["user_id"] != user_id:
            return False
        self._conversations.pop(thread_id, None)
        self._turns = [t for t in self._turns if t["thread_id"] != thread_id]
        return True

    async def create_turn(
        self,
        *,
        thread_id: str,
        request_id: str,
        trace_id: str,
        user_query: str,
        status: str = "running",
    ) -> dict[str, Any]:
        existing_indices = [
            t["turn_index"] for t in self._turns if t["thread_id"] == thread_id
        ]
        next_idx = max(existing_indices, default=0) + 1
        now = datetime.now(timezone.utc).isoformat()
        turn = {
            "id": self._next_turn_id,
            "thread_id": thread_id,
            "request_id": request_id,
            "trace_id": trace_id,
            "turn_index": next_idx,
            "user_query": user_query,
            "rewritten_query": None,
            "intent": None,
            "status": status,
            "final_sql": None,
            "logic_card_json": None,
            "summary_text": None,
            "result_preview_json": None,
            "steps_json": None,
            "trace_json": None,
            "feedback_score": None,
            "feedback_comment": None,
            "created_at": now,
            "updated_at": now,
        }
        self._next_turn_id += 1
        self._turns.append(turn)
        return copy.deepcopy(turn)

    async def update_turn(
        self, request_id: str, **fields: Any
    ) -> dict[str, Any] | None:
        for turn in self._turns:
            if turn["request_id"] == request_id:
                for key, val in fields.items():
                    if key in turn:
                        turn[key] = to_json_safe(val)
                turn["updated_at"] = datetime.now(timezone.utc).isoformat()

                conv = self._conversations.get(turn["thread_id"])
                if conv is not None:
                    if fields.get("intent"):
                        conv["last_intent"] = str(fields["intent"])
                    if fields.get("status") in ("succeeded", "answered"):
                        conv["turn_count"] = sum(
                            1
                            for t in self._turns
                            if t["thread_id"] == turn["thread_id"]
                            and t["status"] in ("succeeded", "answered")
                        )
                    conv["updated_at"] = datetime.now(timezone.utc).isoformat()
                return copy.deepcopy(turn)
        return None

    async def list_turns(
        self, thread_id: str, user_id: str | None = None
    ) -> list[dict[str, Any]]:
        if user_id is not None:
            conv = self._conversations.get(thread_id)
            if conv is None or conv["user_id"] != user_id:
                return []
        items = [copy.deepcopy(t) for t in self._turns if t["thread_id"] == thread_id]
        items.sort(key=lambda x: x["turn_index"])
        return items

    async def get_recent_succeeded_turns(
        self, thread_id: str, *, limit: int = 5
    ) -> list[dict[str, Any]]:
        items = [
            copy.deepcopy(t)
            for t in self._turns
            if t["thread_id"] == thread_id and t["status"] == "succeeded"
        ]
        items.sort(key=lambda x: x["turn_index"])
        return items[-limit:]

    async def update_turn_feedback(
        self, trace_id: str, *, score: int, comment: str | None = None
    ) -> bool:
        for turn in self._turns:
            if turn["trace_id"] == trace_id:
                turn["feedback_score"] = int(score)
                turn["feedback_comment"] = comment
                turn["updated_at"] = datetime.now(timezone.utc).isoformat()
                return True
        return False

    async def has_running_turn(self, thread_id: str) -> bool:
        return any(
            t["thread_id"] == thread_id and t["status"] == "running"
            for t in self._turns
        )


_in_memory_conversation_repo = InMemoryConversationRepository()


def get_in_memory_conversation_repository() -> InMemoryConversationRepository:
    return _in_memory_conversation_repo
