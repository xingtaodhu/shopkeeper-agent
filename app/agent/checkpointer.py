"""
LangGraph 检查点管理器

默认提供零外部依赖的 InMemorySaver；当配置 checkpointer.backend == "sqlite" 时，
使用 Python 标准库 sqlite3 持久化检查点，确保服务重启后未完成的澄清仍可恢复。
"""

from __future__ import annotations

import asyncio
import sqlite3
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

from langgraph.checkpoint.base import (
    BaseCheckpointSaver,
    ChannelVersions,
    Checkpoint,
    CheckpointMetadata,
    CheckpointTuple,
    get_checkpoint_id,
    get_checkpoint_metadata,
)
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from sqlalchemy import text

from app.conf.app_config import app_config

ALLOWED_MSGPACK_MODULES = [
    ("app.entities.column_info", "ColumnInfo"),
    ("app.entities.metric_info", "MetricInfo"),
    ("app.entities.value_info", "ValueInfo"),
]


def _build_serializer() -> JsonPlusSerializer:
    return JsonPlusSerializer(allowed_msgpack_modules=ALLOWED_MSGPACK_MODULES)


class SqliteCheckpointSaver(BaseCheckpointSaver[str]):
    """基于 Python 标准库 sqlite3 的轻量级持久化 Checkpointer"""

    def __init__(self, db_path: str | Path) -> None:
        super().__init__(serde=_build_serializer())
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self.conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock, self.conn:
            self.conn.execute(
                """
                CREATE TABLE IF NOT EXISTS checkpoints (
                    thread_id TEXT NOT NULL,
                    checkpoint_ns TEXT NOT NULL DEFAULT '',
                    checkpoint_id TEXT NOT NULL,
                    parent_checkpoint_id TEXT,
                    type TEXT,
                    checkpoint BLOB,
                    metadata_type TEXT,
                    metadata BLOB,
                    PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id)
                )
                """
            )
            self.conn.execute(
                """
                CREATE TABLE IF NOT EXISTS writes (
                    thread_id TEXT NOT NULL,
                    checkpoint_ns TEXT NOT NULL DEFAULT '',
                    checkpoint_id TEXT NOT NULL,
                    task_id TEXT NOT NULL,
                    idx INTEGER NOT NULL,
                    channel TEXT NOT NULL,
                    type TEXT,
                    value BLOB,
                    task_path TEXT NOT NULL DEFAULT '',
                    PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id, task_id, idx)
                )
                """
            )

    def close(self) -> None:
        with self._lock:
            self.conn.close()

    def get_tuple(self, config: dict[str, Any]) -> CheckpointTuple | None:
        thread_id = config["configurable"]["thread_id"]
        checkpoint_ns = config["configurable"].get("checkpoint_ns", "")
        checkpoint_id = get_checkpoint_id(config)
        with self._lock:
            if checkpoint_id:
                row = self.conn.execute(
                    "SELECT thread_id, checkpoint_ns, checkpoint_id, parent_checkpoint_id, type, checkpoint, metadata_type, metadata "
                    "FROM checkpoints WHERE thread_id = ? AND checkpoint_ns = ? AND checkpoint_id = ?",
                    (thread_id, checkpoint_ns, checkpoint_id),
                ).fetchone()
            else:
                row = self.conn.execute(
                    "SELECT thread_id, checkpoint_ns, checkpoint_id, parent_checkpoint_id, type, checkpoint, metadata_type, metadata "
                    "FROM checkpoints WHERE thread_id = ? AND checkpoint_ns = ? "
                    "ORDER BY checkpoint_id DESC LIMIT 1",
                    (thread_id, checkpoint_ns),
                ).fetchone()
            if not row:
                return None

            t_id, ns, c_id, p_id, c_type, c_blob, m_type, m_blob = row
            writes_rows = self.conn.execute(
                "SELECT task_id, channel, type, value FROM writes "
                "WHERE thread_id = ? AND checkpoint_ns = ? AND checkpoint_id = ? ORDER BY idx ASC",
                (t_id, ns, c_id),
            ).fetchall()
        pending_writes = [
            (w_task, w_chan, self.serde.loads_typed((w_type, w_val)))
            for w_task, w_chan, w_type, w_val in writes_rows
        ]
        checkpoint = self.serde.loads_typed((c_type, c_blob))
        metadata = self.serde.loads_typed((m_type or "msgpack", m_blob))
        return CheckpointTuple(
            config={
                "configurable": {
                    "thread_id": t_id,
                    "checkpoint_ns": ns,
                    "checkpoint_id": c_id,
                }
            },
            checkpoint=checkpoint,
            metadata=metadata,
            parent_config=(
                {
                    "configurable": {
                        "thread_id": t_id,
                        "checkpoint_ns": ns,
                        "checkpoint_id": p_id,
                    }
                }
                if p_id
                else None
            ),
            pending_writes=pending_writes,
        )

    def list(
        self,
        config: dict[str, Any] | None,
        *,
        filter: dict[str, Any] | None = None,
        before: dict[str, Any] | None = None,
        limit: int | None = None,
    ):
        params: list[Any] = []
        where: list[str] = []
        if config:
            where.append("thread_id = ?")
            params.append(config["configurable"]["thread_id"])
            if "checkpoint_ns" in config["configurable"]:
                where.append("checkpoint_ns = ?")
                params.append(config["configurable"]["checkpoint_ns"])
        if before:
            where.append("checkpoint_id < ?")
            params.append(before["configurable"]["checkpoint_id"])
        sql = (
            "SELECT thread_id, checkpoint_ns, checkpoint_id, parent_checkpoint_id, type, checkpoint, metadata_type, metadata "
            "FROM checkpoints"
        )
        if where:
            sql += " WHERE " + " AND ".join(where)
        sql += " ORDER BY checkpoint_id DESC"
        if limit is not None:
            sql += " LIMIT ?"
            params.append(limit)
        with self._lock:
            rows = self.conn.execute(sql, params).fetchall()
        for row in rows:
            t_id, ns, c_id, p_id, c_type, c_blob, m_type, m_blob = row
            yield CheckpointTuple(
                config={
                    "configurable": {
                        "thread_id": t_id,
                        "checkpoint_ns": ns,
                        "checkpoint_id": c_id,
                    }
                },
                checkpoint=self.serde.loads_typed((c_type, c_blob)),
                metadata=self.serde.loads_typed((m_type or "msgpack", m_blob)),
                parent_config=(
                    {
                        "configurable": {
                            "thread_id": t_id,
                            "checkpoint_ns": ns,
                            "checkpoint_id": p_id,
                        }
                    }
                    if p_id
                    else None
                ),
            )

    def put(
        self,
        config: dict[str, Any],
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> dict[str, Any]:
        thread_id = config["configurable"]["thread_id"]
        checkpoint_ns = config["configurable"].get("checkpoint_ns", "")
        parent_id = config["configurable"].get("checkpoint_id")
        c_type, c_blob = self.serde.dumps_typed(checkpoint)
        m_type, m_blob = self.serde.dumps_typed(
            get_checkpoint_metadata(config, metadata)
        )
        with self._lock, self.conn:
            self.conn.execute(
                "INSERT OR REPLACE INTO checkpoints "
                "(thread_id, checkpoint_ns, checkpoint_id, parent_checkpoint_id, type, checkpoint, metadata_type, metadata) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    thread_id,
                    checkpoint_ns,
                    checkpoint["id"],
                    parent_id,
                    c_type,
                    c_blob,
                    m_type,
                    m_blob,
                ),
            )
        return {
            "configurable": {
                "thread_id": thread_id,
                "checkpoint_ns": checkpoint_ns,
                "checkpoint_id": checkpoint["id"],
            }
        }

    def put_writes(
        self,
        config: dict[str, Any],
        writes: list[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        thread_id = config["configurable"]["thread_id"]
        checkpoint_ns = config["configurable"].get("checkpoint_ns", "")
        checkpoint_id = config["configurable"]["checkpoint_id"]
        with self._lock, self.conn:
            for idx, (channel, value) in enumerate(writes):
                v_type, v_blob = self.serde.dumps_typed(value)
                self.conn.execute(
                    "INSERT OR IGNORE INTO writes "
                    "(thread_id, checkpoint_ns, checkpoint_id, task_id, idx, channel, type, value, task_path) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        thread_id,
                        checkpoint_ns,
                        checkpoint_id,
                        task_id,
                        idx,
                        channel,
                        v_type,
                        v_blob,
                        task_path,
                    ),
                )

    def delete_thread(self, thread_id: str) -> None:
        with self._lock, self.conn:
            self.conn.execute(
                "DELETE FROM checkpoints WHERE thread_id = ?", (thread_id,)
            )
            self.conn.execute("DELETE FROM writes WHERE thread_id = ?", (thread_id,))

    async def aget_tuple(self, config: dict[str, Any]) -> CheckpointTuple | None:
        return await asyncio.to_thread(self.get_tuple, config)

    async def alist(self, config: dict[str, Any] | None, **kwargs: Any):
        items = await asyncio.to_thread(lambda: list(self.list(config, **kwargs)))
        for item in items:
            yield item

    async def aput(
        self,
        config: dict[str, Any],
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> dict[str, Any]:
        return await asyncio.to_thread(
            self.put, config, checkpoint, metadata, new_versions
        )

    async def aput_writes(
        self,
        config: dict[str, Any],
        writes: list[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        await asyncio.to_thread(self.put_writes, config, writes, task_id, task_path)

    async def adelete_thread(self, thread_id: str) -> None:
        await asyncio.to_thread(self.delete_thread, thread_id)


class MySQLCheckpointSaver(BaseCheckpointSaver[str]):
    """基于异步 SQLAlchemy / MySQL 8.0 的持久化 Checkpointer"""

    def __init__(self, session_factory: Callable[[], Any] | None = None) -> None:
        super().__init__(serde=_build_serializer())
        self._session_factory = session_factory

    def _get_session_factory(self) -> Callable[[], Any]:
        if self._session_factory is not None:
            return self._session_factory
        from app.clients.mysql_client_manager import meta_mysql_client_manager

        if meta_mysql_client_manager.session_factory is None:
            meta_mysql_client_manager.init()
        return meta_mysql_client_manager.session_factory

    def get_tuple(self, config: dict[str, Any]) -> CheckpointTuple | None:
        raise NotImplementedError("MySQLCheckpointSaver 仅支持异步调用 aget_tuple")

    def list(self, config: dict[str, Any] | None, **kwargs: Any):
        raise NotImplementedError("MySQLCheckpointSaver 仅支持异步调用 alist")

    def put(self, *args: Any, **kwargs: Any):
        raise NotImplementedError("MySQLCheckpointSaver 仅支持异步调用 aput")

    def put_writes(self, *args: Any, **kwargs: Any) -> None:
        raise NotImplementedError("MySQLCheckpointSaver 仅支持异步调用 aput_writes")

    def delete_thread(self, thread_id: str) -> None:
        raise NotImplementedError("MySQLCheckpointSaver 仅支持异步调用 adelete_thread")

    async def aget_tuple(self, config: dict[str, Any]) -> CheckpointTuple | None:
        thread_id = config["configurable"]["thread_id"]
        checkpoint_ns = config["configurable"].get("checkpoint_ns", "")
        checkpoint_id = get_checkpoint_id(config)
        factory = self._get_session_factory()
        async with factory() as session:
            if checkpoint_id:
                res = await session.execute(
                    text(
                        "SELECT thread_id, checkpoint_ns, checkpoint_id, parent_checkpoint_id, "
                        "type, checkpoint, metadata_type, metadata "
                        "FROM langgraph_checkpoints "
                        "WHERE thread_id = :t_id AND checkpoint_ns = :ns AND checkpoint_id = :c_id"
                    ),
                    {"t_id": thread_id, "ns": checkpoint_ns, "c_id": checkpoint_id},
                )
            else:
                res = await session.execute(
                    text(
                        "SELECT thread_id, checkpoint_ns, checkpoint_id, parent_checkpoint_id, "
                        "type, checkpoint, metadata_type, metadata "
                        "FROM langgraph_checkpoints "
                        "WHERE thread_id = :t_id AND checkpoint_ns = :ns "
                        "ORDER BY checkpoint_id DESC LIMIT 1"
                    ),
                    {"t_id": thread_id, "ns": checkpoint_ns},
                )
            row = res.fetchone()
            if not row:
                return None

            t_id, ns, c_id, p_id, c_type, c_blob, m_type, m_blob = row
            writes_res = await session.execute(
                text(
                    "SELECT task_id, channel, type, value FROM langgraph_checkpoint_writes "
                    "WHERE thread_id = :t_id AND checkpoint_ns = :ns AND checkpoint_id = :c_id "
                    "ORDER BY idx ASC"
                ),
                {"t_id": t_id, "ns": ns, "c_id": c_id},
            )
            writes_rows = writes_res.fetchall()

        pending_writes = [
            (w_task, w_chan, self.serde.loads_typed((w_type, bytes(w_val))))
            for w_task, w_chan, w_type, w_val in writes_rows
        ]
        checkpoint = self.serde.loads_typed((c_type, bytes(c_blob)))
        metadata = self.serde.loads_typed((m_type or "msgpack", bytes(m_blob)))
        return CheckpointTuple(
            config={
                "configurable": {
                    "thread_id": t_id,
                    "checkpoint_ns": ns,
                    "checkpoint_id": c_id,
                }
            },
            checkpoint=checkpoint,
            metadata=metadata,
            parent_config=(
                {
                    "configurable": {
                        "thread_id": t_id,
                        "checkpoint_ns": ns,
                        "checkpoint_id": p_id,
                    }
                }
                if p_id
                else None
            ),
            pending_writes=pending_writes,
        )

    async def alist(
        self,
        config: dict[str, Any] | None,
        *,
        filter: dict[str, Any] | None = None,
        before: dict[str, Any] | None = None,
        limit: int | None = None,
    ):
        params: dict[str, Any] = {}
        where: list[str] = []
        if config:
            where.append("thread_id = :t_id")
            params["t_id"] = config["configurable"]["thread_id"]
            if "checkpoint_ns" in config["configurable"]:
                where.append("checkpoint_ns = :ns")
                params["ns"] = config["configurable"]["checkpoint_ns"]
        if before:
            where.append("checkpoint_id < :before_id")
            params["before_id"] = before["configurable"]["checkpoint_id"]
        sql = (
            "SELECT thread_id, checkpoint_ns, checkpoint_id, parent_checkpoint_id, "
            "type, checkpoint, metadata_type, metadata FROM langgraph_checkpoints"
        )
        if where:
            sql += " WHERE " + " AND ".join(where)
        sql += " ORDER BY checkpoint_id DESC"
        if limit is not None:
            sql += " LIMIT :lim"
            params["lim"] = int(limit)

        factory = self._get_session_factory()
        async with factory() as session:
            rows = (await session.execute(text(sql), params)).fetchall()
            writes_by_cid: dict[str, list[tuple[str, str, Any]]] = {}
            for row in rows:
                t_id, ns, c_id = row[0], row[1], row[2]
                w_rows = (
                    await session.execute(
                        text(
                            "SELECT task_id, channel, type, value FROM langgraph_checkpoint_writes "
                            "WHERE thread_id = :t_id AND checkpoint_ns = :ns AND checkpoint_id = :c_id "
                            "ORDER BY idx ASC"
                        ),
                        {"t_id": t_id, "ns": ns, "c_id": c_id},
                    )
                ).fetchall()
                writes_by_cid[c_id] = [
                    (wt, wc, self.serde.loads_typed((wtype, bytes(wval))))
                    for wt, wc, wtype, wval in w_rows
                ]

        for row in rows:
            t_id, ns, c_id, p_id, c_type, c_blob, m_type, m_blob = row
            yield CheckpointTuple(
                config={
                    "configurable": {
                        "thread_id": t_id,
                        "checkpoint_ns": ns,
                        "checkpoint_id": c_id,
                    }
                },
                checkpoint=self.serde.loads_typed((c_type, bytes(c_blob))),
                metadata=self.serde.loads_typed((m_type or "msgpack", bytes(m_blob))),
                parent_config=(
                    {
                        "configurable": {
                            "thread_id": t_id,
                            "checkpoint_ns": ns,
                            "checkpoint_id": p_id,
                        }
                    }
                    if p_id
                    else None
                ),
                pending_writes=writes_by_cid.get(c_id, []),
            )

    async def aput(
        self,
        config: dict[str, Any],
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> dict[str, Any]:
        thread_id = config["configurable"]["thread_id"]
        checkpoint_ns = config["configurable"].get("checkpoint_ns", "")
        parent_id = config["configurable"].get("checkpoint_id")
        c_type, c_blob = self.serde.dumps_typed(checkpoint)
        m_type, m_blob = self.serde.dumps_typed(
            get_checkpoint_metadata(config, metadata)
        )
        factory = self._get_session_factory()
        async with factory() as session:
            async with session.begin():
                await session.execute(
                    text(
                        "DELETE FROM langgraph_checkpoints "
                        "WHERE thread_id = :t_id AND checkpoint_ns = :ns AND checkpoint_id = :c_id"
                    ),
                    {
                        "t_id": thread_id,
                        "ns": checkpoint_ns,
                        "c_id": checkpoint["id"],
                    },
                )
                await session.execute(
                    text(
                        "INSERT INTO langgraph_checkpoints "
                        "(thread_id, checkpoint_ns, checkpoint_id, parent_checkpoint_id, type, checkpoint, metadata_type, metadata) "
                        "VALUES (:t_id, :ns, :c_id, :p_id, :c_type, :c_blob, :m_type, :m_blob)"
                    ),
                    {
                        "t_id": thread_id,
                        "ns": checkpoint_ns,
                        "c_id": checkpoint["id"],
                        "p_id": parent_id,
                        "c_type": c_type,
                        "c_blob": c_blob,
                        "m_type": m_type,
                        "m_blob": m_blob,
                    },
                )
        return {
            "configurable": {
                "thread_id": thread_id,
                "checkpoint_ns": checkpoint_ns,
                "checkpoint_id": checkpoint["id"],
            }
        }

    async def aput_writes(
        self,
        config: dict[str, Any],
        writes: list[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        thread_id = config["configurable"]["thread_id"]
        checkpoint_ns = config["configurable"].get("checkpoint_ns", "")
        checkpoint_id = config["configurable"]["checkpoint_id"]
        factory = self._get_session_factory()
        async with factory() as session:
            async with session.begin():
                for idx, (channel, value) in enumerate(writes):
                    v_type, v_blob = self.serde.dumps_typed(value)
                    existing = (
                        await session.execute(
                            text(
                                "SELECT 1 FROM langgraph_checkpoint_writes "
                                "WHERE thread_id = :t_id AND checkpoint_ns = :ns "
                                "AND checkpoint_id = :c_id AND task_id = :task_id AND idx = :idx"
                            ),
                            {
                                "t_id": thread_id,
                                "ns": checkpoint_ns,
                                "c_id": checkpoint_id,
                                "task_id": task_id,
                                "idx": idx,
                            },
                        )
                    ).fetchone()
                    if existing:
                        continue
                    await session.execute(
                        text(
                            "INSERT INTO langgraph_checkpoint_writes "
                            "(thread_id, checkpoint_ns, checkpoint_id, task_id, idx, channel, type, value, task_path) "
                            "VALUES (:t_id, :ns, :c_id, :task_id, :idx, :channel, :v_type, :v_blob, :task_path)"
                        ),
                        {
                            "t_id": thread_id,
                            "ns": checkpoint_ns,
                            "c_id": checkpoint_id,
                            "task_id": task_id,
                            "idx": idx,
                            "channel": channel,
                            "v_type": v_type,
                            "v_blob": v_blob,
                            "task_path": task_path,
                        },
                    )

    async def adelete_thread(self, thread_id: str) -> None:
        factory = self._get_session_factory()
        async with factory() as session:
            async with session.begin():
                await session.execute(
                    text("DELETE FROM langgraph_checkpoints WHERE thread_id = :t_id"),
                    {"t_id": thread_id},
                )
                await session.execute(
                    text(
                        "DELETE FROM langgraph_checkpoint_writes WHERE thread_id = :t_id"
                    ),
                    {"t_id": thread_id},
                )


def create_checkpointer(
    backend: str | None = None,
    sqlite_path: str | Path | None = None,
) -> BaseCheckpointSaver:
    """根据配置创建 Checkpointer 实例"""
    selected = (backend or app_config.checkpointer.backend or "memory").lower()
    if selected == "mysql":
        return MySQLCheckpointSaver()
    if selected == "sqlite":
        target = sqlite_path or app_config.checkpointer.sqlite_path
        return SqliteCheckpointSaver(target)
    return InMemorySaver(serde=_build_serializer())
