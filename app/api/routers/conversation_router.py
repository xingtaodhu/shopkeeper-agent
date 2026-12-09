"""
历史会话管理接口路由

提供基于 X-User-Id 轻量用户隔离的会话列表、轮次明细恢复、重命名与删除接口。
"""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field

from app.api.dependencies import get_conversation_service, resolve_user_id
from app.services.conversation_service import ConversationService

conversation_router = APIRouter(prefix="/api/conversations", tags=["conversations"])


class RenameConversationSchema(BaseModel):
    title: str = Field(min_length=1, max_length=120)


@conversation_router.get("")
async def list_conversations_handler(
    conversation_service: Annotated[
        ConversationService, Depends(get_conversation_service)
    ],
    user_id: Annotated[str, Depends(resolve_user_id)],
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
):
    """获取当前用户的历史会话列表（按更新时间倒序）"""
    items = await conversation_service.list_conversations(
        user_id, limit=limit, offset=offset
    )
    return {"items": items, "user_id": user_id}


@conversation_router.get("/{thread_id}/turns")
async def list_conversation_turns_handler(
    thread_id: str,
    conversation_service: Annotated[
        ConversationService, Depends(get_conversation_service)
    ],
    user_id: Annotated[str, Depends(resolve_user_id)],
):
    """获取指定会话的完整历史轮次，用于前端刷新恢复与切换回看"""
    turns = await conversation_service.get_turns(thread_id, user_id)
    if turns is None:
        raise HTTPException(status_code=404, detail="会话不存在或无访问权限")
    return {"thread_id": thread_id, "turns": turns}


@conversation_router.patch("/{thread_id}")
async def rename_conversation_handler(
    thread_id: str,
    payload: RenameConversationSchema,
    conversation_service: Annotated[
        ConversationService, Depends(get_conversation_service)
    ],
    user_id: Annotated[str, Depends(resolve_user_id)],
):
    """重命名会话标题"""
    updated = await conversation_service.rename_conversation(
        thread_id, user_id, payload.title
    )
    if updated is None:
        raise HTTPException(status_code=404, detail="会话不存在或无访问权限")
    return updated


@conversation_router.delete("/{thread_id}")
async def delete_conversation_handler(
    thread_id: str,
    conversation_service: Annotated[
        ConversationService, Depends(get_conversation_service)
    ],
    user_id: Annotated[str, Depends(resolve_user_id)],
):
    """删除会话及其轮次记录和 LangGraph 检查点"""
    deleted = await conversation_service.delete_conversation(thread_id, user_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="会话不存在或无访问权限")
    return {"status": "deleted", "thread_id": thread_id}
