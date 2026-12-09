"""
问数查询接口路由

负责定义前端访问的 `/api/query`、`/api/query/{request_id}/cancel` 与 `/api/feedback` 接口，
并在 `/api/query` 入口实施 `X-User-Id` 读取与同 `thread_id` 并发互斥保护（409 Conflict）。
"""

import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, Header, HTTPException, Request
from starlette.responses import StreamingResponse

from app.api.dependencies import get_feedback_service, get_query_service
from app.api.schemas.query_schema import FeedbackSchema, QuerySchema
from app.core.cancellation import cancellation_registry
from app.core.context import request_id_ctx_var
from app.services.conversation_service import thread_execution_guard
from app.services.feedback_service import FeedbackService
from app.services.query_service import QueryService

query_router = APIRouter()


@query_router.post("/api/query")
async def query_handler(
    request: Request,
    query: QuerySchema,
    query_service: Annotated[QueryService, Depends(get_query_service)],
    x_user_id: Annotated[str | None, Header(alias="X-User-Id")] = None,
):
    """接收用户自然语言问题，并流式返回 LangGraph 工作流输出"""

    request_id = request_id_ctx_var.get()
    user_id = (x_user_id or "").strip()[:64] or "anonymous"
    active_thread_id = query.thread_id or str(uuid.uuid4())

    if not thread_execution_guard.try_acquire(active_thread_id):
        raise HTTPException(
            status_code=409,
            detail="当前会话上一轮查询尚未完成，请等待结束或先停止后再继续提问",
        )

    conv_repo = getattr(query_service, "conversation_repository", None)
    if conv_repo is not None:
        try:
            existing_conv = await conv_repo.get_conversation(active_thread_id)
            if existing_conv is not None and existing_conv["user_id"] != user_id:
                thread_execution_guard.release(active_thread_id)
                raise HTTPException(status_code=403, detail="无权访问该会话")
            if await conv_repo.has_running_turn(active_thread_id):
                thread_execution_guard.release(active_thread_id)
                raise HTTPException(
                    status_code=409,
                    detail="当前会话上一轮查询尚未完成，请等待结束或先停止后再继续提问",
                )
        except HTTPException:
            raise
        except Exception:
            pass

    return StreamingResponse(
        query_service.query(
            query.query,
            thread_id=active_thread_id,
            is_clarification_reply=query.is_clarification_reply,
            request_id=request_id,
            request=request,
            user_id=user_id,
            release_thread_guard=True,
        ),
        media_type="text/event-stream",
    )


@query_router.post("/api/query/{request_id}/cancel")
async def cancel_query_handler(request_id: str):
    """显式取消正在执行的问数请求"""
    cancelled = cancellation_registry.cancel(request_id)
    return {
        "status": "cancelling" if cancelled else "not_found",
        "request_id": request_id,
    }


@query_router.post("/api/feedback")
async def feedback_handler(
    payload: FeedbackSchema,
    feedback_service: Annotated[FeedbackService, Depends(get_feedback_service)],
):
    """接收用户对回答结果的 👍/👎 反馈，并写入结构化日志、会话库与 Langfuse Score"""
    return await feedback_service.submit(payload)
