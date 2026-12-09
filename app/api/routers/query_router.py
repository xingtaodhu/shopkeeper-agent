"""
问数查询接口路由

负责定义前端访问的 `/api/query`、`/api/query/{request_id}/cancel` 与 `/api/feedback` 接口。
"""

from typing import Annotated

from fastapi import APIRouter, Depends, Request
from starlette.responses import StreamingResponse

from app.api.dependencies import get_feedback_service, get_query_service
from app.api.schemas.query_schema import FeedbackSchema, QuerySchema
from app.core.cancellation import cancellation_registry
from app.core.context import request_id_ctx_var
from app.services.feedback_service import FeedbackService
from app.services.query_service import QueryService

query_router = APIRouter()


@query_router.post("/api/query")
async def query_handler(
    request: Request,
    query: QuerySchema,
    query_service: Annotated[QueryService, Depends(get_query_service)],
):
    """接收用户自然语言问题，并流式返回 LangGraph 工作流输出"""

    request_id = request_id_ctx_var.get()
    return StreamingResponse(
        query_service.query(
            query.query,
            thread_id=query.thread_id,
            is_clarification_reply=query.is_clarification_reply,
            request_id=request_id,
            request=request,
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
    """接收用户对回答结果的 👍/👎 反馈，并写入结构化日志与 Langfuse Score"""
    return await feedback_service.submit(payload)
