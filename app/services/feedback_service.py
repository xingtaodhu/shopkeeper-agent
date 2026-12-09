"""
用户反馈服务

记录前端提交的 👍/👎 评分与点踩原因：
- 始终写入结构化日志（用于后续 Bad Case 分析）
- 同步落库到 conversation_turns.feedback_score / feedback_comment（异常隔离）
- 启用 Langfuse 时同步上报 Trace Score（任何异常静默降级）
"""

from app.api.schemas.query_schema import FeedbackSchema
from app.core.context import thread_id_ctx_var, trace_id_ctx_var
from app.core.log import logger
from app.core.observability import ObservabilitySink, get_default_observability_sink
from app.repositories.mysql.meta.conversation_repository import (
    ConversationRepositoryProtocol,
)


class FeedbackService:
    """封装用户反馈记录、持久化与 Langfuse Score 上报逻辑"""

    def __init__(
        self,
        observability_sink: ObservabilitySink | None = None,
        conversation_repository: ConversationRepositoryProtocol | None = None,
    ) -> None:
        self.observability_sink = observability_sink or get_default_observability_sink()
        self.conversation_repository = conversation_repository

    async def submit(self, payload: FeedbackSchema) -> dict[str, str]:
        trace_token = trace_id_ctx_var.set(payload.trace_id)
        thread_token = thread_id_ctx_var.set(payload.thread_id or "-")
        try:
            logger.info(
                f"收到用户反馈: score={payload.score}, comment={payload.comment or ''}"
            )
            if self.conversation_repository is not None:
                try:
                    await self.conversation_repository.update_turn_feedback(
                        payload.trace_id,
                        score=int(payload.score),
                        comment=payload.comment,
                    )
                except Exception as exc:
                    logger.warning(f"持久化反馈到会话轮次失败，已降级: {exc}")
            try:
                await self.observability_sink.record_score(
                    trace_id=payload.trace_id,
                    name="user_feedback",
                    value=float(payload.score),
                    comment=payload.comment,
                )
            except Exception as exc:
                logger.warning(f"上报反馈 Score 失败，已静默降级: {exc}")
            return {"status": "ok"}
        finally:
            thread_id_ctx_var.reset(thread_token)
            trace_id_ctx_var.reset(trace_token)
