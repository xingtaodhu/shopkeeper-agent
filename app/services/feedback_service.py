"""
用户反馈服务

记录前端提交的 👍/👎 评分与点踩原因：
- 始终写入结构化日志（用于后续 Bad Case 分析）
- 启用 Langfuse 时同步上报 Trace Score（任何异常静默降级）
"""

from app.api.schemas.query_schema import FeedbackSchema
from app.core.context import thread_id_ctx_var, trace_id_ctx_var
from app.core.log import logger
from app.core.observability import ObservabilitySink, get_default_observability_sink


class FeedbackService:
    """封装用户反馈记录与 Langfuse Score 上报逻辑"""

    def __init__(self, observability_sink: ObservabilitySink | None = None) -> None:
        self.observability_sink = observability_sink or get_default_observability_sink()

    async def submit(self, payload: FeedbackSchema) -> dict[str, str]:
        trace_token = trace_id_ctx_var.set(payload.trace_id)
        thread_token = thread_id_ctx_var.set(payload.thread_id or "-")
        try:
            logger.info(
                f"收到用户反馈: score={payload.score}, comment={payload.comment or ''}"
            )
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
