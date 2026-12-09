"""
直接回复与礼貌拒答节点

处理不需要进入 SQL 生成链路的两类终点分支：
- handle_answer: 问候或能力咨询，下发 SSE answer 事件
- handle_reject: 领域外闲聊、越界写操作、数据缺失或澄清耗尽，下发 SSE reject 事件
"""

from langgraph.runtime import Runtime

from app.agent.context import DataAgentContext
from app.agent.state import DataAgentState
from app.core.log import logger


async def handle_answer(state: DataAgentState, runtime: Runtime[DataAgentContext]):
    """输出能力引导或问候回复"""

    step = "能力引导"
    writer = runtime.stream_writer
    writer({"type": "progress", "step": step, "status": "running"})

    message = state.get("direct_response") or (
        "您好！我是电商问数助手，支持查询订单、商品、地区与客户维度的销售额、销量等数据。"
    )
    suggestions = state.get("suggestions") or [
        "统计华北地区的销售总额",
        "查询各商品品类的销量和销售额",
    ]
    logger.info("意图路由直接回复能力引导")
    writer({"type": "progress", "step": step, "status": "success"})
    writer({"type": "answer", "message": message, "suggestions": suggestions})
    return {"direct_response": message, "suggestions": suggestions}


async def handle_reject(state: DataAgentState, runtime: Runtime[DataAgentContext]):
    """输出礼貌拒答与替代建议"""

    step = "礼貌拒答"
    writer = runtime.stream_writer
    writer({"type": "progress", "step": step, "status": "running"})

    reason = state.get("intent_reason") or "out_of_scope"
    message = (
        state.get("direct_response") or "抱歉，该问题暂不支持或超出当前数仓数据范围。"
    )
    suggestions = state.get("suggestions") or [
        "统计华北地区的销售总额",
        "查询各商品品类的销量和销售额",
    ]
    logger.info(f"触发礼貌拒答: reason={reason}")
    writer({"type": "progress", "step": step, "status": "success"})
    writer(
        {
            "type": "reject",
            "reason": reason,
            "message": message,
            "suggestions": suggestions,
        }
    )
    return {
        "intent_reason": reason,
        "direct_response": message,
        "suggestions": suggestions,
    }
