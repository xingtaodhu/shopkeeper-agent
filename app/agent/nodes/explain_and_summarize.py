"""
轻量流式业务结论总结节点

严格输入隔离：仅向模型传入 AST 确定性 LogicCard、预警与结果前 20 行，
流式推送 summary_delta / summary_done。若总结阶段模型超时或异常则静默降级，
确保确定性口径卡片、预警条与结果表格完整展示。
"""

import json

from langchain_core.prompts import PromptTemplate
from langgraph.runtime import Runtime

from app.agent.context import (
    DataAgentContext,
    get_llm_gateway,
    get_request_deadline,
    record_degraded_node,
)
from app.agent.state import DataAgentState
from app.core.log import logger
from app.prompt.prompt_loader import load_prompt


async def explain_and_summarize(
    state: DataAgentState, runtime: Runtime[DataAgentContext]
):
    """流式生成基于 AST 口径事实与结果前 20 行的业务结论摘要"""

    step = "生成业务结论"
    writer = runtime.stream_writer
    writer({"type": "progress", "step": step, "status": "running"})

    rows = state.get("sql_result") or []
    logic_card = state.get("logic_card") or {}
    warnings = state.get("warnings") or []

    if not rows:
        empty_summary = "当前条件下未查询到匹配记录，建议检查筛选条件或时间范围。"
        writer({"type": "progress", "step": step, "status": "success"})
        writer({"type": "summary_done", "summary": empty_summary})
        return {"summary_text": empty_summary}

    prompt = PromptTemplate(
        template=load_prompt("explain_and_summarize"),
        input_variables=["logic_card", "warnings", "row_count", "rows_preview"],
    )
    prompt_text = prompt.format(
        logic_card=json.dumps(logic_card, ensure_ascii=False, default=str),
        warnings=json.dumps(warnings, ensure_ascii=False, default=str),
        row_count=len(rows),
        rows_preview=json.dumps(rows[:20], ensure_ascii=False, default=str),
    )

    gateway = get_llm_gateway(runtime)
    deadline = get_request_deadline(runtime)
    chunks: list[str] = []
    try:
        async for delta in gateway.stream_text_invoke(
            prompt_text,
            tier="fast",
            deadline=deadline,
            stream_writer=writer,
        ):
            chunks.append(delta)
            writer({"type": "summary_delta", "delta": delta})
        full_text = "".join(chunks).strip()
        writer({"type": "progress", "step": step, "status": "success"})
        writer({"type": "summary_done", "summary": full_text})
        return {"summary_text": full_text}
    except Exception as exc:
        # 总结节点允许静默降级：不阻断核心口径卡片、预警条与表格展示
        logger.warning(f"流式业务结论总结降级跳过: {exc}")
        record_degraded_node(runtime, "explain_and_summarize")
        writer({"type": "progress", "step": step, "status": "success"})
        return {"summary_text": ""}
