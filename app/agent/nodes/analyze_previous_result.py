"""
基于上轮结果的纯解读快路径节点

当多轮追问属于“算占比/总结趋势/汇报文案”且无需重查数仓时，
直接基于 previous_result_rows 与 previous_sql 流式回答，不触发召回或 SQL 执行。
"""

import json

from langchain_core.prompts import PromptTemplate
from langgraph.runtime import Runtime

from app.agent.context import (
    DataAgentContext,
    get_llm_gateway,
    get_request_deadline,
)
from app.agent.llm_gateway import LLMAuthError, LLMGatewayError
from app.agent.state import DataAgentState
from app.core.log import logger
from app.prompt.prompt_loader import load_prompt


async def analyze_previous_result(
    state: DataAgentState, runtime: Runtime[DataAgentContext]
):
    """基于上一轮结果集流式生成二次解读与计算结论"""

    step = "结果二次解读"
    writer = runtime.stream_writer
    writer({"type": "progress", "step": step, "status": "running"})

    try:
        query = state.get("original_query") or state["query"]
        previous_sql = state.get("previous_sql") or "无"
        previous_rows = (state.get("previous_result_rows") or [])[:50]

        prompt = PromptTemplate(
            template=load_prompt("analyze_previous_result"),
            input_variables=["query", "previous_sql", "previous_result_rows"],
        )
        prompt_text = prompt.format(
            query=query,
            previous_sql=previous_sql,
            previous_result_rows=json.dumps(
                previous_rows, ensure_ascii=False, default=str
            ),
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
        except LLMAuthError:
            raise
        except LLMGatewayError as exc:
            logger.warning(f"结果二次解读失败，返回友好提示: {exc.detail}")
            fallback = "暂时无法完成对上一轮结果的深度解读，请参考上方结果表格或重试。"
            chunks = [fallback]

        full_text = "".join(chunks).strip() or "当前暂无可分析的上一轮数据。"
        writer({"type": "progress", "step": step, "status": "success"})
        writer({"type": "summary_done", "summary": full_text})
        writer(
            {
                "type": "answer",
                "message": full_text,
                "suggestions": state.get("suggestions")
                or ["按月拆一下看看趋势", "换个大区对比看看"],
            }
        )
        return {"direct_response": full_text, "summary_text": full_text}
    except Exception as e:
        logger.error(f"{step} failed: {e}")
        writer({"type": "progress", "step": step, "status": "error"})
        raise
