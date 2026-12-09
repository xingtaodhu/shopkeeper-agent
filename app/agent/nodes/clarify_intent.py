"""
HITL 意图澄清节点

在触发澄清时通过 LangGraph interrupt() 暂停执行，将结构化澄清问题与快捷选项
透出给客户端；用户通过 Command(resume=...) 回复后，记录本轮澄清历史并更新查询语句。
"""

from langgraph.runtime import Runtime
from langgraph.types import interrupt

from app.agent.context import DataAgentContext
from app.agent.state import ClarificationTurn, DataAgentState
from app.conf.app_config import app_config
from app.core.log import logger


async def clarify_intent(state: DataAgentState, runtime: Runtime[DataAgentContext]):
    """发起澄清中断并在用户回复后合并查询上下文"""

    step = "意图澄清"
    writer = runtime.stream_writer
    max_rounds = (runtime.context or {}).get(
        "max_clarification_rounds", app_config.intent.max_clarification_rounds
    )
    current_round = state.get("clarification_round", 0) + 1
    question = (
        state.get("clarification_question") or "请补充您的具体统计口径或查询维度："
    )
    options = state.get("clarification_options") or []
    source = state.get("clarification_source") or "pre_intent"

    writer({"type": "progress", "step": step, "status": "running"})

    user_reply = interrupt(
        {
            "question": question,
            "options": options,
            "round": current_round,
            "max_rounds": max_rounds,
            "source": source,
        }
    )

    reply_text = str(user_reply).strip()
    original_query = state.get("original_query") or state["query"]
    history: list[ClarificationTurn] = list(state.get("clarification_history") or [])
    history.append({"question": question, "answer": reply_text})

    # 将原始问题与多轮澄清补充整合成完整语义，供下游重新识别或召回
    clarifications = "；".join(
        f"{turn['question']} -> {turn['answer']}" for turn in history
    )
    merged_query = f"{original_query}（补充说明：{clarifications}）"

    logger.info(f"收到第 {current_round} 轮澄清回复: {reply_text}")
    writer({"type": "progress", "step": step, "status": "success"})

    return {
        "original_query": original_query,
        "query": merged_query,
        "clarification_round": current_round,
        "clarification_history": history,
    }
