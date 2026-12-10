"""
前置意图识别与多轮上下文改写节点

在关键词抽取与三路召回之前，结合动态元数据能力摘要与最近有效历史轮次判断用户意图：
- data_query: 进入问数召回链路（含改条件/加维度自包含改写）
- analyze_previous: 直走基于上轮结果的快路径解读，不重复查数仓
- clarify: 进入 HITL 澄清中断节点
- chat_or_help: 直接友好介绍能力边界与推荐示例
- out_of_scope: 礼貌拒答（闲聊或越界写操作）
"""

import yaml
from langchain_core.prompts import PromptTemplate
from langgraph.runtime import Runtime

from app.agent.context import (
    DataAgentContext,
    get_llm_gateway,
    get_request_deadline,
    record_degraded_node,
)
from app.agent.llm_gateway import LLMAuthError, LLMSchemaError
from app.agent.schemas import IntentDecisionSchema
from app.agent.state import DataAgentState
from app.conf.app_config import app_config
from app.core.log import logger
from app.prompt.prompt_loader import load_prompt


async def recognize_intent(state: DataAgentState, runtime: Runtime[DataAgentContext]):
    """识别用户问题意图、执行多轮上下文改写并写入路由所需状态字段"""

    step = "意图识别"
    writer = runtime.stream_writer
    writer({"type": "progress", "step": step, "status": "running"})

    try:
        query = state["query"]
        original_query = state.get("original_query") or query
        clarification_history = state.get("clarification_history") or []
        clarification_round = state.get("clarification_round", 0)
        conversation_history = state.get("conversation_history") or []
        previous_result_rows = state.get("previous_result_rows")
        max_rounds = (runtime.context or {}).get(
            "max_clarification_rounds", app_config.intent.max_clarification_rounds
        )

        meta_repo = runtime.context["meta_mysql_repository"]
        capability_summary = await meta_repo.get_capability_summary()
        default_suggestions = capability_summary.get("sample_queries") or [
            "统计华北地区的销售总额",
            "查询各商品品类的销量和销售额",
        ]

        # 精简历史摘要传入提示词，不暴露过多冗长行
        history_summary = [
            {
                "turn": h.get("turn_index"),
                "query": h.get("rewritten_query") or h.get("user_query"),
                "sql": h.get("sql"),
                "row_count": h.get("row_count"),
            }
            for h in conversation_history
        ]

        prompt = PromptTemplate(
            template=load_prompt("recognize_intent"),
            input_variables=[
                "capability_summary",
                "conversation_history",
                "clarification_history",
                "query",
            ],
        )
        prompt_text = prompt.format(
            capability_summary=yaml.dump(
                capability_summary, allow_unicode=True, sort_keys=False
            ),
            conversation_history=yaml.dump(
                history_summary, allow_unicode=True, sort_keys=False
            )
            if history_summary
            else "无",
            clarification_history=yaml.dump(
                clarification_history, allow_unicode=True, sort_keys=False
            )
            if clarification_history
            else "无",
            query=query,
        )

        gateway = get_llm_gateway(runtime)
        deadline = get_request_deadline(runtime)
        try:
            decision = await gateway.structured_invoke(
                prompt_text,
                IntentDecisionSchema,
                tier="fast",
                deadline=deadline,
                stream_writer=writer,
            )
        except LLMAuthError:
            raise
        except LLMSchemaError as exc:
            logger.warning(f"意图识别结构化输出降级为默认问数: {exc.detail}")
            record_degraded_node(runtime, "recognize_intent")
            decision = IntentDecisionSchema(intent="data_query", rewritten_query=query)

        intent = decision.intent
        # 仅当上一轮确实存在可用结果集时才允许走 analyze_previous 快路径
        if intent == "analyze_previous" and previous_result_rows is None:
            intent = "data_query"

        # 超过最大澄清轮次时禁止继续澄清，转入礼貌终止
        if intent == "clarify" and clarification_round >= max_rounds:
            writer({"type": "progress", "step": step, "status": "success"})
            return {
                "original_query": original_query,
                "intent": "out_of_scope",
                "intent_reason": "clarification_exhausted",
                "direct_response": "经过多轮沟通仍无法确认您的具体分析口径，建议参考下方示例重新描述需要查询的指标和维度。",
                "suggestions": default_suggestions,
            }

        rewritten_query = (decision.rewritten_query or "").strip() or query
        suggestions = decision.suggestions or default_suggestions

        update: dict = {
            "original_query": original_query,
            "query": rewritten_query,
            "intent": intent,
            "intent_reason": decision.reason or intent,
            "suggestions": suggestions,
        }

        if intent == "clarify":
            update["clarification_question"] = (
                decision.clarification_question
                or "请进一步说明您希望查询的具体指标或统计口径："
            )
            update["clarification_options"] = decision.clarification_options or []
            update["clarification_source"] = "pre_intent"
        elif intent in {"chat_or_help", "out_of_scope"}:
            default_msg = (
                "您好！我可以帮您查询电商订单、商品、地区、客户等业务数据。"
                if intent == "chat_or_help"
                else "抱歉，当前请求超出电商数据分析助手的支持范围。"
            )
            update["direct_response"] = decision.message or default_msg

        logger.info(f"意图识别结果: intent={intent}, reason={update['intent_reason']}")
        writer({"type": "progress", "step": step, "status": "success"})
        return update
    except Exception as e:
        logger.error(f"{step} failed: {e}")
        writer({"type": "progress", "step": step, "status": "error"})
        raise
