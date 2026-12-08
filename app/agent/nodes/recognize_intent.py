"""
前置意图识别节点

在关键词抽取与三路召回之前，结合动态元数据能力摘要判断用户意图：
- data_query: 进入问数召回链路
- clarify: 进入 HITL 澄清中断节点
- chat_or_help: 直接友好介绍能力边界与推荐示例
- out_of_scope: 礼貌拒答（闲聊或越界写操作）
"""

import json

import yaml
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langgraph.runtime import Runtime

from app.agent.context import DataAgentContext, get_llm
from app.agent.state import DataAgentState
from app.conf.app_config import app_config
from app.core.log import logger
from app.prompt.prompt_loader import load_prompt


def _parse_json_payload(raw_text: str) -> dict:
    """容错解析模型输出的 JSON 文本"""
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.removeprefix("```json").removeprefix("```").strip()
        if cleaned.endswith("```"):
            cleaned = cleaned[:-3].strip()
    try:
        data = json.loads(cleaned)
        if isinstance(data, dict):
            return data
    except Exception:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end > start:
            try:
                data = json.loads(cleaned[start : end + 1])
                if isinstance(data, dict):
                    return data
            except Exception:
                pass
    logger.warning("意图识别输出非标准 JSON，兜底按明确问数处理")
    return {"intent": "data_query"}


async def recognize_intent(state: DataAgentState, runtime: Runtime[DataAgentContext]):
    """识别用户问题意图并写入路由所需状态字段"""

    step = "意图识别"
    writer = runtime.stream_writer
    writer({"type": "progress", "step": step, "status": "running"})

    try:
        query = state["query"]
        original_query = state.get("original_query") or query
        clarification_history = state.get("clarification_history") or []
        clarification_round = state.get("clarification_round", 0)
        max_rounds = (runtime.context or {}).get(
            "max_clarification_rounds", app_config.intent.max_clarification_rounds
        )

        meta_repo = runtime.context["meta_mysql_repository"]
        capability_summary = await meta_repo.get_capability_summary()
        default_suggestions = capability_summary.get("sample_queries") or [
            "统计华北地区的销售总额",
            "查询各商品品类的销量和销售额",
        ]

        prompt = PromptTemplate(
            template=load_prompt("recognize_intent"),
            input_variables=["capability_summary", "clarification_history", "query"],
        )
        chain = prompt | get_llm(runtime) | StrOutputParser()
        raw_output = await chain.ainvoke(
            {
                "capability_summary": yaml.dump(
                    capability_summary, allow_unicode=True, sort_keys=False
                ),
                "clarification_history": yaml.dump(
                    clarification_history, allow_unicode=True, sort_keys=False
                )
                if clarification_history
                else "无",
                "query": query,
            }
        )
        parsed = _parse_json_payload(raw_output)
        intent = parsed.get("intent", "data_query")
        if intent not in {"data_query", "clarify", "chat_or_help", "out_of_scope"}:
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

        rewritten_query = (parsed.get("rewritten_query") or "").strip() or query
        suggestions = parsed.get("suggestions") or default_suggestions

        update: dict = {
            "original_query": original_query,
            "query": rewritten_query,
            "intent": intent,
            "intent_reason": parsed.get("reason") or intent,
            "suggestions": suggestions,
        }

        if intent == "clarify":
            update["clarification_question"] = (
                parsed.get("clarification_question")
                or "请进一步说明您希望查询的具体指标或统计口径："
            )
            update["clarification_options"] = parsed.get("clarification_options") or []
            update["clarification_source"] = "pre_intent"
        elif intent in {"chat_or_help", "out_of_scope"}:
            default_msg = (
                "您好！我可以帮您查询电商订单、商品、地区、客户等业务数据。"
                if intent == "chat_or_help"
                else "抱歉，当前请求超出电商数据分析助手的支持范围。"
            )
            update["direct_response"] = parsed.get("message") or default_msg

        logger.info(f"意图识别结果: intent={intent}, reason={update['intent_reason']}")
        writer({"type": "progress", "step": step, "status": "success"})
        return update
    except Exception as e:
        logger.error(f"{step} failed: {e}")
        writer({"type": "progress", "step": step, "status": "error"})
        raise
