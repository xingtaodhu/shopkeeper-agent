"""
过滤后数据边界核查节点

在表过滤和指标过滤完成后、进入 SQL 生成之前，校验现有表/字段/指标上下文是否足以回答用户问题。
对于“表面像问数但数仓缺少对应字段”的请求，直接拦截转入澄清或礼貌拒答，避免强行编造 SQL。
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
    logger.warning("数据边界核查输出非标准 JSON，兜底放行")
    return {"action": "proceed"}


async def check_data_sufficiency(
    state: DataAgentState, runtime: Runtime[DataAgentContext]
):
    """核查过滤后的元数据上下文是否足以支持生成准确 SQL"""

    step = "核查数据边界"
    writer = runtime.stream_writer
    writer({"type": "progress", "step": step, "status": "running"})

    try:
        query = state["query"]
        table_infos = state.get("table_infos") or []
        metric_infos = state.get("metric_infos") or []
        clarification_round = state.get("clarification_round", 0)
        max_rounds = (runtime.context or {}).get(
            "max_clarification_rounds", app_config.intent.max_clarification_rounds
        )
        default_suggestions = state.get("suggestions") or [
            "统计华北地区的销售总额",
            "查询各商品品类的销量和销售额",
        ]

        # 快速规则兜底：若过滤后表结构为空，直接拒答
        if not table_infos:
            writer({"type": "progress", "step": step, "status": "success"})
            return {
                "data_sufficient": False,
                "intent_reason": "missing_data",
                "direct_response": "抱歉，当前数仓中没有与您问题匹配的可用数据表或字段，无法准确查询。",
                "suggestions": default_suggestions,
            }

        prompt = PromptTemplate(
            template=load_prompt("check_data_sufficiency"),
            input_variables=["query", "table_infos", "metric_infos"],
        )
        chain = prompt | get_llm(runtime) | StrOutputParser()
        raw_output = await chain.ainvoke(
            {
                "query": query,
                "table_infos": yaml.dump(
                    table_infos, allow_unicode=True, sort_keys=False
                ),
                "metric_infos": yaml.dump(
                    metric_infos, allow_unicode=True, sort_keys=False
                ),
            }
        )
        parsed = _parse_json_payload(raw_output)
        action = parsed.get("action", "proceed")

        if action == "clarify" and clarification_round >= max_rounds:
            action = "reject"
            reason = "clarification_exhausted"
            message = "经过多轮确认仍无法匹配可用口径，请参考下方示例重新提问。"
        else:
            reason = parsed.get("reason") or "missing_data"
            message = (
                parsed.get("message")
                or "抱歉，当前数仓缺少回答该问题所需的数据字段或指标，无法准确计算。"
            )

        suggestions = parsed.get("suggestions") or default_suggestions

        if action == "clarify":
            logger.info("数据边界核查结果: 转入相近口径澄清")
            writer({"type": "progress", "step": step, "status": "success"})
            return {
                "data_sufficient": False,
                "clarification_question": parsed.get("clarification_question")
                or "当前数仓缺少该精确指标，是否改查以下相近口径？",
                "clarification_options": parsed.get("clarification_options") or [],
                "clarification_source": "data_sufficiency",
                "suggestions": suggestions,
            }

        if action == "reject":
            logger.info(f"数据边界核查结果: 拒答 reason={reason}")
            writer({"type": "progress", "step": step, "status": "success"})
            return {
                "data_sufficient": False,
                "intent_reason": reason,
                "direct_response": message,
                "suggestions": suggestions,
            }

        logger.info("数据边界核查结果: 数据充分，继续生成 SQL")
        writer({"type": "progress", "step": step, "status": "success"})
        return {"data_sufficient": True}
    except Exception as e:
        logger.error(f"{step} failed: {e}")
        writer({"type": "progress", "step": step, "status": "error"})
        raise
