"""
字段取值召回节点

负责从字段值全文索引中召回候选取值：
关键词扩展 -> Elasticsearch 全文检索 -> ValueInfo 去重
"""

from langchain_core.prompts import PromptTemplate
from langgraph.runtime import Runtime

from app.agent.context import (
    DataAgentContext,
    get_llm_gateway,
    get_request_deadline,
    record_degraded_node,
)
from app.agent.llm_gateway import LLMAuthError, LLMGatewayError
from app.agent.schemas import KeywordListSchema
from app.agent.state import DataAgentState
from app.core.log import logger
from app.entities.value_info import ValueInfo
from app.prompt.prompt_loader import load_prompt


async def recall_value(state: DataAgentState, runtime: Runtime[DataAgentContext]):
    """召回和用户问题相关的字段取值"""

    writer = runtime.stream_writer
    step = "召回字段取值"
    writer({"type": "progress", "step": step, "status": "running"})

    try:
        query = state["query"]
        base_keywords = list(state["keywords"])
        value_es_repository = runtime.context["value_es_repository"]

        prompt = PromptTemplate(
            template=load_prompt("extend_keywords_for_value_recall"),
            input_variables=["query"],
        )
        prompt_text = prompt.format(query=query)

        gateway = get_llm_gateway(runtime)
        deadline = get_request_deadline(runtime)
        extended: list[str] = []
        try:
            res = await gateway.structured_invoke(
                prompt_text,
                KeywordListSchema,
                tier="fast",
                deadline=deadline,
                stream_writer=writer,
            )
            extended = res.keywords
        except LLMAuthError:
            raise
        except LLMGatewayError as exc:
            logger.warning(f"字段取值关键词扩展降级，回退基础分词: {exc.detail}")
            record_degraded_node(runtime, "recall_value")

        keywords = list(dict.fromkeys([*base_keywords, *extended]))

        value_infos_map: dict[str, ValueInfo] = {}
        for keyword in keywords:
            current_value_infos: list[ValueInfo] = await value_es_repository.search(
                keyword
            )
            for current_value_info in current_value_infos:
                if current_value_info.id not in value_infos_map:
                    value_infos_map[current_value_info.id] = current_value_info

        retrieved_value_infos: list[ValueInfo] = list(value_infos_map.values())
        logger.info(f"检索到字段取值：{list(value_infos_map.keys())}")
        writer({"type": "progress", "step": step, "status": "success"})
        return {"retrieved_value_infos": retrieved_value_infos}
    except Exception as e:
        logger.error(f"{step} failed: {e}")
        writer({"type": "progress", "step": step, "status": "error"})
        raise
