"""
指标召回节点

负责根据用户问题从指标向量知识库中召回候选指标：
关键词扩展 -> 批量 Embedding -> Qdrant 相似度检索 -> MetricInfo 去重
"""

from langchain_core.prompts import PromptTemplate
from langgraph.runtime import Runtime

from app.agent.context import (
    DataAgentContext,
    get_llm_gateway,
    get_request_deadline,
    record_degraded_node,
)
from app.agent.llm_gateway import LLMAuthError, LLMGatewayError, embed_texts_batched
from app.agent.schemas import KeywordListSchema
from app.agent.state import DataAgentState
from app.core.log import logger
from app.entities.metric_info import MetricInfo
from app.prompt.prompt_loader import load_prompt


async def recall_metric(state: DataAgentState, runtime: Runtime[DataAgentContext]):
    """召回和用户问题语义相关的业务指标"""

    writer = runtime.stream_writer
    step = "召回指标信息"
    writer({"type": "progress", "step": step, "status": "running"})

    try:
        query = state["query"]
        base_keywords = list(state["keywords"])
        embedding_client = runtime.context["embedding_client"]
        metric_qdrant_repository = runtime.context["metric_qdrant_repository"]

        prompt = PromptTemplate(
            template=load_prompt("extend_keywords_for_metric_recall"),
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
            logger.warning(f"指标关键词扩展降级，回退基础分词: {exc.detail}")
            record_degraded_node(runtime, "recall_metric")

        keywords = list(dict.fromkeys([*base_keywords, *extended]))
        embeddings = await embed_texts_batched(embedding_client, keywords)

        metric_info_map: dict[str, MetricInfo] = {}
        for embedding in embeddings:
            current_metric_infos: list[
                MetricInfo
            ] = await metric_qdrant_repository.search(embedding)
            for metric_info in current_metric_infos:
                if metric_info.id not in metric_info_map:
                    metric_info_map[metric_info.id] = metric_info

        retrieved_metric_infos: list[MetricInfo] = list(metric_info_map.values())
        logger.info(f"检索到指标信息：{list(metric_info_map.keys())}")
        writer({"type": "progress", "step": step, "status": "success"})
        return {"retrieved_metric_infos": retrieved_metric_infos}
    except Exception as e:
        logger.error(f"{step} failed: {e}")
        writer({"type": "progress", "step": step, "status": "error"})
        raise
