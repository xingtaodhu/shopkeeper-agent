"""
指标召回节点

负责根据用户问题从指标向量知识库中召回候选指标：
关键词扩展 -> 批量 Embedding -> Qdrant 相似度检索 -> MetricInfo 去重
"""

from langgraph.runtime import Runtime

from app.agent.context import DataAgentContext
from app.agent.llm_gateway import embed_texts_batched
from app.agent.nodes._recall_helper import extend_recall_keywords
from app.agent.state import DataAgentState
from app.core.log import logger
from app.entities.metric_info import MetricInfo


async def recall_metric(state: DataAgentState, runtime: Runtime[DataAgentContext]):
    """召回和用户问题语义相关的业务指标"""

    writer = runtime.stream_writer
    step = "召回指标信息"
    writer({"type": "progress", "step": step, "status": "running"})

    try:
        keywords = await extend_recall_keywords(
            runtime=runtime,
            prompt_name="extend_keywords_for_metric_recall",
            query=state["query"],
            base_keywords=list(state["keywords"]),
            node_name="recall_metric",
            label="指标",
        )
        embedding_client = runtime.context["embedding_client"]
        metric_qdrant_repository = runtime.context["metric_qdrant_repository"]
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
