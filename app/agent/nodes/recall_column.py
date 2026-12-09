"""
字段召回节点

负责根据关键词从字段向量知识库中召回候选字段：
关键词扩展 -> 批量 Embedding -> Qdrant 相似度检索 -> ColumnInfo 去重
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
from app.entities.column_info import ColumnInfo
from app.prompt.prompt_loader import load_prompt


async def recall_column(state: DataAgentState, runtime: Runtime[DataAgentContext]):
    """召回和用户问题语义相关的字段元数据"""

    writer = runtime.stream_writer
    step = "召回字段信息"
    writer({"type": "progress", "step": step, "status": "running"})

    try:
        base_keywords = list(state["keywords"])
        query = state["query"]
        column_qdrant_repository = runtime.context["column_qdrant_repository"]
        embedding_client = runtime.context["embedding_client"]

        prompt = PromptTemplate(
            template=load_prompt("extend_keywords_for_column_recall"),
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
            logger.warning(f"字段关键词扩展降级，回退基础分词: {exc.detail}")
            record_degraded_node(runtime, "recall_column")

        keywords = list(dict.fromkeys([*base_keywords, *extended]))
        embeddings = await embed_texts_batched(embedding_client, keywords)

        column_info_map: dict[str, ColumnInfo] = {}
        for embedding in embeddings:
            current_column_infos: list[
                ColumnInfo
            ] = await column_qdrant_repository.search(embedding)
            for column_info in current_column_infos:
                if column_info.id not in column_info_map:
                    column_info_map[column_info.id] = column_info

        retrieved_column_infos: list[ColumnInfo] = list(column_info_map.values())

        writer({"type": "progress", "step": step, "status": "success"})
        return {"retrieved_column_infos": retrieved_column_infos}
    except Exception as e:
        logger.error(f"{step} failed: {e}")
        writer({"type": "progress", "step": step, "status": "error"})
        raise
