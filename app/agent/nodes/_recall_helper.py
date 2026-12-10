"""
召回节点共享关键词扩展辅助函数

统一通过 LLMGateway + KeywordListSchema 扩展检索词，并在模型降级时回退基础分词。
"""

from __future__ import annotations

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
from app.core.log import logger
from app.prompt.prompt_loader import load_prompt


async def extend_recall_keywords(
    *,
    runtime: Runtime[DataAgentContext],
    prompt_name: str,
    query: str,
    base_keywords: list[str],
    node_name: str,
    label: str,
) -> list[str]:
    """调用统一网关扩展召回关键词，失败时降级回退基础分词"""
    prompt = PromptTemplate(
        template=load_prompt(prompt_name), input_variables=["query"]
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
            stream_writer=runtime.stream_writer,
        )
        extended = res.keywords
    except LLMAuthError:
        raise
    except LLMGatewayError as exc:
        logger.warning(f"{label}关键词扩展降级，回退基础分词: {exc.detail}")
        record_degraded_node(runtime, node_name)

    return list(dict.fromkeys([*base_keywords, *extended]))
