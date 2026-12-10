"""
电商问数 Agent 运行上下文

Context 用来保存一次图执行过程中不参与状态合并的外部依赖或配置。
节点通过 runtime.context 复用外部工具，而不需要把连接类或不可序列化对象塞进 State。
"""

import asyncio
from typing import Any, NotRequired, TypedDict

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_huggingface import HuggingFaceEndpointEmbeddings
from langgraph.runtime import Runtime

from app.agent.llm import get_default_llm_gateway
from app.agent.llm import llm as default_llm
from app.agent.llm_gateway import LLMGateway
from app.repositories.es.value_es_repository import ValueESRepository
from app.repositories.mysql.dw.dw_mysql_repository import DWMySQLRepository
from app.repositories.mysql.meta.meta_mysql_repository import MetaMySQLRepository
from app.repositories.qdrant.column_qdrant_repository import ColumnQdrantRepository
from app.repositories.qdrant.metric_qdrant_repository import MetricQdrantRepository


class DataAgentContext(TypedDict):
    """LangGraph Runtime 中传递的上下文对象"""

    column_qdrant_repository: ColumnQdrantRepository
    embedding_client: HuggingFaceEndpointEmbeddings
    metric_qdrant_repository: MetricQdrantRepository
    value_es_repository: ValueESRepository
    meta_mysql_repository: MetaMySQLRepository
    dw_mysql_repository: DWMySQLRepository
    # 可选注入的大模型实例或统一网关
    llm: NotRequired[BaseChatModel | Any]
    llm_gateway: NotRequired[LLMGateway]
    # 请求级截止时间（time.monotonic() 时间戳）与取消事件
    request_deadline: NotRequired[float]
    cancel_event: NotRequired[asyncio.Event]
    # 记录本次请求中触发降级的节点名称（用于可观测性标签）
    degraded_nodes: NotRequired[list[str]]
    # 可选覆盖的最大澄清轮次
    max_clarification_rounds: NotRequired[int]


def get_llm(runtime: Runtime[DataAgentContext]) -> Any:
    """优先从 Runtime Context 获取注入的模型实例，未注入时回退全局默认实例"""
    ctx = runtime.context or {}
    return ctx.get("llm") or default_llm


def get_llm_gateway(runtime: Runtime[DataAgentContext]) -> LLMGateway:
    """获取统一 LLMGateway：优先使用显式注入的网关，其次包装注入的 llm，最后使用进程默认网关"""
    ctx = runtime.context or {}
    if ctx.get("llm_gateway") is not None:
        return ctx["llm_gateway"]
    injected_llm = ctx.get("llm")
    if injected_llm is not None:
        return LLMGateway.from_model(injected_llm)
    return get_default_llm_gateway()


def get_request_deadline(runtime: Runtime[DataAgentContext]) -> float | None:
    ctx = runtime.context or {}
    return ctx.get("request_deadline")


def record_degraded_node(runtime: Runtime[DataAgentContext], node_name: str) -> None:
    ctx = runtime.context or {}
    degraded = ctx.get("degraded_nodes")
    if isinstance(degraded, list) and node_name not in degraded:
        degraded.append(node_name)
