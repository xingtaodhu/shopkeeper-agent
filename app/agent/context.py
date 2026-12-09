"""
电商问数 Agent 运行上下文

Context 用来保存一次图执行过程中不参与状态合并的外部依赖或配置。
节点通过 runtime.context 复用外部工具，而不需要把连接类或不可序列化对象塞进 State。
"""

from typing import Any, NotRequired, TypedDict

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_huggingface import HuggingFaceEndpointEmbeddings
from langgraph.runtime import Runtime

from app.agent.llm import llm as default_llm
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
    # 可选注入的大模型实例（测试或按请求覆盖时使用，默认回退全局 llm）
    llm: NotRequired[BaseChatModel | Any]
    # 可选覆盖的最大澄清轮次
    max_clarification_rounds: NotRequired[int]


def get_llm(runtime: Runtime[DataAgentContext]) -> Any:
    """优先从 Runtime Context 获取注入的模型实例，未注入时回退全局默认实例"""
    ctx = runtime.context or {}
    return ctx.get("llm") or default_llm
