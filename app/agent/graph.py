"""
电商问数 Agent 图编排

使用 LangGraph 把问数智能体的各个节点串成一条可观测的执行链路
当前链路已经落地关键词抽取和多路召回，字段和指标走 Qdrant 向量检索，字段取值走 ES 全文检索
整体流程先抽取用户问题关键词，再并行召回字段 字段取值和指标信息，
随后合并召回结果 过滤候选表和指标 补充额外上下文，最后生成 校验 修正并执行 SQL
"""

import asyncio

from langgraph.constants import END, START
from langgraph.graph import StateGraph

from app.agent.checkpointer import create_checkpointer
from app.agent.context import DataAgentContext
from app.agent.nodes.add_extra_context import add_extra_context
from app.agent.nodes.analyze_previous_result import analyze_previous_result
from app.agent.nodes.check_data_sufficiency import check_data_sufficiency
from app.agent.nodes.clarify_intent import clarify_intent
from app.agent.nodes.correct_sql import correct_sql
from app.agent.nodes.explain_and_summarize import explain_and_summarize
from app.agent.nodes.extract_keywords import extract_keywords
from app.agent.nodes.extract_sql_facts import extract_sql_facts_node
from app.agent.nodes.filter_metric import filter_metric
from app.agent.nodes.filter_table import filter_table
from app.agent.nodes.generate_sql import generate_sql
from app.agent.nodes.handle_direct_response import handle_answer, handle_reject
from app.agent.nodes.merge_retrieved_info import merge_retrieved_info
from app.agent.nodes.recall_column import recall_column
from app.agent.nodes.recall_metric import recall_metric
from app.agent.nodes.recall_value import recall_value
from app.agent.nodes.recognize_intent import recognize_intent
from app.agent.nodes.run_sql import run_sql
from app.agent.nodes.validate_sql import validate_sql
from app.agent.state import DataAgentState
from app.clients.embedding_client_manager import embedding_client_manager
from app.clients.es_client_manager import es_client_manager
from app.clients.mysql_client_manager import (
    dw_mysql_client_manager,
    meta_mysql_client_manager,
)
from app.clients.qdrant_client_manager import qdrant_client_manager
from app.repositories.es.value_es_repository import ValueESRepository
from app.repositories.mysql.dw.dw_mysql_repository import DWMySQLRepository
from app.repositories.mysql.meta.meta_mysql_repository import MetaMySQLRepository
from app.repositories.qdrant.column_qdrant_repository import ColumnQdrantRepository
from app.repositories.qdrant.metric_qdrant_repository import MetricQdrantRepository


def _route_after_intent(state: DataAgentState) -> str:
    intent = state.get("intent", "data_query")
    if intent == "analyze_previous":
        return "analyze_previous_result"
    if intent == "clarify":
        return "clarify_intent"
    if intent == "chat_or_help":
        return "handle_answer"
    if intent == "out_of_scope":
        return "handle_reject"
    return "extract_keywords"


def _route_after_sufficiency(state: DataAgentState) -> str:
    if state.get("data_sufficient", True):
        return "add_extra_context"
    if state.get("clarification_source") == "data_sufficiency" and state.get(
        "clarification_question"
    ):
        return "clarify_intent"
    return "handle_reject"


def build_graph(checkpointer=None):
    """构建并编译电商问数 Agent 图"""
    builder = StateGraph(state_schema=DataAgentState, context_schema=DataAgentContext)

    builder.add_node("recognize_intent", recognize_intent)
    builder.add_node("analyze_previous_result", analyze_previous_result)
    builder.add_node("clarify_intent", clarify_intent)
    builder.add_node("handle_answer", handle_answer)
    builder.add_node("handle_reject", handle_reject)
    builder.add_node("extract_keywords", extract_keywords)
    builder.add_node("recall_column", recall_column)
    builder.add_node("recall_value", recall_value)
    builder.add_node("recall_metric", recall_metric)
    builder.add_node("merge_retrieved_info", merge_retrieved_info)
    builder.add_node("filter_metric", filter_metric)
    builder.add_node("filter_table", filter_table)
    builder.add_node("check_data_sufficiency", check_data_sufficiency)
    builder.add_node("add_extra_context", add_extra_context)
    builder.add_node("generate_sql", generate_sql)
    builder.add_node("validate_sql", validate_sql)
    builder.add_node("correct_sql", correct_sql)
    builder.add_node("run_sql", run_sql)
    builder.add_node("extract_sql_facts", extract_sql_facts_node)
    builder.add_node("explain_and_summarize", explain_and_summarize)

    builder.add_edge(START, "recognize_intent")
    builder.add_conditional_edges(
        source="recognize_intent",
        path=_route_after_intent,
        path_map={
            "extract_keywords": "extract_keywords",
            "analyze_previous_result": "analyze_previous_result",
            "clarify_intent": "clarify_intent",
            "handle_answer": "handle_answer",
            "handle_reject": "handle_reject",
        },
    )
    builder.add_edge("analyze_previous_result", END)
    builder.add_edge("clarify_intent", "recognize_intent")
    builder.add_edge("handle_answer", END)
    builder.add_edge("handle_reject", END)

    # 关键词抽取后并行进入三类召回，分别面向字段 字段值和业务指标
    builder.add_edge("extract_keywords", "recall_column")
    builder.add_edge("extract_keywords", "recall_value")
    builder.add_edge("extract_keywords", "recall_metric")

    # 三路召回都完成后，再进入统一的信息合并节点
    builder.add_edge("recall_column", "merge_retrieved_info")
    builder.add_edge("recall_value", "merge_retrieved_info")
    builder.add_edge("recall_metric", "merge_retrieved_info")

    # 合并后的候选信息继续拆成表过滤和指标过滤两条线
    builder.add_edge("merge_retrieved_info", "filter_table")
    builder.add_edge("merge_retrieved_info", "filter_metric")

    # 表和指标都过滤完成后，先核查数据边界，充分再补充上下文生成 SQL
    builder.add_edge("filter_table", "check_data_sufficiency")
    builder.add_edge("filter_metric", "check_data_sufficiency")
    builder.add_conditional_edges(
        source="check_data_sufficiency",
        path=_route_after_sufficiency,
        path_map={
            "add_extra_context": "add_extra_context",
            "clarify_intent": "clarify_intent",
            "handle_reject": "handle_reject",
        },
    )
    builder.add_edge("add_extra_context", "generate_sql")
    builder.add_edge("generate_sql", "validate_sql")

    # SQL 校验通过就直接执行，校验失败则先进入修正节点；修正后的 SQL 必须回流重新校验
    builder.add_conditional_edges(
        source="validate_sql",
        path=lambda state: "run_sql" if state["error"] is None else "correct_sql",
        path_map={"run_sql": "run_sql", "correct_sql": "correct_sql"},
    )
    builder.add_edge("correct_sql", "validate_sql")
    builder.add_edge("run_sql", "extract_sql_facts")
    builder.add_edge("extract_sql_facts", "explain_and_summarize")
    builder.add_edge("explain_and_summarize", END)

    return builder.compile(checkpointer=checkpointer)


# 编译后的 graph 是对外使用的 Agent 执行入口，默认挂载配置的 Checkpointer
graph = build_graph(checkpointer=create_checkpointer())

# print(graph.get_graph().draw_mermaid())

if __name__ == "__main__":

    async def test():
        """本地调试关键词抽取和字段 指标 取值三路召回链路"""

        # 多路召回和上下文补全会访问 Qdrant、Embedding、ES、Meta MySQL 和 DW MySQL
        qdrant_client_manager.init()
        embedding_client_manager.init()
        es_client_manager.init()
        meta_mysql_client_manager.init()
        dw_mysql_client_manager.init()

        # Meta MySQL 用来补齐元数据，DW MySQL 用来读取数据库方言和版本
        async with (
            meta_mysql_client_manager.session_factory() as meta_session,
            dw_mysql_client_manager.session_factory() as dw_session,
        ):
            meta_mysql_repository = MetaMySQLRepository(meta_session)
            dw_mysql_repository = DWMySQLRepository(dw_session)

            # 字段和指标分别使用不同 Qdrant collection，取值检索使用 ES index
            column_qdrant_repository = ColumnQdrantRepository(
                qdrant_client_manager.client
            )
            metric_qdrant_repository = MetricQdrantRepository(
                qdrant_client_manager.client
            )
            value_es_repository = ValueESRepository(es_client_manager.client)

            # 当前只需要传入原始问题，后续节点会逐步写回召回、过滤和额外上下文结果
            state = DataAgentState(query="统计华北地区的销售总额")
            context = DataAgentContext(
                column_qdrant_repository=column_qdrant_repository,
                embedding_client=embedding_client_manager.client,
                metric_qdrant_repository=metric_qdrant_repository,
                value_es_repository=value_es_repository,
                meta_mysql_repository=meta_mysql_repository,
                dw_mysql_repository=dw_mysql_repository,
            )

            # stream_mode="custom" 会接收各节点通过 runtime.stream_writer 写出的进度信息
            async for chunk in graph.astream(
                input=state, context=context, stream_mode="custom"
            ):
                print(chunk)

        # 关闭显式创建的异步客户端，避免本地调试时连接资源悬挂
        await qdrant_client_manager.close()
        await es_client_manager.close()
        await meta_mysql_client_manager.close()
        await dw_mysql_client_manager.close()

    asyncio.run(test())
