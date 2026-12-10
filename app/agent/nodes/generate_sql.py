"""
SQL 生成节点

负责根据用户问题和前面整理出的表结构 指标 日期 数据库环境生成候选 SQL。
通过 LLMGateway (strong 档位) + SQLOutputSchema 剥离围栏与语法预检。
"""

import yaml
from langchain_core.prompts import PromptTemplate
from langgraph.runtime import Runtime

from app.agent.context import (
    DataAgentContext,
    get_llm_gateway,
    get_request_deadline,
    record_degraded_node,
)
from app.agent.llm_gateway import LLMGatewayError
from app.agent.schemas import SQLOutputSchema
from app.agent.state import DataAgentState
from app.core.log import logger
from app.prompt.prompt_loader import load_prompt


async def generate_sql(state: DataAgentState, runtime: Runtime[DataAgentContext]):
    """基于已检索和过滤的上下文生成 SQL"""

    writer = runtime.stream_writer
    step = "生成SQL"
    writer({"type": "progress", "step": step, "status": "running"})

    try:
        table_infos = state["table_infos"]
        metric_infos = state["metric_infos"]
        date_info = state["date_info"]
        db_info = state["db_info"]
        query = state["query"]
        previous_sql = state.get("previous_sql")
        previous_metrics = state.get("previous_metrics") or []

        previous_context_block = ""
        if previous_sql:
            metrics_line = (
                f"上一轮使用的指标口径：{', '.join(previous_metrics)}\n"
                if previous_metrics
                else ""
            )
            previous_context_block = (
                "\n【多轮追问参考（若本轮为改条件/加维度追问，请保持指标计算口径一致）】\n"
                f"{metrics_line}"
                f"上一轮参考 SQL：{previous_sql}\n"
            )

        prompt = PromptTemplate(
            template=load_prompt("generate_sql"),
            input_variables=[
                "table_infos",
                "metric_infos",
                "date_info",
                "db_info",
                "query",
            ],
        )
        prompt_text = prompt.format(
            table_infos=yaml.dump(table_infos, allow_unicode=True, sort_keys=False),
            metric_infos=yaml.dump(metric_infos, allow_unicode=True, sort_keys=False),
            date_info=yaml.dump(date_info, allow_unicode=True, sort_keys=False),
            db_info=yaml.dump(db_info, allow_unicode=True, sort_keys=False),
            query=query,
        )
        if previous_context_block:
            prompt_text = f"{prompt_text}\n{previous_context_block}"

        gateway = get_llm_gateway(runtime)
        deadline = get_request_deadline(runtime)
        try:
            parsed = await gateway.structured_invoke(
                prompt_text,
                SQLOutputSchema,
                tier="strong",
                raw_text_mode=True,
                deadline=deadline,
                stream_writer=writer,
            )
        except LLMGatewayError:
            record_degraded_node(runtime, "generate_sql")
            raise

        logger.info(f"生成的SQL：{parsed.sql}")
        writer({"type": "progress", "step": step, "status": "success"})
        return {"sql": parsed.sql}

    except Exception as e:
        logger.error(f"{step} failed: {e}")
        writer({"type": "progress", "step": step, "status": "error"})
        raise
