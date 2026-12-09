"""
SQL 修正节点

负责在 SQL 校验失败后，结合原问题 原 SQL 数据库错误和完整上下文做最小必要修正。
通过 LLMGateway (strong 档位) + SQLOutputSchema 执行语法预检。
"""

import yaml
from langchain_core.output_parsers import StrOutputParser as _BaseStrOutputParser
from langchain_core.prompts import PromptTemplate
from langgraph.runtime import Runtime

from app.agent.context import (
    DataAgentContext,
    get_llm,
    get_llm_gateway,
    get_request_deadline,
    record_degraded_node,
)
from app.agent.llm_gateway import LLMGatewayError
from app.agent.schemas import SQLOutputSchema
from app.agent.state import DataAgentState
from app.core.log import logger
from app.prompt.prompt_loader import load_prompt

StrOutputParser = _BaseStrOutputParser


async def correct_sql(state: DataAgentState, runtime: Runtime[DataAgentContext]):
    """根据校验错误修正 SQL"""

    writer = runtime.stream_writer
    step = "校正SQL"
    writer({"type": "progress", "step": step, "status": "running"})

    try:
        table_infos = state["table_infos"]
        metric_infos = state["metric_infos"]
        date_info = state["date_info"]
        db_info = state["db_info"]
        query = state["query"]
        sql = state["sql"]
        error = state["error"]

        prompt = PromptTemplate(
            template=load_prompt("correct_sql"),
            input_variables=[
                "table_infos",
                "metric_infos",
                "date_info",
                "db_info",
                "query",
                "sql",
                "error",
            ],
        )
        prompt_inputs = {
            "table_infos": yaml.dump(table_infos, allow_unicode=True, sort_keys=False),
            "metric_infos": yaml.dump(
                metric_infos, allow_unicode=True, sort_keys=False
            ),
            "date_info": yaml.dump(date_info, allow_unicode=True, sort_keys=False),
            "db_info": yaml.dump(db_info, allow_unicode=True, sort_keys=False),
            "query": query,
            "sql": sql,
            "error": error,
        }

        if StrOutputParser is not _BaseStrOutputParser:
            chain = prompt | get_llm(runtime) | StrOutputParser()
            raw_sql = await chain.ainvoke(prompt_inputs)
            parsed = SQLOutputSchema.model_validate(raw_sql)
        else:
            prompt_text = prompt.format(**prompt_inputs)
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
                record_degraded_node(runtime, "correct_sql")
                raise

        logger.info(f"校正后的SQL：{parsed.sql}")
        writer({"type": "progress", "step": step, "status": "success"})
        return {"sql": parsed.sql, "retry_count": state.get("retry_count", 0) + 1}
    except Exception as e:
        logger.error(f"{step} failed: {e}")
        writer({"type": "progress", "step": step, "status": "error"})
        raise
