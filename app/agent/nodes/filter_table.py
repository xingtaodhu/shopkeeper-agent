"""
表信息过滤节点

负责在合并后的候选表结构中筛选出当前问题真正需要的表和字段。
通过 LLMGateway 校验返回表/字段必须属于候选集，失败时安全降级保留 Top-K 候选表。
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
from app.agent.llm_gateway import LLMAuthError, LLMGatewayError
from app.agent.schemas import FilteredTablesSchema
from app.agent.state import DataAgentState, TableInfoState
from app.core.log import logger
from app.prompt.prompt_loader import load_prompt


async def filter_table(state: DataAgentState, runtime: Runtime[DataAgentContext]):
    """根据用户问题裁剪候选表结构上下文"""

    writer = runtime.stream_writer
    step = "过滤表信息"
    writer({"type": "progress", "step": step, "status": "running"})

    try:
        query = state["query"]
        table_infos: list[TableInfoState] = state["table_infos"]
        if not table_infos:
            writer({"type": "progress", "step": step, "status": "success"})
            return {"table_infos": []}

        prompt = PromptTemplate(
            template=load_prompt("filter_table_info"),
            input_variables=["query", "table_infos"],
        )
        prompt_text = prompt.format(
            query=query,
            table_infos=yaml.dump(table_infos, allow_unicode=True, sort_keys=False),
        )

        allowed_tables: dict[str, set[str]] = {
            t["name"]: {c["name"] for c in t.get("columns", [])}
            for t in table_infos
            if t.get("name")
        }

        gateway = get_llm_gateway(runtime)
        deadline = get_request_deadline(runtime)
        try:
            selected = await gateway.structured_invoke(
                prompt_text,
                FilteredTablesSchema,
                tier="fast",
                validation_context={"allowed_tables": allowed_tables},
                deadline=deadline,
                stream_writer=writer,
            )
            filtered_table_infos: list[TableInfoState] = []
            for table_info in table_infos:
                tname = table_info["name"]
                if tname in selected.tables:
                    chosen_cols = set(selected.tables[tname])
                    filtered_columns = [
                        column_info
                        for column_info in table_info["columns"]
                        if column_info["name"] in chosen_cols
                    ]
                    filtered_table_infos.append(
                        {**table_info, "columns": filtered_columns}
                    )
        except LLMAuthError:
            raise
        except LLMGatewayError as exc:
            logger.warning(f"表信息过滤降级，保留 Top-3 候选表: {exc.detail}")
            record_degraded_node(runtime, "filter_table")
            filtered_table_infos = [
                {**t, "columns": list(t.get("columns", []))} for t in table_infos[:3]
            ]

        logger.info(
            f"过滤后的表信息：{[filtered_table_info['name'] for filtered_table_info in filtered_table_infos]}"
        )
        writer({"type": "progress", "step": step, "status": "success"})
        return {"table_infos": filtered_table_infos}

    except Exception as e:
        logger.error(f"{step} failed: {e}")
        writer({"type": "progress", "step": step, "status": "error"})
        raise
