"""
指标信息过滤节点

负责从合并后的候选指标中筛选出当前问题真正需要的指标。
通过 LLMGateway 校验返回指标必须属于候选集，失败时安全降级保留 Top-5 候选指标。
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
from app.agent.schemas import FilteredMetricsSchema
from app.agent.state import DataAgentState, MetricInfoState
from app.core.log import logger
from app.prompt.prompt_loader import load_prompt


async def filter_metric(state: DataAgentState, runtime: Runtime[DataAgentContext]):
    """根据用户问题裁剪候选指标上下文"""

    writer = runtime.stream_writer
    step = "过滤指标信息"
    writer({"type": "progress", "step": step, "status": "running"})

    try:
        query = state["query"]
        metric_infos: list[MetricInfoState] = state["metric_infos"]
        if not metric_infos:
            writer({"type": "progress", "step": step, "status": "success"})
            return {"metric_infos": []}

        prompt = PromptTemplate(
            template=load_prompt("filter_metric_info"),
            input_variables=["query", "metric_infos"],
        )
        prompt_text = prompt.format(
            query=query,
            metric_infos=yaml.dump(metric_infos, allow_unicode=True, sort_keys=False),
        )
        allowed_metrics = {m["name"] for m in metric_infos if m.get("name")}

        gateway = get_llm_gateway(runtime)
        deadline = get_request_deadline(runtime)
        try:
            selected = await gateway.structured_invoke(
                prompt_text,
                FilteredMetricsSchema,
                tier="fast",
                validation_context={"allowed_metrics": allowed_metrics},
                deadline=deadline,
                stream_writer=writer,
            )
            chosen = set(selected.metrics)
            filtered_metric_infos = [
                metric_info
                for metric_info in metric_infos
                if metric_info["name"] in chosen
            ]
        except LLMAuthError:
            raise
        except LLMGatewayError as exc:
            logger.warning(f"指标信息过滤降级，保留 Top-5 候选指标: {exc.detail}")
            record_degraded_node(runtime, "filter_metric")
            filtered_metric_infos = list(metric_infos[:5])

        logger.info(
            f"过滤后的指标信息：{[filtered_metric_info['name'] for filtered_metric_info in filtered_metric_infos]}"
        )

        writer({"type": "progress", "step": step, "status": "success"})
        return {"metric_infos": filtered_metric_infos}

    except Exception as e:
        logger.error(f"{step} failed: {e}")
        writer({"type": "progress", "step": step, "status": "error"})
        raise
