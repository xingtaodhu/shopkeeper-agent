"""
问数查询服务

负责把 API 层传入的自然语言问题转换成一次 LangGraph 工作流执行：
创建初始 State、组装 Runtime Context、消费 graph.astream 的流式输出，
并支持全链路真中断取消、观测隔离与 SSE 事件推送。
"""

import asyncio
import contextlib
import json
import time
import uuid
from typing import Any

from fastapi import Request
from langchain_huggingface import HuggingFaceEndpointEmbeddings
from langgraph.types import Command

from app.agent.context import DataAgentContext
from app.agent.graph import graph
from app.agent.llm import get_default_llm_gateway
from app.agent.llm_gateway import LLMGateway, LLMGatewayError
from app.agent.state import DataAgentState
from app.conf.app_config import app_config
from app.core.cancellation import cancellation_registry
from app.core.context import (
    node_ctx_var,
    request_id_ctx_var,
    thread_id_ctx_var,
    trace_id_ctx_var,
)
from app.core.log import logger
from app.core.observability import (
    ObservabilitySink,
    RequestTraceCollector,
    get_default_observability_sink,
)
from app.core.sql_security import SQLGuardError
from app.repositories.es.value_es_repository import ValueESRepository
from app.repositories.mysql.dw.dw_mysql_repository import DWMySQLRepository
from app.repositories.mysql.meta.meta_mysql_repository import MetaMySQLRepository
from app.repositories.qdrant.column_qdrant_repository import ColumnQdrantRepository
from app.repositories.qdrant.metric_qdrant_repository import MetricQdrantRepository


class QueryService:
    """封装一次问数查询所需的业务编排逻辑"""

    def __init__(
        self,
        meta_mysql_repository: MetaMySQLRepository,
        embedding_client: HuggingFaceEndpointEmbeddings,
        dw_mysql_repository: DWMySQLRepository,
        column_qdrant_repository: ColumnQdrantRepository,
        metric_qdrant_repository: MetricQdrantRepository,
        value_es_repository: ValueESRepository,
        llm: Any = None,
        llm_gateway: LLMGateway | None = None,
        observability_sink: Any = None,
        compiled_graph: Any = None,
    ):
        self.meta_mysql_repository = meta_mysql_repository
        self.dw_mysql_repository = dw_mysql_repository

        self.embedding_client = embedding_client
        self.column_qdrant_repository = column_qdrant_repository
        self.metric_qdrant_repository = metric_qdrant_repository
        self.value_es_repository = value_es_repository

        self.llm = llm
        self.llm_gateway = llm_gateway
        self.observability_sink = observability_sink
        self.compiled_graph = compiled_graph

    async def _watch_disconnect(
        self,
        request: Request,
        request_id: str,
        stop_event: asyncio.Event,
    ) -> None:
        """每 300ms 检测客户端是否断连，断连时立刻触发进程内取消信号"""
        try:
            while not stop_event.is_set():
                if await request.is_disconnected():
                    logger.info(f"检测到客户端断连，触发请求取消: request_id={request_id}")
                    cancellation_registry.cancel(request_id)
                    return
                await asyncio.sleep(0.3)
        except asyncio.CancelledError:
            raise
        except Exception:
            return

    async def query(
        self,
        query: str,
        *,
        thread_id: str | None = None,
        is_clarification_reply: bool = False,
        request_id: str | None = None,
        request: Request | None = None,
    ):
        """执行一次问数工作流（或从澄清断点恢复），并逐段产出 SSE 消息"""

        active_request_id = request_id or request_id_ctx_var.get()
        if active_request_id in ("", "-"):
            active_request_id = str(uuid.uuid4())
        active_thread_id = thread_id or str(uuid.uuid4())
        active_trace_id = str(uuid.uuid4())

        req_token = request_id_ctx_var.set(active_request_id)
        trace_token = trace_id_ctx_var.set(active_trace_id)
        thread_token = thread_id_ctx_var.set(active_thread_id)
        node_token = node_ctx_var.set("query_service")

        sink: ObservabilitySink = (
            self.observability_sink or get_default_observability_sink()
        )
        collector = RequestTraceCollector(
            request_id=active_request_id,
            trace_id=active_trace_id,
            thread_id=active_thread_id,
        )
        callbacks: list[Any] = [collector]
        langfuse_handler = None
        try:
            if sink.is_enabled():
                langfuse_handler = sink.get_langfuse_handler(
                    trace_id=active_trace_id,
                    session_id=active_thread_id,
                    metadata={
                        "query": query,
                        "request_id": active_request_id,
                        "is_clarification_reply": is_clarification_reply,
                    },
                )
                if langfuse_handler is not None:
                    callbacks.append(langfuse_handler)
        except Exception as exc:
            logger.warning(f"获取观测回调失败，已降级: {exc}")

        active_graph = self.compiled_graph or graph
        run_config: dict[str, Any] = {
            "configurable": {"thread_id": active_thread_id},
            "callbacks": callbacks,
        }

        cancel_event = asyncio.Event()
        current_task = asyncio.current_task()
        execution = cancellation_registry.register(
            active_request_id,
            thread_id=active_thread_id,
            task=current_task,
            cancel_event=cancel_event,
        )
        degraded_nodes: list[str] = []
        request_deadline = (
            time.monotonic() + float(app_config.llm.request_deadline_sec)
        )
        context = DataAgentContext(
            column_qdrant_repository=self.column_qdrant_repository,
            embedding_client=self.embedding_client,
            metric_qdrant_repository=self.metric_qdrant_repository,
            value_es_repository=self.value_es_repository,
            meta_mysql_repository=self.meta_mysql_repository,
            dw_mysql_repository=self.dw_mysql_repository,
            request_deadline=request_deadline,
            cancel_event=cancel_event,
            degraded_nodes=degraded_nodes,
        )
        if self.llm_gateway is not None:
            context["llm_gateway"] = self.llm_gateway
        elif self.llm is not None:
            context["llm"] = self.llm
            context["llm_gateway"] = LLMGateway.from_model(self.llm)
        else:
            context["llm_gateway"] = get_default_llm_gateway()

        stop_watcher = asyncio.Event()
        watcher_task: asyncio.Task | None = None
        if request is not None:
            watcher_task = asyncio.create_task(
                self._watch_disconnect(request, active_request_id, stop_watcher)
            )

        emitted_error = False
        cancelled_handled = False
        try:
            # HTTP SSE 入口下首帧立即下发请求与会话元信息，确保前端立即获得 request_id
            if request is not None:
                meta_event = {
                    "type": "meta",
                    "request_id": active_request_id,
                    "thread_id": active_thread_id,
                }
                yield f"data: {json.dumps(meta_event, ensure_ascii=False)}\n\n"

            if is_clarification_reply:
                if not thread_id:
                    emitted_error = True
                    error = {
                        "type": "error",
                        "message": "缺少待澄清的会话标识",
                        "trace": collector.build_trace_event(sink=sink),
                    }
                    yield f"data: {json.dumps(error, ensure_ascii=False, default=str)}\n\n"
                    return
                snapshot = await active_graph.aget_state(run_config)
                has_interrupt = bool(
                    snapshot
                    and getattr(snapshot, "tasks", None)
                    and any(getattr(t, "interrupts", None) for t in snapshot.tasks)
                )
                if not has_interrupt:
                    emitted_error = True
                    error = {
                        "type": "error",
                        "message": "未找到待澄清的会话，请重新发起提问",
                        "trace": collector.build_trace_event(sink=sink),
                    }
                    yield f"data: {json.dumps(error, ensure_ascii=False, default=str)}\n\n"
                    return
                graph_input: Any = Command(resume=query)
            else:
                graph_input = DataAgentState(query=query, original_query=query)

            async def _pump_graph(queue: asyncio.Queue[tuple[str, Any]]) -> None:
                try:
                    async for item in active_graph.astream(
                        input=graph_input,
                        config=run_config,
                        context=context,
                        stream_mode=["custom", "updates"],
                    ):
                        await queue.put(("item", item))
                    await queue.put(("done", None))
                except BaseException as exc:
                    await queue.put(("exc", exc))

            queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()
            graph_task = asyncio.create_task(_pump_graph(queue))
            execution.task = graph_task
            if execution.cancelled:
                graph_task.cancel()

            try:
                while True:
                    kind, val = await queue.get()
                    if kind == "done":
                        break
                    if kind == "exc":
                        raise val
                    item = val
                    if isinstance(item, tuple) and len(item) == 2:
                        mode, payload = item
                    else:
                        mode, payload = "custom", item

                    if mode == "custom" and isinstance(payload, dict):
                        if payload.get("type") == "progress" and payload.get("step"):
                            node_ctx_var.set(str(payload["step"]))
                        enriched = collector.record_step_event(payload)
                        yield f"data: {json.dumps(enriched, ensure_ascii=False, default=str)}\n\n"
                    elif mode == "updates" and isinstance(payload, dict):
                        for _node_name, node_out in payload.items():
                            if isinstance(node_out, dict):
                                if "intent" in node_out:
                                    collector.intent = node_out["intent"]
                                if "sql" in node_out and node_out["sql"]:
                                    collector.sql = node_out["sql"]
                        interrupts = payload.get("__interrupt__")
                        if interrupts:
                            collector.outcome = "clarifying"
                            info = getattr(interrupts[0], "value", interrupts[0])
                            clarify_event = {
                                "type": "clarify",
                                "thread_id": active_thread_id,
                                "question": info.get("question", ""),
                                "options": info.get("options", []),
                                "round": info.get("round", 1),
                                "max_rounds": info.get("max_rounds", 2),
                            }
                            yield f"data: {json.dumps(clarify_event, ensure_ascii=False, default=str)}\n\n"
            finally:
                if not graph_task.done():
                    graph_task.cancel()
                    with contextlib.suppress(BaseException):
                        await graph_task

            collector.degraded_nodes = list(degraded_nodes)
            trace_event = collector.build_trace_event(sink=sink)
            try:
                await sink.finalize_trace(trace_event)
            except Exception as exc:
                logger.warning(f"上报观测 Trace 失败（已忽略）: {exc}")
            logger.info(
                f"请求链路汇总: intent={trace_event['intent']}, outcome={trace_event['outcome']}, "
                f"duration_ms={trace_event['total_duration_ms']}, tokens={trace_event['token_usage']['total_tokens']}"
            )
            yield f"data: {json.dumps(trace_event, ensure_ascii=False, default=str)}\n\n"
        except asyncio.CancelledError:
            cancelled_handled = True
            collector.outcome = "cancelled"
            collector.degraded_nodes = list(degraded_nodes)
            logger.info(f"问数查询已被用户主动取消: request_id={active_request_id}")
            trace_event = collector.build_trace_event(sink=sink)
            with contextlib.suppress(Exception):
                await asyncio.shield(sink.finalize_trace(trace_event))
            cancel_event_payload = {
                "type": "cancelled",
                "request_id": active_request_id,
                "thread_id": active_thread_id,
                "message": "已停止本次查询",
                "trace": trace_event,
            }
            yield f"data: {json.dumps(cancel_event_payload, ensure_ascii=False, default=str)}\n\n"
        except SQLGuardError as e:
            emitted_error = True
            collector.outcome = "blocked"
            collector.degraded_nodes = list(degraded_nodes)
            logger.warning(f"查询被 SQL 安全策略拦截：{e.detail}")
            error = {
                "type": "error",
                "error_category": "sql_guard",
                "message": e.user_message,
                "trace": collector.build_trace_event(sink=sink),
            }
            yield f"data: {json.dumps(error, ensure_ascii=False, default=str)}\n\n"
        except LLMGatewayError as e:
            emitted_error = True
            collector.outcome = "error"
            collector.degraded_nodes = list(degraded_nodes)
            logger.error(f"LLM 网关异常 ({e.error_category})：{e.detail}")
            error = {
                "type": "error",
                "error_category": e.error_category,
                "message": e.user_message,
                "trace": collector.build_trace_event(sink=sink),
            }
            yield f"data: {json.dumps(error, ensure_ascii=False, default=str)}\n\n"
        except Exception:
            emitted_error = True
            collector.outcome = "error"
            collector.degraded_nodes = list(degraded_nodes)
            logger.exception("问数查询执行异常")
            error = {
                "type": "error",
                "error_category": "internal_error",
                "message": "查询执行失败，请稍后重试或调整问题表述",
                "trace": collector.build_trace_event(sink=sink),
            }
            yield f"data: {json.dumps(error, ensure_ascii=False, default=str)}\n\n"
        finally:
            stop_watcher.set()
            if watcher_task is not None and not watcher_task.done():
                watcher_task.cancel()
                with contextlib.suppress(BaseException):
                    await watcher_task
            cancellation_registry.unregister(active_request_id)
            if emitted_error and not cancelled_handled:
                with contextlib.suppress(Exception):
                    await asyncio.shield(
                        sink.finalize_trace(collector.build_trace_event(sink=sink))
                    )
            node_ctx_var.reset(node_token)
            thread_id_ctx_var.reset(thread_token)
            trace_id_ctx_var.reset(trace_token)
            request_id_ctx_var.reset(req_token)
