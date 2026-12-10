"""
问数查询服务

负责把 API 层传入的自然语言问题转换成一次 LangGraph 工作流执行：
- 加载最近 N 轮有效成功历史摘要，支持多轮上下文改写与双路由
- 创建与更新业务会话轮次明细（running/clarifying/succeeded/answered/rejected/cancelled/error）
- 消费 graph.astream 流式输出并支持全链路真中断取消与观测隔离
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
from app.agent.state import ConversationTurnSummary, DataAgentState
from app.conf.app_config import app_config
from app.core.cancellation import cancellation_registry
from app.core.context import (
    active_prompt_ctx_var,
    node_ctx_var,
    request_id_ctx_var,
    thread_id_ctx_var,
    trace_id_ctx_var,
    user_id_ctx_var,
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
from app.repositories.mysql.meta.conversation_repository import (
    ConversationRepositoryProtocol,
    to_json_safe,
)
from app.repositories.mysql.meta.meta_mysql_repository import MetaMySQLRepository
from app.repositories.qdrant.column_qdrant_repository import ColumnQdrantRepository
from app.repositories.qdrant.metric_qdrant_repository import MetricQdrantRepository
from app.services.conversation_service import thread_execution_guard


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
        conversation_repository: ConversationRepositoryProtocol | None = None,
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
        self.conversation_repository = conversation_repository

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
                    logger.info(
                        f"检测到客户端断连，触发请求取消: request_id={request_id}"
                    )
                    cancellation_registry.cancel(request_id)
                    return
                await asyncio.sleep(0.3)
        except asyncio.CancelledError:
            raise
        except Exception:
            return

    async def ensure_thread_available(self, thread_id: str, user_id: str) -> str | None:
        """校验会话归属权与数据库侧运行态，返回冲突/无权原因（None 表示可放行）"""
        if self.conversation_repository is None:
            return None
        existing_conv = await self.conversation_repository.get_conversation(thread_id)
        if existing_conv is not None and existing_conv["user_id"] != user_id:
            return "forbidden"
        if await self.conversation_repository.has_running_turn(thread_id):
            return "conflict"
        return None

    async def _safe_persist_turn_update(self, request_id: str, **fields: Any) -> None:
        if self.conversation_repository is None:
            return
        try:
            await self.conversation_repository.update_turn(request_id, **fields)
        except Exception as exc:
            logger.warning(f"更新会话轮次失败（已降级）: {exc}")

    async def query(
        self,
        query: str,
        *,
        thread_id: str | None = None,
        is_clarification_reply: bool = False,
        request_id: str | None = None,
        request: Request | None = None,
        user_id: str = "anonymous",
        release_thread_guard: bool = False,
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
        user_token = user_id_ctx_var.set(user_id)
        prompt_token = active_prompt_ctx_var.set(None)

        sink: ObservabilitySink = (
            self.observability_sink or get_default_observability_sink()
        )
        collector = RequestTraceCollector(
            request_id=active_request_id,
            trace_id=active_trace_id,
            thread_id=active_thread_id,
            user_id=user_id,
        )
        callbacks: list[Any] = [collector]
        try:
            if sink.is_enabled():
                langfuse_handler = sink.get_langfuse_handler(
                    trace_id=active_trace_id,
                    session_id=active_thread_id,
                    user_id=user_id,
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
        request_deadline = time.monotonic() + float(app_config.llm.request_deadline_sec)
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

        # 持久化初始化：创建会话与 running 状态轮次
        turn_created = False
        recent_turns: list[dict[str, Any]] = []
        if self.conversation_repository is not None:
            try:
                await self.conversation_repository.ensure_conversation(
                    active_thread_id, user_id, title_hint=query
                )
                if not is_clarification_reply:
                    recent_turns = (
                        await self.conversation_repository.get_recent_succeeded_turns(
                            active_thread_id, limit=5
                        )
                    )
                await self.conversation_repository.create_turn(
                    thread_id=active_thread_id,
                    request_id=active_request_id,
                    trace_id=active_trace_id,
                    user_query=query,
                    status="running",
                )
                turn_created = True
            except Exception as exc:
                logger.warning(f"初始化会话持久化失败（已降级）: {exc}")

        emitted_error = False
        cancelled_handled = False
        steps_collected: list[dict[str, Any]] = []
        rewritten_query: str | None = None
        summary_chunks: list[str] = []
        logic_card_data: dict[str, Any] | None = None
        column_meta_data: list[dict[str, Any]] | None = None
        warnings_data: list[dict[str, Any]] | None = None
        result_rows_data: list[dict[str, Any]] | None = None
        clarify_payload: dict[str, Any] | None = None
        direct_message: str | None = None
        suggestions_data: list[str] | None = None
        reject_reason: str | None = None

        try:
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
                history_summaries: list[ConversationTurnSummary] = []
                previous_sql: str | None = None
                previous_metrics: list[str] = []
                previous_rows: list[dict[str, Any]] | None = None

                for t in recent_turns:
                    preview = t.get("result_preview_json")
                    rows_in_preview = (
                        preview.get("rows", [])
                        if isinstance(preview, dict)
                        else (preview if isinstance(preview, list) else [])
                    )
                    lc = t.get("logic_card_json") or {}
                    metrics_used = [
                        m.get("name")
                        for m in (lc.get("metrics") or [])
                        if isinstance(m, dict) and m.get("name")
                    ]
                    history_summaries.append(
                        ConversationTurnSummary(
                            turn_index=int(t.get("turn_index") or 0),
                            user_query=str(t.get("user_query") or ""),
                            rewritten_query=str(
                                t.get("rewritten_query") or t.get("user_query") or ""
                            ),
                            intent=str(t.get("intent") or "data_query"),
                            metrics_used=metrics_used,
                            sql=str(t.get("final_sql") or ""),
                            result_preview=rows_in_preview[:20],
                            row_count=len(rows_in_preview),
                        )
                    )
                if history_summaries:
                    last_turn = recent_turns[-1]
                    previous_sql = last_turn.get("final_sql")
                    last_lc = last_turn.get("logic_card_json") or {}
                    previous_metrics = [
                        m.get("name")
                        for m in (last_lc.get("metrics") or [])
                        if isinstance(m, dict) and m.get("name")
                    ]
                    last_preview = last_turn.get("result_preview_json")
                    if isinstance(last_preview, dict):
                        previous_rows = last_preview.get("rows")
                    elif isinstance(last_preview, list):
                        previous_rows = last_preview

                graph_input = DataAgentState(
                    query=query,
                    original_query=query,
                    conversation_history=history_summaries,
                    previous_sql=previous_sql,
                    previous_metrics=previous_metrics,
                    previous_result_rows=previous_rows,
                    # 非澄清入口显式重置上一轮可能残留的澄清、报错和重试状态
                    clarification_round=0,
                    clarification_history=[],
                    clarification_question="",
                    clarification_options=[],
                    clarification_source="",
                    error=None,
                    retry_count=0,
                    direct_response="",
                    sql="",
                    summary_text="",
                )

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
                        ev_type = enriched.get("type")
                        if ev_type == "progress":
                            steps_collected = [
                                s
                                for s in steps_collected
                                if s.get("step") != enriched.get("step")
                            ]
                            steps_collected.append(enriched)
                        elif ev_type == "result" and isinstance(
                            enriched.get("data"), list
                        ):
                            result_rows_data = to_json_safe(enriched["data"])
                        elif ev_type == "logic_card":
                            logic_card_data = enriched.get("logic_card")
                            column_meta_data = enriched.get("column_meta")
                            warnings_data = enriched.get("warnings")
                        elif ev_type == "summary_delta":
                            summary_chunks.append(str(enriched.get("delta", "")))
                        elif ev_type == "summary_done":
                            summary_chunks = [str(enriched.get("summary", ""))]
                        elif ev_type == "answer":
                            direct_message = enriched.get("message")
                            suggestions_data = enriched.get("suggestions")
                        elif ev_type == "reject":
                            direct_message = enriched.get("message")
                            reject_reason = enriched.get("reason")
                            suggestions_data = enriched.get("suggestions")

                        yield f"data: {json.dumps(enriched, ensure_ascii=False, default=str)}\n\n"
                    elif mode == "updates" and isinstance(payload, dict):
                        for _node_name, node_out in payload.items():
                            if isinstance(node_out, dict):
                                if "intent" in node_out:
                                    collector.intent = node_out["intent"]
                                if "query" in node_out and node_out["query"]:
                                    rewritten_query = str(node_out["query"])
                                if "sql" in node_out and node_out["sql"]:
                                    collector.sql = node_out["sql"]
                        interrupts = payload.get("__interrupt__")
                        if interrupts:
                            collector.outcome = "clarifying"
                            info = getattr(interrupts[0], "value", interrupts[0])
                            clarify_payload = {
                                "type": "clarify",
                                "thread_id": active_thread_id,
                                "question": info.get("question", ""),
                                "options": info.get("options", []),
                                "round": info.get("round", 1),
                                "max_rounds": info.get("max_rounds", 2),
                            }
                            yield f"data: {json.dumps(clarify_payload, ensure_ascii=False, default=str)}\n\n"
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

            if turn_created:
                final_status = (
                    "clarifying"
                    if collector.outcome == "clarifying"
                    else (
                        "rejected"
                        if str(collector.outcome).startswith("rejected")
                        else (
                            "answered"
                            if collector.outcome == "answered"
                            else "succeeded"
                        )
                    )
                )
                preview_payload: dict[str, Any] | None = None
                if (
                    result_rows_data is not None
                    or column_meta_data is not None
                    or warnings_data is not None
                    or clarify_payload is not None
                    or direct_message is not None
                ):
                    preview_payload = {
                        "rows": (result_rows_data or [])[:100],
                        "column_meta": column_meta_data or [],
                        "warnings": warnings_data or [],
                        "clarify": clarify_payload,
                        "message": direct_message,
                        "reject_reason": reject_reason,
                        "suggestions": suggestions_data or [],
                    }
                await self._safe_persist_turn_update(
                    active_request_id,
                    rewritten_query=rewritten_query,
                    intent=collector.intent,
                    status=final_status,
                    final_sql=collector.sql,
                    logic_card_json=logic_card_data,
                    summary_text="".join(summary_chunks) or direct_message,
                    result_preview_json=preview_payload,
                    steps_json=steps_collected,
                    trace_json=trace_event,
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
            if turn_created:
                with contextlib.suppress(Exception):
                    await asyncio.shield(
                        self._safe_persist_turn_update(
                            active_request_id,
                            intent=collector.intent,
                            status="cancelled",
                            steps_json=steps_collected,
                            trace_json=trace_event,
                        )
                    )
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
            trace_event = collector.build_trace_event(sink=sink)
            if turn_created:
                await self._safe_persist_turn_update(
                    active_request_id,
                    intent=collector.intent,
                    status="error",
                    summary_text=e.user_message,
                    steps_json=steps_collected,
                    trace_json=trace_event,
                )
            error = {
                "type": "error",
                "error_category": "sql_guard",
                "message": e.user_message,
                "trace": trace_event,
            }
            yield f"data: {json.dumps(error, ensure_ascii=False, default=str)}\n\n"
        except LLMGatewayError as e:
            emitted_error = True
            collector.outcome = "error"
            collector.degraded_nodes = list(degraded_nodes)
            logger.error(f"LLM 网关异常 ({e.error_category})：{e.detail}")
            trace_event = collector.build_trace_event(sink=sink)
            if turn_created:
                await self._safe_persist_turn_update(
                    active_request_id,
                    intent=collector.intent,
                    status="error",
                    summary_text=e.user_message,
                    steps_json=steps_collected,
                    trace_json=trace_event,
                )
            error = {
                "type": "error",
                "error_category": e.error_category,
                "message": e.user_message,
                "trace": trace_event,
            }
            yield f"data: {json.dumps(error, ensure_ascii=False, default=str)}\n\n"
        except Exception:
            emitted_error = True
            collector.outcome = "error"
            collector.degraded_nodes = list(degraded_nodes)
            logger.exception("问数查询执行异常")
            trace_event = collector.build_trace_event(sink=sink)
            if turn_created:
                await self._safe_persist_turn_update(
                    active_request_id,
                    intent=collector.intent,
                    status="error",
                    summary_text="查询执行失败，请稍后重试或调整问题表述",
                    steps_json=steps_collected,
                    trace_json=trace_event,
                )
            error = {
                "type": "error",
                "error_category": "internal_error",
                "message": "查询执行失败，请稍后重试或调整问题表述",
                "trace": trace_event,
            }
            yield f"data: {json.dumps(error, ensure_ascii=False, default=str)}\n\n"
        finally:
            stop_watcher.set()
            if watcher_task is not None and not watcher_task.done():
                watcher_task.cancel()
                with contextlib.suppress(BaseException):
                    await watcher_task
            cancellation_registry.unregister(active_request_id)
            if release_thread_guard:
                thread_execution_guard.release(active_thread_id)
            if emitted_error and not cancelled_handled:
                with contextlib.suppress(Exception):
                    await asyncio.shield(
                        sink.finalize_trace(collector.build_trace_event(sink=sink))
                    )
            active_prompt_ctx_var.reset(prompt_token)
            user_id_ctx_var.reset(user_token)
            node_ctx_var.reset(node_token)
            thread_id_ctx_var.reset(thread_token)
            trace_id_ctx_var.reset(trace_token)
            request_id_ctx_var.reset(req_token)
