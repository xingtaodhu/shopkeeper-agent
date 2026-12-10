"""
LLMOps 可观测性核心模块

提供：
1. RequestTraceCollector (AsyncCallbackHandler)：本地轻量追踪，采集节点耗时、LLM 调用次数与 Token 用量。
2. ObservabilitySink 协议与 NullObservabilitySink / LangfuseObservabilitySink：
   通过原生 langchain_core AsyncCallbackHandler 桥接 Langfuse 主客户端，
   支持开关式接入 Langfuse，任何异常或未配置场景均静默降级，不阻塞主链路。
"""

from __future__ import annotations

import asyncio
import time
from datetime import datetime, timezone
from typing import Any, Protocol

from langchain_core.callbacks import AsyncCallbackHandler
from langchain_core.messages import BaseMessage
from langchain_core.outputs import LLMResult

from app.conf.app_config import app_config
from app.core.context import active_prompt_ctx_var, node_ctx_var, truncate_text
from app.core.log import logger


class ObservabilitySink(Protocol):
    """可观测性上报后端抽象"""

    def is_enabled(self) -> bool: ...

    def build_trace_url(self, trace_id: str) -> str | None: ...

    def get_langfuse_client(self) -> Any | None: ...

    def get_langfuse_handler(
        self,
        *,
        trace_id: str,
        session_id: str,
        user_id: str | None = None,
        metadata: dict[str, Any] | None = None,
        tags: list[str] | None = None,
    ) -> Any | None: ...

    async def finalize_trace(self, trace_summary: dict[str, Any]) -> None: ...

    async def record_score(
        self,
        *,
        trace_id: str,
        name: str,
        value: float,
        comment: str | None = None,
    ) -> None: ...


class NullObservabilitySink:
    """默认空实现：Langfuse 关闭或不可用时使用"""

    def is_enabled(self) -> bool:
        return False

    def build_trace_url(self, trace_id: str) -> str | None:
        return None

    def get_langfuse_client(self) -> Any | None:
        return None

    def get_langfuse_handler(
        self,
        *,
        trace_id: str,
        session_id: str,
        user_id: str | None = None,
        metadata: dict[str, Any] | None = None,
        tags: list[str] | None = None,
    ) -> Any | None:
        return None

    async def finalize_trace(self, trace_summary: dict[str, Any]) -> None:
        return None

    async def record_score(
        self,
        *,
        trace_id: str,
        name: str,
        value: float,
        comment: str | None = None,
    ) -> None:
        return None


def _extract_llm_usage(response: LLMResult) -> dict[str, int] | None:
    """从 LangChain LLMResult 提取 Langfuse v2 兼容的 usage 字典"""
    for gen_list in response.generations:
        for gen in gen_list:
            msg = getattr(gen, "message", None)
            usage = getattr(msg, "usage_metadata", None) if msg else None
            if isinstance(usage, dict):
                return {
                    "input": int(usage.get("input_tokens", 0) or 0),
                    "output": int(usage.get("output_tokens", 0) or 0),
                    "total": int(usage.get("total_tokens", 0) or 0),
                }
    llm_output = response.llm_output or {}
    token_usage = llm_output.get("token_usage") or {}
    if isinstance(token_usage, dict) and token_usage:
        return {
            "input": int(token_usage.get("prompt_tokens", 0) or 0),
            "output": int(token_usage.get("completion_tokens", 0) or 0),
            "total": int(token_usage.get("total_tokens", 0) or 0),
        }
    return None


def _extract_llm_output_text(response: LLMResult) -> str:
    texts: list[str] = []
    for gen_list in response.generations:
        for gen in gen_list:
            msg = getattr(gen, "message", None)
            if msg is not None and getattr(msg, "content", None):
                texts.append(str(msg.content))
            elif getattr(gen, "text", None):
                texts.append(str(gen.text))
    return "\n".join(texts)


class _LangfuseBridgeHandler(AsyncCallbackHandler):
    """基于 langchain_core AsyncCallbackHandler 的 Langfuse Generation 桥接器"""

    def __init__(self, trace: Any) -> None:
        super().__init__()
        self._trace = trace
        self._runs: dict[str, Any] = {}

    @staticmethod
    def _get_active_prompt() -> Any | None:
        prompt_obj = active_prompt_ctx_var.get()
        if prompt_obj is None or getattr(prompt_obj, "is_fallback", False):
            return None
        return prompt_obj

    async def on_chat_model_start(
        self,
        serialized: dict[str, Any],
        messages: list[list[BaseMessage]],
        *,
        run_id: Any,
        **kwargs: Any,
    ) -> None:
        try:
            node_name = node_ctx_var.get()
            name = f"llm:{node_name}" if node_name not in ("", "-") else "llm_call"
            inv_params = kwargs.get("invocation_params") or {}
            model_name = (
                inv_params.get("model_name")
                or inv_params.get("model")
                or app_config.llm.model_name
            )
            formatted_input = [
                [
                    {
                        "role": getattr(m, "type", "user"),
                        "content": truncate_text(
                            m.content, app_config.observability.log_max_text_length
                        ),
                    }
                    for m in batch
                ]
                for batch in messages
            ]
            gen = self._trace.generation(
                name=name,
                model=model_name,
                input=formatted_input,
                start_time=datetime.now(timezone.utc),
                prompt=self._get_active_prompt(),
            )
            self._runs[str(run_id)] = gen
        except Exception as exc:
            logger.warning(f"Langfuse 记录 chat_model_start 失败（已忽略）: {exc}")

    async def on_llm_start(
        self,
        serialized: dict[str, Any],
        prompts: list[str],
        *,
        run_id: Any,
        **kwargs: Any,
    ) -> None:
        try:
            node_name = node_ctx_var.get()
            name = f"llm:{node_name}" if node_name not in ("", "-") else "llm_call"
            inv_params = kwargs.get("invocation_params") or {}
            model_name = (
                inv_params.get("model_name")
                or inv_params.get("model")
                or app_config.llm.model_name
            )
            formatted_input = [
                truncate_text(p, app_config.observability.log_max_text_length)
                for p in prompts
            ]
            gen = self._trace.generation(
                name=name,
                model=model_name,
                input=formatted_input,
                start_time=datetime.now(timezone.utc),
                prompt=self._get_active_prompt(),
            )
            self._runs[str(run_id)] = gen
        except Exception as exc:
            logger.warning(f"Langfuse 记录 llm_start 失败（已忽略）: {exc}")

    async def on_llm_end(
        self, response: LLMResult, *, run_id: Any, **kwargs: Any
    ) -> None:
        gen = self._runs.pop(str(run_id), None)
        if gen is None:
            return
        try:
            output_text = truncate_text(
                _extract_llm_output_text(response),
                app_config.observability.log_max_text_length,
            )
            usage = _extract_llm_usage(response)
            gen.end(
                output=output_text,
                end_time=datetime.now(timezone.utc),
                usage=usage,
            )
        except Exception as exc:
            logger.warning(f"Langfuse 记录 llm_end 失败（已忽略）: {exc}")

    async def on_llm_error(
        self, error: BaseException, *, run_id: Any, **kwargs: Any
    ) -> None:
        gen = self._runs.pop(str(run_id), None)
        if gen is None:
            return
        try:
            if isinstance(error, asyncio.CancelledError):
                gen.end(
                    level="DEFAULT",
                    status_message="cancelled",
                    end_time=datetime.now(timezone.utc),
                )
            else:
                gen.end(
                    level="ERROR",
                    status_message=str(error),
                    end_time=datetime.now(timezone.utc),
                )
        except Exception as exc:
            logger.warning(f"Langfuse 记录 llm_error 失败（已忽略）: {exc}")


class LangfuseObservabilitySink:
    """Langfuse 开关式可观测性上报器，异常时静默降级"""

    def __init__(self) -> None:
        cfg = app_config.observability.langfuse
        self._enabled = bool(cfg.enabled and cfg.public_key and cfg.secret_key)
        self._host = cfg.host.rstrip("/") if cfg.host else ""
        self._trace_url_base = (
            cfg.trace_url_base.rstrip("/") if cfg.trace_url_base else ""
        )
        self._client: Any | None = None
        self._traces: dict[str, Any] = {}
        if self._enabled:
            try:
                from langfuse import Langfuse

                self._client = Langfuse(
                    public_key=cfg.public_key,
                    secret_key=cfg.secret_key,
                    host=self._host or None,
                )
            except Exception as exc:
                logger.warning(f"Langfuse 初始化失败，已静默降级: {exc}")
                self._enabled = False

    def is_enabled(self) -> bool:
        return self._enabled

    def get_langfuse_client(self) -> Any | None:
        if not self._enabled:
            return None
        return self._client

    def build_trace_url(self, trace_id: str) -> str | None:
        if not self._enabled:
            return None
        if self._trace_url_base:
            return f"{self._trace_url_base}/{trace_id}"
        return f"{self._host}/trace/{trace_id}" if self._host else None

    def get_langfuse_handler(
        self,
        *,
        trace_id: str,
        session_id: str,
        user_id: str | None = None,
        metadata: dict[str, Any] | None = None,
        tags: list[str] | None = None,
    ) -> Any | None:
        if not self._enabled or self._client is None:
            return None
        try:
            meta = dict(metadata or {})
            user_input = meta.pop("query", None)
            resolved_user_id = (user_id or "").strip() or None
            trace = self._client.trace(
                id=trace_id,
                name="shopkeeper-query",
                user_id=resolved_user_id,
                session_id=session_id,
                input=user_input,
                metadata=meta,
                tags=tags or [],
            )
            self._traces[trace_id] = trace
            return _LangfuseBridgeHandler(trace)
        except Exception as exc:
            logger.warning(f"创建 Langfuse Trace 失败，已降级: {exc}")
            return None

    async def finalize_trace(self, trace_summary: dict[str, Any]) -> None:
        if not self._enabled or self._client is None:
            return
        try:
            trace_id = trace_summary.get("trace_id")
            trace = self._traces.pop(str(trace_id), None) if trace_id else None
            if trace is not None:
                trace.update(
                    output={
                        "intent": trace_summary.get("intent"),
                        "outcome": trace_summary.get("outcome"),
                        "sql": trace_summary.get("sql"),
                        "total_duration_ms": trace_summary.get("total_duration_ms"),
                        "token_usage": trace_summary.get("token_usage"),
                    },
                    metadata={
                        "request_id": trace_summary.get("request_id"),
                        "node_timings": trace_summary.get("node_timings"),
                        "llm_calls": trace_summary.get("llm_calls"),
                    },
                    tags=[
                        t
                        for t in (
                            trace_summary.get("intent"),
                            trace_summary.get("outcome"),
                        )
                        if t
                    ],
                )
            self._client.flush()
        except Exception as exc:
            logger.warning(f"Langfuse flush 失败（已忽略）: {exc}")

    async def record_score(
        self,
        *,
        trace_id: str,
        name: str,
        value: float,
        comment: str | None = None,
    ) -> None:
        if not self._enabled or self._client is None:
            return
        try:
            self._client.score(
                trace_id=trace_id,
                name=name,
                value=value,
                comment=comment,
            )
            self._client.flush()
        except Exception as exc:
            logger.warning(f"Langfuse score 上报失败（已忽略）: {exc}")


class RequestTraceCollector(AsyncCallbackHandler):
    """本地轻量追踪采集器：统计单次请求的 Token 消耗、LLM 调用次数与节点耗时"""

    def __init__(
        self,
        *,
        request_id: str,
        trace_id: str,
        thread_id: str,
        user_id: str | None = None,
    ) -> None:
        super().__init__()
        self.request_id = request_id
        self.trace_id = trace_id
        self.thread_id = thread_id
        self.user_id = user_id
        self.started_at = time.perf_counter()
        self.llm_calls = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.total_tokens = 0
        self.node_timings: dict[str, int] = {}
        self._running_steps: dict[str, float] = {}
        self.intent: str | None = None
        self.sql: str | None = None
        self.outcome: str = "completed"
        self.degraded_nodes: list[str] = []

    def record_step_event(self, payload: dict[str, Any]) -> dict[str, Any]:
        """拦截 progress 事件计算节点耗时，并捕获语义事件"""
        event_type = payload.get("type")
        if event_type == "progress":
            step = str(payload.get("step", ""))
            status = payload.get("status")
            now = time.perf_counter()
            if status == "running":
                self._running_steps[step] = now
                return payload
            if status in ("success", "error"):
                started = self._running_steps.pop(step, None)
                duration_ms = int(round((now - started) * 1000)) if started else 0
                self.node_timings[step] = duration_ms
                return {**payload, "duration_ms": duration_ms}
        elif event_type == "answer":
            self.intent = self.intent or "chat_or_help"
            self.outcome = "answered"
        elif event_type == "reject":
            self.outcome = f"rejected:{payload.get('reason', 'unknown')}"
        elif event_type == "result":
            self.intent = self.intent or "data_query"
            self.outcome = "succeeded"
        return payload

    async def on_llm_end(self, response: LLMResult, **kwargs: Any) -> None:
        self.llm_calls += 1
        for gen_list in response.generations:
            for gen in gen_list:
                msg = getattr(gen, "message", None)
                usage = getattr(msg, "usage_metadata", None) if msg else None
                if isinstance(usage, dict):
                    self.prompt_tokens += int(usage.get("input_tokens", 0) or 0)
                    self.completion_tokens += int(usage.get("output_tokens", 0) or 0)
                    self.total_tokens += int(usage.get("total_tokens", 0) or 0)
                    return
        llm_output = response.llm_output or {}
        token_usage = llm_output.get("token_usage") or {}
        if isinstance(token_usage, dict) and token_usage:
            self.prompt_tokens += int(token_usage.get("prompt_tokens", 0) or 0)
            self.completion_tokens += int(token_usage.get("completion_tokens", 0) or 0)
            self.total_tokens += int(token_usage.get("total_tokens", 0) or 0)

    def build_trace_event(
        self, *, sink: ObservabilitySink | None = None
    ) -> dict[str, Any]:
        total_ms = int(round((time.perf_counter() - self.started_at) * 1000))
        langfuse_url = sink.build_trace_url(self.trace_id) if sink else None
        return {
            "type": "trace",
            "request_id": self.request_id,
            "trace_id": self.trace_id,
            "thread_id": self.thread_id,
            "user_id": self.user_id,
            "intent": self.intent,
            "sql": self.sql,
            "outcome": self.outcome,
            "total_duration_ms": total_ms,
            "llm_calls": self.llm_calls,
            "token_usage": {
                "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens,
                "total_tokens": self.total_tokens,
            },
            "node_timings": dict(self.node_timings),
            "degraded_nodes": list(self.degraded_nodes),
            "langfuse_url": langfuse_url,
        }


_default_sink: ObservabilitySink | None = None


def get_default_observability_sink() -> ObservabilitySink:
    """获取默认观测后端（根据配置启用 Langfuse 或空实现）"""
    global _default_sink
    if _default_sink is None:
        if app_config.observability.langfuse.enabled:
            _default_sink = LangfuseObservabilitySink()
        else:
            _default_sink = NullObservabilitySink()
    return _default_sink
