"""
统一 LLM 韧性网关与 Embedding 批处理流控模块

提供：
1. 四层结构化输出防御栈（自适应协议 + Pydantic 业务域校验 + 1 次纠错重试 + 分级降级）
2. 分级超时与请求级 Deadline 控制
3. 错误分类（429/5xx/超时指数退避+Full Jitter 尊重 Retry-After；400/401/403 快速失败；CancelledError 绝不吞没）
4. 按 Provider 维护熔断器（Closed / Open / HalfOpen）与主备自动切换（实时推送 status_notice）
5. 进程内 LLM / Embedding 并发信号量保护与批量 Embedding 分片调用
"""

from __future__ import annotations

import asyncio
import json
import random
import re
import time
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from typing import Any, Literal, TypeVar

from langchain_core.messages import BaseMessage, HumanMessage
from pydantic import BaseModel, ValidationError

from app.conf.app_config import CircuitBreakerConfig, LLMProviderConfig, app_config
from app.core.log import logger

TModel = TypeVar("TModel", bound=BaseModel)

_JSON_FENCE_RE = re.compile(
    r"^\s*```(?:json)?\s*\n?(.*?)\n?```\s*$",
    re.IGNORECASE | re.DOTALL,
)


class LLMGatewayError(Exception):
    """LLM 网关统一异常基类，携带面向用户的分类错误码与提示文案"""

    def __init__(
        self,
        user_message: str,
        *,
        error_category: str = "llm_error",
        detail: str | None = None,
    ) -> None:
        self.user_message = user_message
        self.error_category = error_category
        self.detail = detail or user_message
        super().__init__(self.detail)


class LLMRateLimitError(LLMGatewayError):
    """429 限流异常"""

    def __init__(self, detail: str | None = None) -> None:
        super().__init__(
            "当前问数请求高峰，模型服务繁忙，请稍后重试",
            error_category="rate_limit",
            detail=detail,
        )


class LLMTimeoutError(LLMGatewayError):
    """调用超时或请求总预算耗尽异常"""

    def __init__(self, detail: str | None = None) -> None:
        super().__init__(
            "模型服务响应超时，请稍后重试或简化问题",
            error_category="timeout",
            detail=detail,
        )


class LLMAuthError(LLMGatewayError):
    """400/401/403 不可重试认证或参数异常"""

    def __init__(self, detail: str | None = None) -> None:
        super().__init__(
            "模型服务认证或请求参数异常，请联系管理员检查配置",
            error_category="auth_or_bad_request",
            detail=detail,
        )


class LLMSchemaError(LLMGatewayError):
    """结构化输出校验与纠错重试均耗尽异常"""

    def __init__(self, detail: str | None = None) -> None:
        super().__init__(
            "模型输出格式异常，多次校验未通过，请重试或调整问法",
            error_category="schema_error",
            detail=detail,
        )


@dataclass
class CircuitBreaker:
    """单 Provider 熔断器状态机（Closed -> Open -> HalfOpen）"""

    failure_threshold: int = 5
    recovery_timeout_sec: float = 30.0
    state: Literal["closed", "open", "half_open"] = "closed"
    consecutive_failures: int = 0
    opened_at: float = 0.0
    _half_open_probing: bool = field(default=False, repr=False)

    def allow_request(self, now: float | None = None) -> bool:
        current = time.monotonic() if now is None else now
        if self.state == "closed":
            return True
        if self.state == "open":
            if current - self.opened_at >= self.recovery_timeout_sec:
                self.state = "half_open"
                self._half_open_probing = True
                return True
            return False
        # half_open 状态一次只允许一个探测请求
        if not self._half_open_probing:
            self._half_open_probing = True
            return True
        return False

    def record_success(self) -> None:
        self.state = "closed"
        self.consecutive_failures = 0
        self._half_open_probing = False

    def record_failure(self, now: float | None = None) -> bool:
        """记录一次故障，若触发状态跃迁至 open 则返回 True"""
        current = time.monotonic() if now is None else now
        self._half_open_probing = False
        if self.state == "half_open":
            self.state = "open"
            self.opened_at = current
            self.consecutive_failures = self.failure_threshold
            return True
        self.consecutive_failures += 1
        if self.consecutive_failures >= self.failure_threshold:
            self.state = "open"
            self.opened_at = current
            return True
        return False


def _extract_status_code(exc: BaseException) -> int | None:
    for attr in ("status_code", "status"):
        val = getattr(exc, attr, None)
        if isinstance(val, int):
            return val
    response = getattr(exc, "response", None)
    if response is not None:
        code = getattr(response, "status_code", None)
        if isinstance(code, int):
            return code
    return None


def _extract_retry_after(exc: BaseException) -> float | None:
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None) if response is not None else None
    if headers is None:
        headers = getattr(exc, "headers", None)
    if not headers:
        return None
    raw = None
    if hasattr(headers, "get"):
        raw = headers.get("Retry-After") or headers.get("retry-after")
    if raw is None:
        return None
    try:
        val = float(raw)
        return max(0.0, val)
    except TypeError, ValueError:
        return None


def _classify_exception(exc: BaseException) -> tuple[str, bool]:
    """返回 (错误类别, 是否可重试)"""
    if isinstance(exc, asyncio.CancelledError):
        raise exc
    if isinstance(exc, (asyncio.TimeoutError, TimeoutError)):
        return "timeout", True

    status_code = _extract_status_code(exc)
    if status_code in (400, 401, 403, 404, 422):
        return "auth", False
    if status_code == 429:
        return "rate_limit", True
    if status_code is not None and 500 <= status_code < 600:
        return "server_error", True

    exc_name = type(exc).__name__.lower()
    msg = str(exc).lower()
    if any(k in exc_name for k in ("authentication", "permission", "badrequest")):
        return "auth", False
    if "429" in msg or "rate limit" in msg or "ratelimit" in exc_name:
        return "rate_limit", True
    if "timeout" in exc_name or "timed out" in msg:
        return "timeout", True
    if "connection" in exc_name or "connect" in msg or "502" in msg or "503" in msg:
        return "connection", True
    if "401" in msg or "403" in msg or "400" in msg:
        return "auth", False
    return "unknown", False


def _extract_json_payload(raw_text: str) -> Any:
    cleaned = raw_text.strip()
    fence_match = _JSON_FENCE_RE.match(cleaned)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    try:
        return json.loads(cleaned)
    except Exception:
        pass

    obj_start = cleaned.find("{")
    obj_end = cleaned.rfind("}")
    arr_start = cleaned.find("[")
    arr_end = cleaned.rfind("]")

    candidates: list[str] = []
    if (
        arr_start != -1
        and arr_end > arr_start
        and (obj_start == -1 or arr_start < obj_start)
    ):
        candidates.append(cleaned[arr_start : arr_end + 1])
    if obj_start != -1 and obj_end > obj_start:
        candidates.append(cleaned[obj_start : obj_end + 1])
    if arr_start != -1 and arr_end > arr_start:
        candidates.append(cleaned[arr_start : arr_end + 1])

    for cand in candidates:
        try:
            return json.loads(cand)
        except Exception:
            continue
    raise ValueError(f"模型输出不是合法 JSON：{cleaned[:200]}")


def _emit_status_notice(
    stream_writer: Callable[[Any], None] | None, message: str
) -> None:
    if stream_writer is None:
        return
    try:
        stream_writer({"type": "status_notice", "message": message})
    except Exception:
        pass


@dataclass
class ProviderEntry:
    """网关内部持有的单个模型通道条目"""

    config: LLMProviderConfig
    fast_model: Any
    strong_model: Any
    breaker: CircuitBreaker

    def model_for_tier(self, tier: str) -> Any:
        return self.strong_model if tier == "strong" else self.fast_model

    def timeout_for_tier(self, tier: str) -> float:
        return (
            float(self.config.timeout_sec.strong)
            if tier == "strong"
            else float(self.config.timeout_sec.fast)
        )


class LLMGateway:
    """统一大模型调用网关"""

    def __init__(
        self,
        providers: list[ProviderEntry],
        *,
        max_concurrency: int = 12,
        default_structured_output_mode: str = "json_mode",
        request_deadline_sec: float = 90.0,
    ) -> None:
        if not providers:
            raise ValueError("LLMGateway 至少需要一个可用 Provider")
        self.providers = providers
        self.semaphore = asyncio.Semaphore(max(1, int(max_concurrency)))
        self.default_structured_output_mode = default_structured_output_mode
        self.request_deadline_sec = request_deadline_sec

    @classmethod
    def from_model(
        cls,
        model: Any,
        *,
        name: str = "injected",
        fast_timeout_sec: float = 15.0,
        strong_timeout_sec: float = 35.0,
        max_retries: int = 2,
        max_concurrency: int = 12,
        structured_output_mode: str = "json_mode",
        failure_threshold: int = 5,
        recovery_timeout_sec: float = 30.0,
    ) -> LLMGateway:
        from app.conf.app_config import LLMTimeoutConfig

        cfg = LLMProviderConfig(
            name=name,
            enabled=True,
            max_retries=max_retries,
            structured_output_mode=structured_output_mode,
            timeout_sec=LLMTimeoutConfig(
                fast=fast_timeout_sec,
                strong=strong_timeout_sec,
            ),
            circuit_breaker=CircuitBreakerConfig(
                failure_threshold=failure_threshold,
                recovery_timeout_sec=recovery_timeout_sec,
            ),
        )
        entry = ProviderEntry(
            config=cfg,
            fast_model=model,
            strong_model=model,
            breaker=CircuitBreaker(
                failure_threshold=failure_threshold,
                recovery_timeout_sec=recovery_timeout_sec,
            ),
        )
        return cls(
            [entry],
            max_concurrency=max_concurrency,
            default_structured_output_mode=structured_output_mode,
        )

    def _effective_timeout(self, base_timeout: float, deadline: float | None) -> float:
        if deadline is None:
            return base_timeout
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise LLMTimeoutError("整次请求超时预算已耗尽")
        return min(base_timeout, remaining)

    def _compute_backoff(
        self, attempt: int, exc: BaseException, deadline: float | None
    ) -> float:
        retry_after = _extract_retry_after(exc)
        if retry_after is not None:
            delay = retry_after
        else:
            cap = min(8.0, 0.5 * (2**attempt))
            delay = random.uniform(0.1, cap)
        if deadline is not None:
            remaining = max(0.0, deadline - time.monotonic() - 0.05)
            delay = min(delay, remaining)
        return max(0.0, delay)

    async def _invoke_with_resilience(
        self,
        *,
        tier: str,
        call_fn: Callable[[Any, float, ProviderEntry], Any],
        deadline: float | None = None,
        stream_writer: Callable[[Any], None] | None = None,
    ) -> Any:
        last_error: BaseException | None = None
        last_category = "llm_error"
        active_candidates = [p for p in self.providers if p.breaker.allow_request()]
        if not active_candidates:
            # 所有熔断器均在冷却期时，回退第一个 Provider 做最终尝试避免彻底饿死
            active_candidates = [self.providers[0]]

        for idx, provider in enumerate(active_candidates):
            if idx > 0:
                _emit_status_notice(
                    stream_writer,
                    f"主模型通道异常，已自动切换至备用通道（{provider.config.name}）重试…",
                )
            model = provider.model_for_tier(tier)
            base_timeout = provider.timeout_for_tier(tier)
            max_retries = max(0, int(provider.config.max_retries))

            for attempt in range(max_retries + 1):
                timeout = self._effective_timeout(base_timeout, deadline)
                try:
                    async with self.semaphore:
                        result = await asyncio.wait_for(
                            call_fn(model, timeout, provider),
                            timeout=timeout,
                        )
                    provider.breaker.record_success()
                    return result
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    category, retryable = _classify_exception(exc)
                    last_error = exc
                    last_category = category
                    if not retryable:
                        raise LLMAuthError(detail=str(exc)) from exc

                    if attempt < max_retries:
                        delay = self._compute_backoff(attempt, exc, deadline)
                        if category == "rate_limit":
                            _emit_status_notice(
                                stream_writer,
                                "当前请求高峰，正在自动退避重试…",
                            )
                        else:
                            _emit_status_notice(
                                stream_writer,
                                "模型响应波动，正在自动重试…",
                            )
                        if delay > 0:
                            await asyncio.sleep(delay)
                    else:
                        tripped = provider.breaker.record_failure()
                        if tripped:
                            logger.warning(
                                f"Provider '{provider.config.name}' 连续故障触发熔断 (Open)"
                            )

        if last_category == "rate_limit":
            raise LLMRateLimitError(detail=str(last_error)) from last_error
        if last_category == "timeout":
            raise LLMTimeoutError(detail=str(last_error)) from last_error
        raise LLMGatewayError(
            "模型服务暂时不可用，请稍后重试",
            error_category=last_category,
            detail=str(last_error),
        ) from last_error

    async def text_invoke(
        self,
        prompt_text: str,
        *,
        tier: str = "fast",
        deadline: float | None = None,
        stream_writer: Callable[[Any], None] | None = None,
        callbacks: list[Any] | None = None,
    ) -> str:
        """执行普通文本调用（含超时、退避、熔断与主备切换）"""

        async def _call(model: Any, _timeout: float, _provider: ProviderEntry) -> str:
            config = {"callbacks": callbacks} if callbacks else None
            msg = await model.ainvoke(prompt_text, config=config)
            if isinstance(msg, BaseMessage):
                return str(msg.content)
            return str(getattr(msg, "content", msg))

        return await self._invoke_with_resilience(
            tier=tier,
            call_fn=_call,
            deadline=deadline,
            stream_writer=stream_writer,
        )

    async def stream_text_invoke(
        self,
        prompt_text: str,
        *,
        tier: str = "fast",
        deadline: float | None = None,
        stream_writer: Callable[[Any], None] | None = None,
        callbacks: list[Any] | None = None,
    ) -> AsyncIterator[str]:
        """流式文本生成：支持超时、退避与回退 ainvoke"""
        active_candidates = [p for p in self.providers if p.breaker.allow_request()]
        if not active_candidates:
            active_candidates = [self.providers[0]]

        last_error: BaseException | None = None
        for idx, provider in enumerate(active_candidates):
            if idx > 0:
                _emit_status_notice(
                    stream_writer,
                    f"主模型通道异常，已自动切换至备用通道（{provider.config.name}）继续…",
                )
            model = provider.model_for_tier(tier)
            base_timeout = provider.timeout_for_tier(tier)
            timeout = self._effective_timeout(base_timeout, deadline)
            config = {"callbacks": callbacks} if callbacks else None

            try:
                async with self.semaphore:
                    has_astream = hasattr(model, "astream")
                    if has_astream:
                        emitted_any = False
                        async with asyncio.timeout(timeout):
                            async for chunk in model.astream(
                                prompt_text, config=config
                            ):
                                text = (
                                    str(chunk.content)
                                    if isinstance(chunk, BaseMessage)
                                    else str(getattr(chunk, "content", chunk))
                                )
                                if text:
                                    emitted_any = True
                                    yield text
                        provider.breaker.record_success()
                        if emitted_any:
                            return
                    msg = await asyncio.wait_for(
                        model.ainvoke(prompt_text, config=config),
                        timeout=timeout,
                    )
                    provider.breaker.record_success()
                    text = (
                        str(msg.content)
                        if isinstance(msg, BaseMessage)
                        else str(getattr(msg, "content", msg))
                    )
                    if text:
                        yield text
                    return
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                category, retryable = _classify_exception(exc)
                last_error = exc
                if not retryable:
                    raise LLMAuthError(detail=str(exc)) from exc
                provider.breaker.record_failure()

        if last_error is not None:
            category, _ = _classify_exception(last_error)
            if category == "timeout":
                raise LLMTimeoutError(detail=str(last_error)) from last_error
            if category == "rate_limit":
                raise LLMRateLimitError(detail=str(last_error)) from last_error
            raise LLMGatewayError(
                "流式生成失败，请稍后重试",
                error_category=category,
                detail=str(last_error),
            ) from last_error

    async def structured_invoke(
        self,
        prompt_text: str,
        schema: type[TModel],
        *,
        tier: str = "fast",
        validation_context: dict[str, Any] | None = None,
        raw_text_mode: bool = False,
        deadline: float | None = None,
        stream_writer: Callable[[Any], None] | None = None,
        callbacks: list[Any] | None = None,
    ) -> TModel:
        """
        四层结构化输出防御调用：
        1. 自适应协议层（json_mode / function_calling / json_schema）
        2. Pydantic v2 业务域校验（支持 ValidationInfo.context）
        3. 解析或校验失败自动携带报错信息做最多 1 次纠错重试
        4. 耗尽后抛出 LLMSchemaError 由调用节点执行分级安全降级
        """
        config = {"callbacks": callbacks} if callbacks else None

        async def _call_once(prompt: str) -> Any:
            async def _inner(
                model: Any, _timeout: float, provider: ProviderEntry
            ) -> Any:
                mode = (
                    provider.config.structured_output_mode
                    or self.default_structured_output_mode
                )
                if not raw_text_mode and mode in ("function_calling", "json_schema"):
                    with_so = getattr(model, "with_structured_output", None)
                    if callable(with_so):
                        try:
                            structured_model = with_so(schema, method=mode)
                            return await structured_model.ainvoke(prompt, config=config)
                        except NotImplementedError:
                            pass
                msg = await model.ainvoke(prompt, config=config)
                return (
                    str(msg.content)
                    if isinstance(msg, BaseMessage)
                    else str(getattr(msg, "content", msg))
                )

            return await self._invoke_with_resilience(
                tier=tier,
                call_fn=_inner,
                deadline=deadline,
                stream_writer=stream_writer,
            )

        def _validate(raw: Any) -> TModel:
            if isinstance(raw, schema):
                # 二次验证确保带上 validation_context
                return schema.model_validate(
                    raw.model_dump(), context=validation_context
                )
            if isinstance(raw, dict):
                return schema.model_validate(raw, context=validation_context)
            raw_str = str(raw)
            if raw_text_mode:
                return schema.model_validate(raw_str, context=validation_context)
            payload = _extract_json_payload(raw_str)
            return schema.model_validate(payload, context=validation_context)

        current_prompt = prompt_text
        last_err: Exception | None = None
        for repair_attempt in range(2):  # 1 次正常 + 最多 1 次纠错重试
            raw_output = await _call_once(current_prompt)
            try:
                return _validate(raw_output)
            except (ValueError, ValidationError) as exc:
                last_err = exc
                if repair_attempt == 0:
                    logger.warning(f"结构化输出校验失败，触发 1 次纠错重试: {exc}")
                    repair_suffix = (
                        "\n\n[格式与约束纠错]\n"
                        f"你上一次的输出未通过校验，错误信息：{exc}\n"
                        "请严格修正上述错误，并仅输出符合要求的合法结果。"
                    )
                    current_prompt = f"{prompt_text}{repair_suffix}"

        raise LLMSchemaError(detail=str(last_err)) from last_err


_embedding_semaphore: asyncio.Semaphore | None = None


def get_embedding_semaphore() -> asyncio.Semaphore:
    global _embedding_semaphore
    if _embedding_semaphore is None:
        _embedding_semaphore = asyncio.Semaphore(
            max(1, int(app_config.embedding.max_concurrency))
        )
    return _embedding_semaphore


async def embed_texts_batched(
    embedding_client: Any,
    texts: list[str],
    *,
    batch_size: int | None = None,
    semaphore: asyncio.Semaphore | None = None,
    timeout_sec: float | None = None,
) -> list[list[float]]:
    """批量将关键词列表转为向量，受进程内并发信号量与分片大小保护"""
    if not texts:
        return []

    chunk_size = max(1, int(batch_size or app_config.embedding.batch_size or 16))
    sem = semaphore or get_embedding_semaphore()
    timeout = float(timeout_sec or app_config.embedding.timeout_sec or 15.0)
    vectors: list[list[float]] = []

    has_batch_api = callable(getattr(embedding_client, "aembed_documents", None))
    for start in range(0, len(texts), chunk_size):
        batch = texts[start : start + chunk_size]
        async with sem:
            if has_batch_api:
                batch_vecs = await asyncio.wait_for(
                    embedding_client.aembed_documents(batch),
                    timeout=timeout,
                )
                vectors.extend(batch_vecs)
            else:
                for item in batch:
                    vec = await asyncio.wait_for(
                        embedding_client.aembed_query(item),
                        timeout=timeout,
                    )
                    vectors.append(vec)
    return vectors


def build_messages_prompt(text: str) -> list[BaseMessage]:
    return [HumanMessage(content=text)]
