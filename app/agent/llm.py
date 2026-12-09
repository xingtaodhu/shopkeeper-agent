"""
电商问数 Agent 使用的大模型实例与默认网关构造

集中初始化 OpenAI 兼容的 Chat Model（关闭底层 SDK 隐式盲重试），
并按配置组装主/备 Provider 的统一 LLMGateway。
"""

from __future__ import annotations

from typing import Any

from langchain.chat_models import init_chat_model

from app.agent.llm_gateway import CircuitBreaker, LLMGateway, ProviderEntry
from app.conf.app_config import LLMProviderConfig, app_config


def create_chat_model(
    *,
    model_name: str,
    base_url: str,
    api_key: str,
    timeout: float = 35.0,
) -> Any:
    """初始化单个底层 ChatModel，强制 max_retries=0 由网关统一控制退避与切备"""
    return init_chat_model(
        model=model_name,
        model_provider="openai",
        base_url=base_url,
        api_key=api_key,
        temperature=0,
        max_retries=0,
        timeout=timeout,
    )


# 保留模块级默认 llm 供直接导入或独立调试使用
llm = create_chat_model(
    model_name=app_config.llm.model_name,
    base_url=app_config.llm.base_url,
    api_key=app_config.llm.api_key,
    timeout=35.0,
)

_default_gateway: LLMGateway | None = None


def _build_provider_entry(cfg: LLMProviderConfig) -> ProviderEntry:
    base_url = cfg.base_url or app_config.llm.base_url
    api_key = cfg.api_key or app_config.llm.api_key
    fast_name = cfg.fast_model or app_config.llm.model_name
    strong_name = cfg.strong_model or app_config.llm.model_name

    fast_model = create_chat_model(
        model_name=fast_name,
        base_url=base_url,
        api_key=api_key,
        timeout=float(cfg.timeout_sec.fast),
    )
    strong_model = (
        fast_model
        if strong_name == fast_name
        and abs(float(cfg.timeout_sec.strong) - float(cfg.timeout_sec.fast)) < 1e-6
        else create_chat_model(
            model_name=strong_name,
            base_url=base_url,
            api_key=api_key,
            timeout=float(cfg.timeout_sec.strong),
        )
    )
    return ProviderEntry(
        config=cfg,
        fast_model=fast_model,
        strong_model=strong_model,
        breaker=CircuitBreaker(
            failure_threshold=cfg.circuit_breaker.failure_threshold,
            recovery_timeout_sec=cfg.circuit_breaker.recovery_timeout_sec,
        ),
    )


def get_default_llm_gateway() -> LLMGateway:
    """获取进程级共享 LLMGateway（含主备通道与熔断器状态）"""
    global _default_gateway
    if _default_gateway is not None:
        return _default_gateway

    enabled_providers = [p for p in app_config.llm.providers if p.enabled]
    if enabled_providers:
        entries = [_build_provider_entry(p) for p in enabled_providers]
        _default_gateway = LLMGateway(
            entries,
            max_concurrency=app_config.llm.max_concurrency,
            default_structured_output_mode=app_config.llm.structured_output_mode,
            request_deadline_sec=app_config.llm.request_deadline_sec,
        )
    else:
        _default_gateway = LLMGateway.from_model(
            llm,
            name="default",
            max_concurrency=app_config.llm.max_concurrency,
            structured_output_mode=app_config.llm.structured_output_mode,
        )
    return _default_gateway


if __name__ == "__main__":
    print(llm.invoke("你好").content)
