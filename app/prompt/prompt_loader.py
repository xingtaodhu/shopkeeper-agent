"""
Prompt 模板加载与 Langfuse Prompt Management 同步工具

功能：
1. 默认从项目根目录 prompts/ 目录读取 .prompt 文件（LangChain 单花括号语法）
2. 启用 Langfuse Prompt Management 时，优先通过共享 Langfuse 客户端读取带标签与缓存的远端 Prompt，
   并将真实远端 TextPromptClient 写入 active_prompt_ctx_var 供 Generation 自动关联版本；
   任何不可用场景（未配置、网络异常、触发 fallback）均静默降级回本地 .prompt 文件
3. 提供 LangChain <-> Langfuse Mustache 模板的双向单趟无损转换与幂等批量同步方法
"""

from __future__ import annotations

import asyncio
import contextlib
import re
from pathlib import Path
from typing import Any

from app.conf.app_config import app_config
from app.core.context import active_prompt_ctx_var
from app.core.log import logger
from app.core.observability import get_default_observability_sink

PROMPTS_DIR = Path(__file__).parents[2] / "prompts"

_LC_TO_LF_RE = re.compile(r"(\{\{|\}\}|\{([A-Za-z_][A-Za-z0-9_]*)\})")
_LF_TO_LC_RE = re.compile(r"(\{\{\s*([A-Za-z_][A-Za-z0-9_]*)\s*\}\}|\{|\})")


def list_local_prompt_names() -> list[str]:
    """列出本地 prompts/ 目录下全部逻辑模板名称（按文件名排序）"""
    return sorted(p.stem for p in PROMPTS_DIR.glob("*.prompt"))


def load_local_prompt(name: str) -> str:
    """读取本地 prompts/{name}.prompt 原始模板内容"""
    prompt_path = PROMPTS_DIR / f"{name}.prompt"
    return prompt_path.read_text(encoding="utf-8")


def langchain_to_langfuse_template(text: str) -> str:
    """单趟将 LangChain 模板（{var} 与转义 {{ / }}）转为 Langfuse Mustache 模板（{{var}} 与字面 { / }）"""
    normalized = text.replace("\r\n", "\n")

    def _replace(match: re.Match[str]) -> str:
        token = match.group(1)
        var_name = match.group(2)
        if var_name is not None:
            return f"{{{{{var_name}}}}}"
        if token == "{{":
            return "{"
        if token == "}}":
            return "}"
        return token

    return _LC_TO_LF_RE.sub(_replace, normalized)


def langfuse_to_langchain_template(text: str) -> str:
    """单趟将 Langfuse Mustache 模板（{{var}} 与字面 { / }）无损转为 LangChain PromptTemplate 语法"""
    normalized = text.replace("\r\n", "\n")

    def _replace(match: re.Match[str]) -> str:
        token = match.group(1)
        var_name = match.group(2)
        if var_name is not None:
            return f"{{{var_name}}}"
        if token == "{":
            return "{{"
        if token == "}":
            return "}}"
        return token

    return _LF_TO_LC_RE.sub(_replace, normalized)


def load_prompt(
    name: str,
    *,
    client: Any | None = None,
    use_langfuse: bool | None = None,
) -> str:
    """读取指定名称的 prompt 模板内容，启用时优先走 Langfuse 托管并在异常时无缝回退本地"""
    local_text = load_local_prompt(name)
    if use_langfuse is False:
        active_prompt_ctx_var.set(None)
        return local_text

    cfg = app_config.observability.langfuse
    lf_client = client
    if lf_client is None and (
        use_langfuse is True or (cfg.enabled and cfg.prompt_management_enabled)
    ):
        lf_client = get_default_observability_sink().get_langfuse_client()

    if lf_client is None:
        active_prompt_ctx_var.set(None)
        return local_text

    fallback_lf = langchain_to_langfuse_template(local_text)
    target_label = (cfg.prompt_label or "production").strip() or "production"
    try:
        prompt_obj = lf_client.get_prompt(
            name,
            label=target_label,
            type="text",
            cache_ttl_seconds=cfg.prompt_cache_ttl_seconds,
            fallback=fallback_lf,
            max_retries=1,
            fetch_timeout_seconds=3,
        )
        if (
            prompt_obj is not None
            and not getattr(prompt_obj, "is_fallback", False)
            and getattr(prompt_obj, "prompt", None)
        ):
            active_prompt_ctx_var.set(prompt_obj)
            return langfuse_to_langchain_template(str(prompt_obj.prompt))
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        logger.warning(f"从 Langfuse 加载 Prompt `{name}` 失败，回退本地模板: {exc}")

    active_prompt_ctx_var.set(None)
    return local_text


def sync_local_prompts_to_langfuse(
    *,
    client: Any | None = None,
    label: str | None = None,
    prompt_names: list[str] | None = None,
    force: bool = False,
    dry_run: bool = False,
    commit_message: str | None = None,
) -> dict[str, list[str]]:
    """幂等将本地 prompts/*.prompt 同步至 Langfuse Prompt Management"""
    cfg = app_config.observability.langfuse
    lf_client = client
    if lf_client is None:
        if not (cfg.enabled and cfg.prompt_management_enabled):
            return {"created_or_updated": [], "skipped": [], "failed": []}
        lf_client = get_default_observability_sink().get_langfuse_client()

    if lf_client is None:
        return {"created_or_updated": [], "skipped": [], "failed": []}

    target_label = (label or cfg.prompt_label or "production").strip() or "production"
    names = prompt_names or list_local_prompt_names()
    created_or_updated: list[str] = []
    skipped: list[str] = []
    failed: list[str] = []

    for name in names:
        try:
            local_lf = langchain_to_langfuse_template(load_local_prompt(name))
            if not force:
                existing = None
                with contextlib.suppress(Exception):
                    # 注意：Langfuse SDK 将 max_retries 直接作为 backoff 的 max_tries，
                    # 传 0 会被当成"无限重试"导致 404 时卡死，因此最小取 1（仅尝试一次）
                    existing = lf_client.get_prompt(
                        name,
                        label=target_label,
                        type="text",
                        cache_ttl_seconds=0,
                        max_retries=1,
                        fetch_timeout_seconds=3,
                    )
                if (
                    existing is not None
                    and not getattr(existing, "is_fallback", False)
                    and str(getattr(existing, "prompt", "")).replace("\r\n", "\n")
                    == local_lf
                ):
                    skipped.append(name)
                    continue

            if dry_run:
                created_or_updated.append(name)
                continue

            lf_client.create_prompt(
                name=name,
                prompt=local_lf,
                type="text",
                labels=[target_label],
                tags=["shopkeeper-agent"],
                commit_message=commit_message or f"sync local prompts/{name}.prompt",
            )
            created_or_updated.append(name)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning(f"同步 Prompt `{name}` 到 Langfuse 失败: {exc}")
            failed.append(name)

    if created_or_updated and not dry_run and hasattr(lf_client, "flush"):
        with contextlib.suppress(Exception):
            lf_client.flush()

    return {
        "created_or_updated": created_or_updated,
        "skipped": skipped,
        "failed": failed,
    }
