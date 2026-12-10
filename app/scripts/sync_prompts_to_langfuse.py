"""
将本地 prompts/*.prompt 幂等同步至 Langfuse Prompt Management 的 CLI 工具

用法：
  uv run python -m app.scripts.sync_prompts_to_langfuse
  uv run python -m app.scripts.sync_prompts_to_langfuse --label production --dry-run
  uv run python -m app.scripts.sync_prompts_to_langfuse --prompt recognize_intent,generate_sql --force
"""

from __future__ import annotations

import argparse
import sys

from app.conf.app_config import app_config
from app.core.observability import get_default_observability_sink
from app.prompt.prompt_loader import sync_local_prompts_to_langfuse


def _parse_prompt_names(raw: list[str] | None) -> list[str] | None:
    if not raw:
        return None
    names: list[str] = []
    for item in raw:
        for part in item.split(","):
            cleaned = part.strip()
            if cleaned and cleaned not in names:
                names.append(cleaned)
    return names or None


def main(argv: list[str] | None = None) -> int:
    cfg = app_config.observability.langfuse
    parser = argparse.ArgumentParser(
        description="Sync local prompts/*.prompt templates to Langfuse Prompt Management"
    )
    parser.add_argument(
        "--label",
        type=str,
        default=cfg.prompt_label or "production",
        help="Langfuse Prompt 标签（默认读取配置 prompt_label，通常为 production）",
    )
    parser.add_argument(
        "--prompt",
        action="append",
        default=None,
        help="只同步指定模板名称（支持逗号分隔或重复传入）",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="即使内容与远端一致也强制创建新版本",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="仅预览将新建或跳过的模板，不实际写入 Langfuse",
    )
    parser.add_argument(
        "--message",
        type=str,
        default=None,
        help="同步提交说明（commit_message）",
    )
    args = parser.parse_args(argv)

    sink = get_default_observability_sink()
    client = sink.get_langfuse_client()
    if client is None:
        print(
            "Langfuse 未启用或未配置 LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY，无法同步 Prompts。",
            file=sys.stderr,
        )
        return 1

    prompt_names = _parse_prompt_names(args.prompt)
    summary = sync_local_prompts_to_langfuse(
        client=client,
        label=args.label,
        prompt_names=prompt_names,
        force=args.force,
        dry_run=args.dry_run,
        commit_message=args.message,
    )

    prefix = "[DRY-RUN] " if args.dry_run else ""
    print(f"{prefix}Langfuse Prompt 同步结果 (label={args.label}):")
    print(
        f"  - 新增/更新 ({len(summary['created_or_updated'])}): {summary['created_or_updated']}"
    )
    print(f"  - 跳过一致 ({len(summary['skipped'])}): {summary['skipped']}")
    print(f"  - 失败 ({len(summary['failed'])}): {summary['failed']}")

    return 1 if summary["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
