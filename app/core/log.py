"""
日志初始化

集中管理项目的日志输出行为，包括统一日志格式、注入追踪上下文变量（request_id/trace_id/thread_id/node），
以及按配置分别输出控制台彩色文本与文件 JSONL 结构化日志。
"""

import json
import sys
from pathlib import Path
from typing import Any

from loguru import logger

from app.conf.app_config import app_config
from app.core.context import (
    node_ctx_var,
    request_id_ctx_var,
    thread_id_ctx_var,
    trace_id_ctx_var,
    truncate_text,
)

log_format = (
    "<green>{time:YYYY-MM-DD HH:mm:ss.SSS}</green> | "
    "<level>{level: <8}</level> | "
    "<magenta>request_id - {extra[request_id]}</magenta> | "
    "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - "
    "<level>{message}</level>"
)


def inject_trace_context(record: dict[str, Any]) -> None:
    """把上下文变量注入每条日志的 extra 字段"""
    record["extra"]["request_id"] = request_id_ctx_var.get()
    record["extra"]["trace_id"] = trace_id_ctx_var.get()
    record["extra"]["thread_id"] = thread_id_ctx_var.get()
    record["extra"]["node"] = node_ctx_var.get()


def _serialize_jsonl(record: dict[str, Any]) -> str:
    extra = record["extra"]
    payload: dict[str, Any] = {
        "timestamp": record["time"].isoformat(),
        "level": record["level"].name,
        "request_id": extra.get("request_id", "-"),
        "trace_id": extra.get("trace_id", "-"),
        "thread_id": extra.get("thread_id", "-"),
        "node": extra.get("node", "-"),
        "logger": record["name"],
        "function": record["function"],
        "line": record["line"],
        "message": truncate_text(
            record["message"], app_config.observability.log_max_text_length
        ),
    }
    if record["exception"] is not None:
        payload["exception"] = str(record["exception"].value)
    return json.dumps(payload, ensure_ascii=False, default=str)


def _jsonl_sink_factory(file_path: Path):
    def _sink(message) -> None:
        line = _serialize_jsonl(message.record)
        with file_path.open("a", encoding="utf-8") as fp:
            fp.write(line + "\n")

    return _sink


def configure_logging(
    *,
    file_path: str | Path | None = None,
    file_format: str | None = None,
    level: str | None = None,
) -> int:
    """动态添加一个文件日志 sink 并返回 sink_id（主要用于测试或自定义日志路径）"""
    target = (
        Path(file_path) if file_path else Path(app_config.logging.file.path) / "app.log"
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    fmt = (file_format or app_config.logging.file.format or "jsonl").lower()
    lvl = level or app_config.logging.file.level
    if fmt == "jsonl":
        return logger.add(_jsonl_sink_factory(target), level=lvl)
    return logger.add(
        sink=target,
        level=lvl,
        format=log_format,
        rotation=app_config.logging.file.rotation,
        retention=app_config.logging.file.retention,
        encoding="utf-8",
    )


logger.remove()
logger = logger.patch(inject_trace_context)

if app_config.logging.console.enable:
    if (app_config.logging.console.format or "text").lower() == "jsonl":
        logger.add(
            lambda msg: print(
                _serialize_jsonl(msg.record), file=sys.stdout, flush=True
            ),
            level=app_config.logging.console.level,
        )
    else:
        logger.add(
            sink=sys.stdout,
            level=app_config.logging.console.level,
            format=log_format,
        )

if app_config.logging.file.enable:
    log_dir = Path(app_config.logging.file.path)
    log_dir.mkdir(parents=True, exist_ok=True)
    file_fmt = (app_config.logging.file.format or "jsonl").lower()
    if file_fmt == "jsonl":
        logger.add(
            sink=_jsonl_sink_factory(log_dir / "app.jsonl"),
            level=app_config.logging.file.level,
        )
    else:
        logger.add(
            sink=log_dir / "app.log",
            level=app_config.logging.file.level,
            format=log_format,
            rotation=app_config.logging.file.rotation,
            retention=app_config.logging.file.retention,
            encoding="utf-8",
        )
