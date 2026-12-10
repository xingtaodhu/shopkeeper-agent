"""
线上 Bad Case 导出工具

从结构化日志（logs/*.jsonl）或 Langfuse 导出用户点踩（score=0）的追踪记录，
自动脱敏敏感信息并输出标准 YAML 候选回归用例模板，供研发核对标准 SQL 后合入 golden sets。
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LOG_DIR = PROJECT_ROOT / "logs"
DEFAULT_OUTPUT = PROJECT_ROOT / "evals" / "datasets" / "bad_cases_candidates.yaml"

_PHONE_RE = re.compile(r"1[3-9]\d{9}")
_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")


def mask_sensitive_text(text: str) -> str:
    if not text:
        return ""
    masked = _PHONE_RE.sub("<PHONE>", text)
    masked = _EMAIL_RE.sub("<EMAIL>", masked)
    return masked


def export_from_logs(
    log_dir: Path,
    *,
    days: int = 7,
) -> list[dict[str, Any]]:
    """从 JSONL 结构化日志中提取点踩记录（score=0）并关联同 trace_id 的 SQL/问题"""
    if not log_dir.exists():
        return []

    cutoff = datetime.now(timezone.utc) - timedelta(days=max(1, days))
    feedback_by_trace: dict[str, dict[str, Any]] = {}
    context_by_trace: dict[str, dict[str, Any]] = {}

    for jsonl_file in sorted(log_dir.glob("*.jsonl")):
        for line in jsonl_file.read_text(
            encoding="utf-8", errors="ignore"
        ).splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except Exception:
                continue

            record = rec.get("record", rec)
            extra = record.get("extra", {})
            trace_id = extra.get("trace_id") or rec.get("trace_id")
            if not trace_id or trace_id == "-":
                continue

            msg = str(record.get("message", ""))
            ts_str = (
                record.get("time", {}).get("repr")
                if isinstance(record.get("time"), dict)
                else record.get("timestamp")
            )
            if isinstance(ts_str, str):
                try:
                    dt = datetime.fromisoformat(ts_str.replace("Z", "+00:00"))
                    if dt.tzinfo is None:
                        dt = dt.replace(tzinfo=timezone.utc)
                    if dt < cutoff:
                        continue
                except Exception:
                    pass

            if "score=0" in msg or extra.get("feedback_score") == 0:
                comment = ""
                if "comment=" in msg:
                    comment = msg.split("comment=", 1)[-1].strip()
                feedback_by_trace[trace_id] = {
                    "trace_id": trace_id,
                    "comment": mask_sensitive_text(comment),
                }
            if "生成的SQL：" in msg or "校正后的SQL：" in msg:
                sql = msg.split("：", 1)[-1].strip()
                context_by_trace.setdefault(trace_id, {})["predicted_sql"] = sql
            if "query" in extra:
                context_by_trace.setdefault(trace_id, {})["query"] = extra["query"]

    cases: list[dict[str, Any]] = []
    for idx, (tid, fb) in enumerate(feedback_by_trace.items(), start=1):
        ctx = context_by_trace.get(tid, {})
        cases.append(
            {
                "id": f"bad-{idx:03d}",
                "trace_id": tid,
                "query": mask_sensitive_text(
                    str(ctx.get("query") or "<请从会话库或 Langfuse 补充原提问>")
                ),
                "predicted_sql": ctx.get("predicted_sql") or "",
                "feedback_comment": fb.get("comment") or "",
                "expected_intent": "data_query",
                "golden_sql": "# TODO: 人工核对并填写正确 SQL",
            }
        )
    return cases


def export_from_langfuse(
    *,
    days: int = 7,
    client: Any | None = None,
) -> list[dict[str, Any]]:
    """从 Langfuse 拉取 score=0 的点踩 Trace，脱敏后转为候选回归用例模板"""
    try:
        if client is None:
            from langfuse import Langfuse

            from app.conf.app_config import app_config

            cfg = app_config.observability.langfuse
            if not (cfg.enabled and cfg.public_key and cfg.secret_key):
                return []
            client = Langfuse(
                public_key=cfg.public_key,
                secret_key=cfg.secret_key,
                host=cfg.host or None,
            )

        cutoff = datetime.now(timezone.utc) - timedelta(days=max(1, days))
        score_items: list[Any] = []
        score_client = getattr(getattr(client, "client", None), "score", None)
        if score_client is not None and hasattr(score_client, "get"):
            page = 1
            while page <= 20:
                scores_page = score_client.get(
                    name="user_feedback",
                    from_timestamp=cutoff,
                    limit=100,
                    page=page,
                )
                page_data = getattr(scores_page, "data", None) or []
                score_items.extend(page_data)
                meta = getattr(scores_page, "meta", None)
                total_pages = getattr(meta, "total_pages", None)
                if (
                    not page_data
                    or not isinstance(total_pages, int)
                    or page >= total_pages
                ):
                    break
                page += 1
        elif hasattr(client, "fetch_scores"):
            scores_page = client.fetch_scores(
                name="user_feedback", from_timestamp=cutoff
            )
            score_items.extend(getattr(scores_page, "data", None) or [])

        cases: list[dict[str, Any]] = []
        seen_trace_ids: set[str] = set()
        idx = 1
        for sc in score_items:
            val = getattr(sc, "value", None)
            if val != 0:
                continue
            tid = getattr(sc, "trace_id", None)
            if not tid:
                continue
            tid_str = str(tid)
            if tid_str in seen_trace_ids:
                continue
            seen_trace_ids.add(tid_str)

            trace_obj = client.fetch_trace(tid_str)
            trace_data = getattr(trace_obj, "data", trace_obj)
            user_input = getattr(trace_data, "input", "") or ""
            output = getattr(trace_data, "output", None) or {}
            pred_sql = output.get("sql", "") if isinstance(output, dict) else ""
            session_id = getattr(trace_data, "session_id", None)
            comment = getattr(sc, "comment", "") or ""
            item: dict[str, Any] = {
                "id": f"bad-lf-{idx:03d}",
                "trace_id": tid_str,
                "query": mask_sensitive_text(str(user_input)),
                "predicted_sql": str(pred_sql),
                "feedback_comment": mask_sensitive_text(str(comment)),
                "expected_intent": "data_query",
                "golden_sql": "# TODO: 人工核对并填写正确 SQL",
            }
            if session_id:
                item["thread_id"] = str(session_id)
            cases.append(item)
            idx += 1
        return cases
    except Exception as exc:
        print(f"警告: 从 Langfuse 导出 Bad Case 失败: {exc}", file=sys.stderr)
        return []


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export score=0 Bad Cases to YAML")
    parser.add_argument("--days", type=int, default=7)
    parser.add_argument(
        "--source", choices=["auto", "langfuse", "logs"], default="auto"
    )
    parser.add_argument("--log-dir", type=str, default=str(DEFAULT_LOG_DIR))
    parser.add_argument("--output", type=str, default=str(DEFAULT_OUTPUT))
    args = parser.parse_args(argv)

    cases: list[dict[str, Any]] = []
    if args.source in ("auto", "langfuse"):
        cases.extend(export_from_langfuse(days=args.days))
    if args.source in ("auto", "logs") and (args.source == "logs" or not cases):
        cases.extend(export_from_logs(Path(args.log_dir), days=args.days))
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "exported_at": datetime.now(timezone.utc).isoformat(),
        "total": len(cases),
        "cases": cases,
    }
    out_path.write_text(
        yaml.safe_dump(payload, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    print(f"已导出 {len(cases)} 条 Bad Case 模板至: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
