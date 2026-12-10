"""
Langfuse Users 与 Prompts 接入专项单元测试

验证：
1. 全部 11 个本地 Prompt 模板的 LangChain <-> Langfuse Mustache 双向转换无损且可安全格式化
2. load_prompt 优先走 Langfuse 托管并写入 active_prompt_ctx_var，异常/fallback 时静默回退本地
3. sync_local_prompts_to_langfuse 与 sync_prompts_to_langfuse CLI 的幂等性、--dry-run、--force
4. QueryService -> LangfuseObservabilitySink 全链路透传 user_id，且 Generation 自动关联远端 Prompt 版本
"""

from __future__ import annotations

import json
from typing import Any

import pytest
from langchain_core.prompts import PromptTemplate
from langgraph.checkpoint.memory import InMemorySaver

from app.agent.graph import build_graph
from app.core import observability as obs_mod
from app.core.context import active_prompt_ctx_var, user_id_ctx_var
from app.core.observability import LangfuseObservabilitySink
from app.prompt import prompt_loader
from app.prompt.prompt_loader import (
    langchain_to_langfuse_template,
    langfuse_to_langchain_template,
    list_local_prompt_names,
    load_local_prompt,
    load_prompt,
    sync_local_prompts_to_langfuse,
)
from app.repositories.mysql.meta.conversation_repository import (
    InMemoryConversationRepository,
)
from app.scripts import sync_prompts_to_langfuse as sync_cli
from app.services.query_service import QueryService
from tests.test_intent_and_observability import (
    FakeColumnQdrantRepository,
    FakeDWRepository,
    FakeEmbeddingClient,
    FakeMetaRepository,
    FakeMetricQdrantRepository,
    FakeValueESRepository,
    ScriptedFakeLLM,
    parse_sse_events,
)


class _FakeTextPrompt:
    def __init__(
        self,
        *,
        name: str,
        prompt: str,
        version: int = 1,
        is_fallback: bool = False,
        labels: list[str] | None = None,
    ) -> None:
        self.name = name
        self.prompt = prompt
        self.version = version
        self.is_fallback = is_fallback
        self.labels = labels or ["production"]


class _FakeLangfuseGeneration:
    def __init__(self, kwargs: dict[str, Any]) -> None:
        self.kwargs = kwargs
        self.end_calls: list[dict[str, Any]] = []

    def end(self, **kwargs: Any) -> None:
        self.end_calls.append(kwargs)


class _FakeLangfuseTrace:
    def __init__(self, kwargs: dict[str, Any]) -> None:
        self.kwargs = kwargs
        self.generations: list[_FakeLangfuseGeneration] = []
        self.updates: list[dict[str, Any]] = []

    def generation(self, **kwargs: Any) -> _FakeLangfuseGeneration:
        gen = _FakeLangfuseGeneration(kwargs)
        self.generations.append(gen)
        return gen

    def update(self, **kwargs: Any) -> None:
        self.updates.append(kwargs)


class _FakeLangfuseClient:
    def __init__(self, *, fail_get: bool = False, fallback_only: bool = False) -> None:
        self.prompts: dict[tuple[str, str], _FakeTextPrompt] = {}
        self.fail_get = fail_get
        self.fallback_only = fallback_only
        self.get_prompt_calls: list[dict[str, Any]] = []
        self.create_prompt_calls: list[dict[str, Any]] = []
        self.traces: list[_FakeLangfuseTrace] = []
        self.flush_count = 0

    def get_prompt(
        self,
        name: str,
        version: int | None = None,
        *,
        label: str | None = None,
        type: str = "text",
        cache_ttl_seconds: int | None = None,
        fallback: str | None = None,
        max_retries: int | None = None,
        fetch_timeout_seconds: int | None = None,
    ) -> _FakeTextPrompt:
        # 真实 SDK 中 max_retries=0 会被 backoff 当作无限重试，必须 >=1
        assert max_retries is None or max_retries >= 1, "max_retries must be >= 1"
        self.get_prompt_calls.append(
            {"name": name, "label": label, "cache_ttl_seconds": cache_ttl_seconds}
        )
        if self.fail_get:
            raise RuntimeError("langfuse network error")
        if self.fallback_only:
            return _FakeTextPrompt(
                name=name,
                prompt=fallback or "",
                version=0,
                is_fallback=True,
                labels=[label or "production"],
            )
        target_label = label or "production"
        found = self.prompts.get((name, target_label))
        if found is None:
            if fallback is not None:
                return _FakeTextPrompt(
                    name=name,
                    prompt=fallback,
                    version=0,
                    is_fallback=True,
                    labels=[target_label],
                )
            raise KeyError(f"prompt not found: {name}")
        return found

    def create_prompt(
        self,
        *,
        name: str,
        prompt: str,
        type: str = "text",
        labels: list[str] | None = None,
        tags: list[str] | None = None,
        commit_message: str | None = None,
    ) -> _FakeTextPrompt:
        self.create_prompt_calls.append(
            {
                "name": name,
                "prompt": prompt,
                "type": type,
                "labels": labels or [],
                "tags": tags or [],
                "commit_message": commit_message,
            }
        )
        lbl = (labels or ["production"])[0]
        prev = self.prompts.get((name, lbl))
        ver = (prev.version + 1) if prev else 1
        obj = _FakeTextPrompt(
            name=name,
            prompt=prompt,
            version=ver,
            is_fallback=False,
            labels=labels or [lbl],
        )
        self.prompts[(name, lbl)] = obj
        return obj

    def trace(self, **kwargs: Any) -> _FakeLangfuseTrace:
        tr = _FakeLangfuseTrace(kwargs)
        self.traces.append(tr)
        return tr

    def flush(self) -> None:
        self.flush_count += 1


def test_all_local_prompts_roundtrip_and_prompt_template_format():
    names = list_local_prompt_names()
    assert len(names) == 11

    for name in names:
        local_raw = load_local_prompt(name)
        lf_tpl = langchain_to_langfuse_template(local_raw)
        roundtrip = langfuse_to_langchain_template(lf_tpl)
        assert roundtrip == local_raw.replace("\r\n", "\n")

        pt = PromptTemplate.from_template(roundtrip)
        dummy_inputs = {var: f"<{var}>" for var in pt.input_variables}
        formatted = pt.format(**dummy_inputs)
        for var in pt.input_variables:
            assert f"<{var}>" in formatted

    # 验证在 Langfuse UI 直接编写含单花括号 JSON 与 {{query}} 的模板可安全转回 LangChain
    ui_edited = '请分析：{{ query }}\n输出 JSON：\n{\n  "intent": "data_query"\n}'
    lc_converted = langfuse_to_langchain_template(ui_edited)
    pt = PromptTemplate(template=lc_converted, input_variables=["query"])
    rendered = pt.format(query="华北销售额")
    assert "华北销售额" in rendered
    assert '{\n  "intent": "data_query"\n}' in rendered


def test_load_prompt_fetches_remote_and_falls_back_gracefully():
    remote_client = _FakeLangfuseClient()
    remote_client.create_prompt(
        name="recognize_intent",
        prompt='远端模板：{{query}}\n输出格式：\n{\n  "intent": "data_query"\n}',
        labels=["production"],
    )

    token = active_prompt_ctx_var.set(None)
    try:
        loaded = load_prompt(
            "recognize_intent", client=remote_client, use_langfuse=True
        )
        assert "{query}" in loaded
        assert "{{" in loaded and "}}" in loaded
        active = active_prompt_ctx_var.get()
        assert active is not None
        assert active.name == "recognize_intent"
        assert active.version == 1

        # 命中 fallback 对象时必须回退本地文件，且清空 active_prompt_ctx_var
        fb_client = _FakeLangfuseClient(fallback_only=True)
        loaded_fb = load_prompt("recognize_intent", client=fb_client, use_langfuse=True)
        assert loaded_fb == load_local_prompt("recognize_intent")
        assert active_prompt_ctx_var.get() is None

        # 远端异常时同样静默回退本地文件
        err_client = _FakeLangfuseClient(fail_get=True)
        loaded_err = load_prompt(
            "recognize_intent", client=err_client, use_langfuse=True
        )
        assert loaded_err == load_local_prompt("recognize_intent")
        assert active_prompt_ctx_var.get() is None

        # 显式关闭时不触发远端调用
        local_only = load_prompt(
            "recognize_intent", client=remote_client, use_langfuse=False
        )
        assert local_only == load_local_prompt("recognize_intent")
        assert active_prompt_ctx_var.get() is None
    finally:
        active_prompt_ctx_var.reset(token)


def test_sync_local_prompts_idempotent_and_cli(monkeypatch: pytest.MonkeyPatch):
    client = _FakeLangfuseClient()

    # 1. dry-run 不真正写入
    dry_res = sync_local_prompts_to_langfuse(client=client, dry_run=True)
    assert len(dry_res["created_or_updated"]) == 11
    assert len(client.create_prompt_calls) == 0

    # 2. 首次同步全量创建 11 个
    first_res = sync_local_prompts_to_langfuse(client=client)
    assert len(first_res["created_or_updated"]) == 11
    assert first_res["skipped"] == []
    assert first_res["failed"] == []
    assert client.flush_count == 1

    # 3. 再次同步全部跳过（幂等）
    second_res = sync_local_prompts_to_langfuse(client=client)
    assert second_res["created_or_updated"] == []
    assert len(second_res["skipped"]) == 11

    # 4. 远端内容变更或 force=True 时仅更新对应模板
    client.prompts[("generate_sql", "production")].prompt = "old prompt"
    diff_res = sync_local_prompts_to_langfuse(client=client)
    assert diff_res["created_or_updated"] == ["generate_sql"]
    assert len(diff_res["skipped"]) == 10

    force_res = sync_local_prompts_to_langfuse(
        client=client, prompt_names=["recognize_intent"], force=True
    )
    assert force_res["created_or_updated"] == ["recognize_intent"]
    assert client.prompts[("recognize_intent", "production")].version == 2

    # 5. CLI 入口测试
    class _FakeSink:
        def get_langfuse_client(self):
            return client

    monkeypatch.setattr(sync_cli, "get_default_observability_sink", lambda: _FakeSink())
    rc = sync_cli.main(["--prompt", "recognize_intent,generate_sql", "--dry-run"])
    assert rc == 0


@pytest.mark.asyncio
async def test_langfuse_users_and_prompt_generation_linking_end_to_end(
    monkeypatch: pytest.MonkeyPatch,
):
    fake_lf_client = _FakeLangfuseClient()
    sync_local_prompts_to_langfuse(client=fake_lf_client)

    sink = LangfuseObservabilitySink.__new__(LangfuseObservabilitySink)
    sink._enabled = True
    sink._host = "http://localhost:3000"
    sink._trace_url_base = ""
    sink._client = fake_lf_client
    sink._traces = {}

    monkeypatch.setattr(prompt_loader, "get_default_observability_sink", lambda: sink)
    monkeypatch.setattr(obs_mod, "get_default_observability_sink", lambda: sink)

    fake_llm = ScriptedFakeLLM(
        rules=[
            (
                "意图识别",
                json.dumps(
                    {
                        "intent": "chat_or_help",
                        "message": "您好，支持查询订单销售额与销量。",
                        "suggestions": ["统计华北地区的销售总额"],
                    }
                ),
            )
        ]
    )
    meta_repo = FakeMetaRepository()
    service = QueryService(
        meta_mysql_repository=meta_repo,
        embedding_client=FakeEmbeddingClient(),
        dw_mysql_repository=FakeDWRepository(),
        column_qdrant_repository=FakeColumnQdrantRepository(meta_repo),
        metric_qdrant_repository=FakeMetricQdrantRepository(meta_repo),
        value_es_repository=FakeValueESRepository(),
        llm=fake_llm,
        observability_sink=sink,
        compiled_graph=build_graph(checkpointer=InMemorySaver()),
        conversation_repository=InMemoryConversationRepository(),
    )

    chunks = [
        chunk
        async for chunk in service.query(
            "你好，你能帮我查什么？",
            thread_id="th-langfuse-u1",
            user_id="alice",
        )
    ]
    events = parse_sse_events("".join(chunks))
    trace_events = [e for e in events if e.get("type") == "trace"]
    assert len(trace_events) == 1
    assert trace_events[0]["user_id"] == "alice"

    # 验证 Langfuse Trace 收到 user_id="alice"
    assert len(fake_lf_client.traces) == 1
    lf_trace = fake_lf_client.traces[0]
    assert lf_trace.kwargs["user_id"] == "alice"
    assert lf_trace.kwargs["session_id"] == "th-langfuse-u1"

    # 验证 Generation 自动关联了真实远端 TextPromptClient（而非 None）
    assert len(lf_trace.generations) == 1
    linked_prompt = lf_trace.generations[0].kwargs.get("prompt")
    assert linked_prompt is not None
    assert linked_prompt.name == "recognize_intent"
    assert linked_prompt.version == 1
    assert linked_prompt.is_fallback is False

    # 验证请求结束上下文变量已清理
    assert user_id_ctx_var.get() == "-"
    assert active_prompt_ctx_var.get() is None
