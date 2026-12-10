import assert from "node:assert/strict";
import test from "node:test";
import { applyAgentEvent, hydrateMessagesFromTurns } from "./agentReducer";
import type { ChatMessage, ConversationTurnRecord, TraceInfo } from "../types/agent";

function baseAssistant(): ChatMessage {
  return {
    id: "a1",
    role: "assistant",
    content: "正在连接...",
    createdAt: 1000,
    status: "streaming",
    steps: [],
  };
}

function sampleTrace(overrides: Partial<TraceInfo> = {}): TraceInfo {
  return {
    request_id: "r1",
    trace_id: "tr1",
    thread_id: "t1",
    intent: "data_query",
    outcome: "succeeded",
    total_duration_ms: 1200,
    token_usage: { prompt_tokens: 100, completion_tokens: 50, total_tokens: 150 },
    node_timings: {},
    ...overrides,
  };
}

test("applyAgentEvent handles full data_query SSE stream with streaming summary", () => {
  let msg = baseAssistant();
  msg = applyAgentEvent(msg, { type: "meta", request_id: "r1", thread_id: "t1" });
  msg = applyAgentEvent(msg, {
    type: "result",
    data: [{ region_name: "华东", gmv: 12800 }],
  });
  assert.equal(msg.status, "streaming");
  assert.equal(msg.content, "查询完成，共 1 行结果。");

  msg = applyAgentEvent(msg, { type: "progress", step: "解析查询口径", status: "success" });
  msg = applyAgentEvent(msg, {
    type: "logic_card",
    logic_card: {
      metrics: [{ name: "GMV", certified: true, definition: "成交总额" }],
      time_range: "year = 2025",
      filters: ["region_name = '华东'"],
      dimensions: ["大区"],
      order_and_limit: "按 销售额 降序，上限 1000 行",
      source_tables: ["fact_order"],
    },
    column_meta: [{ key: "gmv", label: "销售额", format: "currency" }],
    warnings: [{ level: "warning", code: "FILTER_GAP", message: "注意核对筛选" }],
  });
  assert.equal(msg.logicCard?.metrics[0].name, "GMV");
  assert.equal(msg.warnings?.[0].code, "FILTER_GAP");

  msg = applyAgentEvent(msg, { type: "progress", step: "生成业务结论", status: "running" });
  msg = applyAgentEvent(msg, { type: "status_notice", message: "正在切换备用通道重试…" });
  assert.equal(msg.statusNotice, "正在切换备用通道重试…");

  msg = applyAgentEvent(msg, { type: "summary_delta", delta: "华东销售额 " });
  msg = applyAgentEvent(msg, { type: "summary_delta", delta: "12,800 元。" });
  assert.equal(msg.summaryText, "华东销售额 12,800 元。");
  assert.equal(msg.status, "streaming");

  msg = applyAgentEvent(msg, { type: "progress", step: "生成业务结论", status: "success" });
  msg = applyAgentEvent(msg, { type: "summary_done", summary: "华东销售额 12,800 元。" });
  assert.equal(msg.status, "done");
  assert.equal(msg.content, "查询完成，共 1 行结果。");

  msg = applyAgentEvent(msg, { type: "trace", ...sampleTrace() });
  assert.equal(msg.statusNotice, undefined);
  assert.equal(msg.status, "done");

  const cancelled = applyAgentEvent(baseAssistant(), {
    type: "cancelled",
    message: "已停止本次查询",
  });
  assert.equal(cancelled.status, "cancelled");
  assert.equal(cancelled.content, "已停止本次查询");
});

test("applyAgentEvent recovers content and status when explain_and_summarize degrades", () => {
  let msg = baseAssistant();
  msg = applyAgentEvent(msg, {
    type: "result",
    data: [{ region_name: "华东", gmv: 12800 }],
  });
  msg = applyAgentEvent(msg, { type: "progress", step: "生成业务结论", status: "running" });
  assert.equal(msg.content, "正在执行：生成业务结论");

  msg = applyAgentEvent(msg, { type: "progress", step: "生成业务结论", status: "success" });
  msg = applyAgentEvent(msg, {
    type: "trace",
    ...sampleTrace({ degraded_nodes: ["explain_and_summarize"] }),
  });

  assert.equal(msg.status, "done");
  assert.equal(msg.summaryText, undefined);
  assert.equal(msg.content, "查询完成，共 1 行结果。");
  assert.deepEqual(msg.trace?.degraded_nodes, ["explain_and_summarize"]);
});

test("applyAgentEvent handles analyze_previous fast path and hydrateMessagesFromTurns", () => {
  let fastMsg = baseAssistant();
  fastMsg = applyAgentEvent(fastMsg, { type: "progress", step: "结果二次解读", status: "running" });
  fastMsg = applyAgentEvent(fastMsg, { type: "summary_delta", delta: "华东占比约 38.5%。" });
  fastMsg = applyAgentEvent(fastMsg, { type: "progress", step: "结果二次解读", status: "success" });
  fastMsg = applyAgentEvent(fastMsg, { type: "summary_done", summary: "华东占比约 38.5%。" });
  fastMsg = applyAgentEvent(fastMsg, {
    type: "answer",
    message: "华东占比约 38.5%。",
    suggestions: ["按月拆一下看看趋势"],
  });
  assert.equal(fastMsg.status, "done");
  assert.equal(fastMsg.content, "华东占比约 38.5%。");
  assert.equal(fastMsg.result, undefined);

  const turns: ConversationTurnRecord[] = [
    {
      id: 1,
      thread_id: "t1",
      request_id: "r1",
      trace_id: "tr1",
      turn_index: 1,
      user_query: "统计华东销售额",
      status: "succeeded",
      summary_text: "华东销售额为 12,800 元。",
      logic_card_json: {
        metrics: [{ name: "GMV", certified: true }],
        filters: [],
        dimensions: [],
        order_and_limit: "上限 1000 行",
        source_tables: ["fact_order"],
      },
      result_preview_json: {
        rows: [{ region_name: "华东", gmv: 12800 }],
        column_meta: [{ key: "gmv", label: "销售额", format: "currency" }],
        warnings: [{ level: "info", code: "EMPTY", message: "测试" }],
      },
      feedback_score: 1,
    },
    {
      id: 2,
      thread_id: "t1",
      request_id: "r2",
      trace_id: "tr2",
      turn_index: 2,
      user_query: "占比多少？",
      status: "answered",
      summary_text: "华东占比 100%。",
      result_preview_json: {
        message: "华东占比 100%。",
        suggestions: ["按月对比"],
      },
    },
    {
      id: 3,
      thread_id: "t1",
      request_id: "r3",
      trace_id: "tr3",
      turn_index: 3,
      user_query: "被停止的问题",
      status: "cancelled",
    },
  ];

  const hydrated = hydrateMessagesFromTurns(turns);
  assert.equal(hydrated.messages.length, 6);
  assert.equal(hydrated.messages[1].content, "查询完成，共 1 行结果。");
  assert.equal(hydrated.messages[1].summaryText, "华东销售额为 12,800 元。");
  assert.equal(hydrated.messages[1].logicCard?.metrics[0].name, "GMV");
  assert.equal(hydrated.messages[1].feedback?.score, 1);

  assert.equal(hydrated.messages[3].content, "华东占比 100%。");
  assert.equal(hydrated.messages[3].result, undefined);

  assert.equal(hydrated.messages[5].status, "cancelled");
  assert.equal(hydrated.messages[5].content, "已停止本次查询");
});
