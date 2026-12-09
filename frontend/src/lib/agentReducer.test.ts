import assert from "node:assert/strict";
import test from "node:test";
import { applyAgentEvent, hydrateMessagesFromTurns } from "./agentReducer";
import type { ChatMessage, ConversationTurnRecord } from "../types/agent";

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

test("applyAgentEvent handles status_notice, logic_card, summary streaming, and cancelled", () => {
  let msg = baseAssistant();
  msg = applyAgentEvent(msg, { type: "meta", request_id: "r1", thread_id: "t1" });
  msg = applyAgentEvent(msg, { type: "status_notice", message: "正在切换备用通道重试…" });
  assert.equal(msg.statusNotice, "正在切换备用通道重试…");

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

  msg = applyAgentEvent(msg, { type: "summary_delta", delta: "华东销售额 " });
  msg = applyAgentEvent(msg, { type: "summary_delta", delta: "12,800 元。" });
  assert.equal(msg.summaryText, "华东销售额 12,800 元。");

  msg = applyAgentEvent(msg, { type: "summary_done", summary: "华东销售额 12,800 元。" });
  assert.equal(msg.status, "done");

  const cancelled = applyAgentEvent(baseAssistant(), {
    type: "cancelled",
    message: "已停止本次查询",
  });
  assert.equal(cancelled.status, "cancelled");
  assert.equal(cancelled.content, "已停止本次查询");
});

test("hydrateMessagesFromTurns restores logicCard, warnings, feedback, and cancelled turns", () => {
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
      user_query: "被停止的问题",
      status: "cancelled",
    },
  ];

  const hydrated = hydrateMessagesFromTurns(turns);
  assert.equal(hydrated.messages.length, 4);
  assert.equal(hydrated.messages[1].logicCard?.metrics[0].name, "GMV");
  assert.equal(hydrated.messages[1].feedback?.score, 1);
  assert.equal(hydrated.messages[3].status, "cancelled");
  assert.equal(hydrated.messages[3].content, "已停止本次查询");
});
