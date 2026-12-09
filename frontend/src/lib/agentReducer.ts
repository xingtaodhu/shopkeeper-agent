/**
 * 智能体 SSE 事件归约器
 * 负责将后端推送的流式事件合并到单条助手消息状态中
 */
import { summarizeResult } from "./format";
import type { AgentEvent, ChatMessage, ProgressEvent, StepState } from "../types/agent";

function upsertStep(steps: StepState[] = [], event: ProgressEvent): StepState[] {
  const next = steps.filter((item) => item.step !== event.step);
  next.push({
    step: event.step,
    status: event.status,
    updatedAt: Date.now(),
    durationMs: event.duration_ms,
  });
  return next;
}

export function applyAgentEvent(message: ChatMessage, event: AgentEvent): ChatMessage {
  if (event.type === "meta") {
    return message;
  }

  if (event.type === "cancelled") {
    return {
      ...message,
      status: "cancelled",
      statusNotice: undefined,
      content: event.message || "已停止本次查询",
      trace: event.trace ?? message.trace,
    };
  }

  if (event.type === "status_notice") {
    return {
      ...message,
      statusNotice: event.message,
    };
  }

  if (event.type === "progress") {
    return {
      ...message,
      content: event.status === "running" ? `正在执行：${event.step}` : message.content,
      steps: upsertStep(message.steps, event),
    };
  }

  if (event.type === "clarify") {
    return {
      ...message,
      status: "clarifying",
      content: event.question,
      clarify: {
        threadId: event.thread_id,
        question: event.question,
        options: event.options,
        round: event.round,
        maxRounds: event.max_rounds,
      },
    };
  }

  if (event.type === "reject") {
    return {
      ...message,
      status: "done",
      content: event.message,
      rejectReason: event.reason,
      suggestions: event.suggestions,
    };
  }

  if (event.type === "answer") {
    return {
      ...message,
      status: "done",
      content: event.message,
      suggestions: event.suggestions,
    };
  }

  if (event.type === "result") {
    return {
      ...message,
      status: "done",
      content: summarizeResult(event.data),
      result: event.data,
    };
  }

  if (event.type === "trace") {
    const { type: _ignored, ...traceInfo } = event;
    return {
      ...message,
      statusNotice: undefined,
      trace: traceInfo,
    };
  }

  return {
    ...message,
    status: "error",
    statusNotice: undefined,
    content: "这次查询没有成功。",
    error: event.message,
    errorCategory: event.error_category,
    trace: event.trace ?? message.trace,
  };
}
