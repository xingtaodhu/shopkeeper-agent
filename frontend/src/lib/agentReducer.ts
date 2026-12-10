/**
 * 智能体 SSE 事件归约器
 * 负责将后端推送的流式事件合并到单条助手消息状态中
 */
import { summarizeResult } from "./format";
import type {
  AgentEvent,
  ChatMessage,
  ConversationTurnRecord,
  PendingClarification,
  ProgressEvent,
  StepState,
} from "../types/agent";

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

  if (event.type === "logic_card") {
    return {
      ...message,
      logicCard: event.logic_card,
      columnMeta: event.column_meta,
      warnings: event.warnings,
    };
  }

  if (event.type === "summary_delta") {
    return {
      ...message,
      summaryText: (message.summaryText ?? "") + event.delta,
    };
  }

  if (event.type === "summary_done") {
    const summary = event.summary.trim();
    return {
      ...message,
      status: "done",
      summaryText: summary || undefined,
      content:
        message.result !== undefined
          ? summarizeResult(message.result)
          : summary || message.content,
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
      content: summarizeResult(event.data),
      result: event.data,
    };
  }

  if (event.type === "trace") {
    const { type: _ignored, ...traceInfo } = event;
    const nextContent =
      message.result !== undefined && message.content.startsWith("正在执行：")
        ? summarizeResult(message.result)
        : message.content;
    return {
      ...message,
      status: message.status === "streaming" ? "done" : message.status,
      statusNotice: undefined,
      content: nextContent,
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

export function hydrateMessagesFromTurns(turns: ConversationTurnRecord[]): {
  messages: ChatMessage[];
  pendingClarification: PendingClarification | null;
} {
  const messages: ChatMessage[] = [];
  let pendingClarification: PendingClarification | null = null;

  for (const turn of turns) {
    const ts = turn.created_at ? Date.parse(turn.created_at) : Date.now();
    messages.push({
      id: `u-${turn.request_id}`,
      role: "user",
      content: turn.user_query,
      createdAt: Number.isNaN(ts) ? Date.now() : ts,
    });

    const preview = turn.result_preview_json ?? {};
    const clarifyRaw = preview.clarify;
    const clarify: PendingClarification | undefined = clarifyRaw
      ? {
          threadId: clarifyRaw.thread_id || turn.thread_id,
          question: clarifyRaw.question,
          options: clarifyRaw.options ?? [],
          round: clarifyRaw.round ?? 1,
          maxRounds: clarifyRaw.max_rounds ?? 2,
        }
      : undefined;

    const hasResultTable =
      (Array.isArray(preview.rows) && preview.rows.length > 0) ||
      Boolean(turn.logic_card_json);

    let status: ChatMessage["status"] = "done";
    let content = turn.summary_text || preview.message || "";
    if (turn.status === "cancelled") {
      status = "cancelled";
      content = "已停止本次查询";
    } else if (turn.status === "error") {
      status = "error";
      content = turn.summary_text || "这次查询没有成功。";
    } else if (turn.status === "clarifying") {
      status = "clarifying";
      content = clarify?.question || content || "需要补充确认";
      pendingClarification = clarify ?? null;
    } else {
      pendingClarification = null;
      if (hasResultTable) {
        content = Array.isArray(preview.rows)
          ? summarizeResult(preview.rows)
          : preview.message || "查询完成。";
      } else if (!content && Array.isArray(preview.rows)) {
        content = summarizeResult(preview.rows);
      }
    }

    const steps: StepState[] | undefined = turn.steps_json?.map((s) => ({
      step: s.step,
      status: s.status,
      updatedAt: Number.isNaN(ts) ? Date.now() : ts,
      durationMs: s.duration_ms,
    }));

    messages.push({
      id: `a-${turn.request_id}`,
      role: "assistant",
      content,
      createdAt: Number.isNaN(ts) ? Date.now() : ts,
      status,
      steps,
      result: hasResultTable ? preview.rows : undefined,
      logicCard: (turn.logic_card_json as ChatMessage["logicCard"]) ?? undefined,
      columnMeta: (preview.column_meta as ChatMessage["columnMeta"]) ?? undefined,
      warnings: (preview.warnings as ChatMessage["warnings"]) ?? undefined,
      summaryText: turn.summary_text ?? undefined,
      error: turn.status === "error" ? turn.summary_text || "查询失败" : undefined,
      clarify,
      rejectReason: preview.reject_reason ?? undefined,
      suggestions: preview.suggestions,
      trace: turn.trace_json ?? undefined,
      feedback:
        turn.feedback_score === 0 || turn.feedback_score === 1
          ? {
              score: turn.feedback_score,
              comment: turn.feedback_comment ?? undefined,
              submittedAt: Number.isNaN(ts) ? Date.now() : ts,
            }
          : undefined,
    });
  }

  return { messages, pendingClarification };
}
