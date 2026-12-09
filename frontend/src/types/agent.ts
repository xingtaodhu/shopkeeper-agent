/**
 * 智能体类型定义
 * 定义问数智能体前端使用的 SSE 事件、流程步骤、诊断摘要、反馈和聊天消息类型
 */
export type ProgressStatus = "running" | "success" | "error";

export type TokenUsage = {
  prompt_tokens: number;
  completion_tokens: number;
  total_tokens: number;
};

export type TraceInfo = {
  request_id: string;
  trace_id: string;
  thread_id: string;
  intent?: string | null;
  sql?: string | null;
  outcome?: string;
  total_duration_ms: number;
  llm_calls?: number;
  token_usage: TokenUsage;
  node_timings: Record<string, number>;
  degraded_nodes?: string[];
  langfuse_url?: string | null;
};

export type MetaEvent = {
  type: "meta";
  request_id: string;
  thread_id: string;
};

export type CancelledEvent = {
  type: "cancelled";
  request_id?: string;
  thread_id?: string;
  message: string;
  trace?: TraceInfo;
};

export type LogicCardMetric = {
  name: string;
  certified: boolean;
  definition?: string;
};

export type LogicCardData = {
  metrics: LogicCardMetric[];
  time_range?: string | null;
  filters: string[];
  dimensions: string[];
  order_and_limit: string;
  source_tables: string[];
};

export type ColumnMetaItem = {
  key: string;
  label: string;
  format: "currency" | "percent" | "integer" | "number" | "text" | string;
};

export type ResultWarningItem = {
  level: "info" | "warning" | string;
  code: "TRUNCATED" | "EMPTY" | "HIGH_NULL" | "FILTER_GAP" | string;
  message: string;
};

export type LogicCardEvent = {
  type: "logic_card";
  logic_card: LogicCardData;
  column_meta: ColumnMetaItem[];
  warnings: ResultWarningItem[];
};

export type SummaryDeltaEvent = {
  type: "summary_delta";
  delta: string;
};

export type SummaryDoneEvent = {
  type: "summary_done";
  summary: string;
};

export type StatusNoticeEvent = {
  type: "status_notice";
  message: string;
};

export type ProgressEvent = {
  type: "progress";
  step: string;
  status: ProgressStatus;
  duration_ms?: number;
  detail?: string;
};

export type ClarifyEvent = {
  type: "clarify";
  thread_id: string;
  question: string;
  options: string[];
  round: number;
  max_rounds: number;
};

export type RejectEvent = {
  type: "reject";
  reason: string;
  message: string;
  suggestions: string[];
};

export type AnswerEvent = {
  type: "answer";
  message: string;
  suggestions: string[];
};

export type ResultEvent = {
  type: "result";
  data: unknown;
};

export type TraceEvent = {
  type: "trace";
} & TraceInfo;

export type ErrorEvent = {
  type: "error";
  message: string;
  error_category?: string;
  trace?: TraceInfo;
};

export type AgentEvent =
  | MetaEvent
  | CancelledEvent
  | LogicCardEvent
  | SummaryDeltaEvent
  | SummaryDoneEvent
  | StatusNoticeEvent
  | ProgressEvent
  | ClarifyEvent
  | RejectEvent
  | AnswerEvent
  | ResultEvent
  | TraceEvent
  | ErrorEvent;

export type StepState = {
  step: string;
  status: ProgressStatus;
  updatedAt: number;
  durationMs?: number;
};

export type FeedbackState = {
  score: 0 | 1;
  comment?: string;
  submittedAt: number;
};

export type FeedbackPayload = {
  trace_id: string;
  score: 0 | 1;
  comment?: string;
  thread_id?: string;
  request_id?: string;
};

export type PendingClarification = {
  threadId: string;
  question: string;
  options: string[];
  round: number;
  maxRounds: number;
};

export type ChatMessage = {
  id: string;
  role: "user" | "assistant";
  content: string;
  createdAt: number;
  status?: "streaming" | "clarifying" | "done" | "cancelled" | "error";
  steps?: StepState[];
  result?: unknown;
  logicCard?: LogicCardData;
  columnMeta?: ColumnMetaItem[];
  warnings?: ResultWarningItem[];
  summaryText?: string;
  statusNotice?: string;
  error?: string;
  errorCategory?: string;
  clarify?: PendingClarification;
  rejectReason?: string;
  suggestions?: string[];
  trace?: TraceInfo;
  feedback?: FeedbackState;
};

export type ConversationSummary = {
  thread_id: string;
  user_id: string;
  title: string;
  last_intent?: string | null;
  turn_count: number;
  created_at?: string | null;
  updated_at?: string | null;
};

export type ConversationTurnRecord = {
  id: number;
  thread_id: string;
  request_id: string;
  trace_id: string;
  turn_index: number;
  user_query: string;
  rewritten_query?: string | null;
  intent?: string | null;
  status: string;
  final_sql?: string | null;
  logic_card_json?: Record<string, unknown> | null;
  summary_text?: string | null;
  result_preview_json?: {
    rows?: unknown[];
    column_meta?: unknown[];
    warnings?: unknown[];
    clarify?: ClarifyEvent | null;
    message?: string | null;
    reject_reason?: string | null;
    suggestions?: string[];
  } | null;
  steps_json?: Array<{
    step: string;
    status: ProgressStatus;
    duration_ms?: number;
  }> | null;
  trace_json?: TraceInfo | null;
  feedback_score?: 0 | 1 | null;
  feedback_comment?: string | null;
  created_at?: string | null;
};
