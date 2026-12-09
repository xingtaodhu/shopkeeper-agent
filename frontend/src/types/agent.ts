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
  statusNotice?: string;
  error?: string;
  errorCategory?: string;
  clarify?: PendingClarification;
  rejectReason?: string;
  suggestions?: string[];
  trace?: TraceInfo;
  feedback?: FeedbackState;
};
