/**
 * 智能体接口客户端
 * 封装后端 /api/query、/api/query/{id}/cancel、/api/conversations 与 /api/feedback 接口，
 * 并自动在本地生成并持久化匿名 X-User-Id 透传至后端实现轻量用户隔离。
 */
import type {
  AgentEvent,
  ConversationSummary,
  ConversationTurnRecord,
  FeedbackPayload,
} from "../types/agent";

const API_BASE_URL = import.meta.env.VITE_API_BASE_URL?.replace(/\/$/, "") ?? "";
const USER_ID_STORAGE_KEY = "shopkeeper_user_id";

export function getOrCreateUserId(): string {
  try {
    const existing = window.localStorage.getItem(USER_ID_STORAGE_KEY);
    if (existing && existing.trim()) return existing.trim();
    const generated =
      crypto.randomUUID?.() ?? `u-${Date.now()}-${Math.random().toString(16).slice(2)}`;
    window.localStorage.setItem(USER_ID_STORAGE_KEY, generated);
    return generated;
  } catch {
    return "anonymous";
  }
}

function authHeaders(extra?: Record<string, string>): Record<string, string> {
  return {
    "X-User-Id": getOrCreateUserId(),
    ...extra,
  };
}

export type QueryRequest =
  | string
  | {
      query: string;
      thread_id?: string;
      is_clarification_reply?: boolean;
    };

type QueryOptions = {
  signal?: AbortSignal;
  onEvent: (event: AgentEvent) => void;
};

export async function streamQuery(input: QueryRequest, options: QueryOptions) {
  const payload = typeof input === "string" ? { query: input } : input;
  const response = await fetch(`${API_BASE_URL}/api/query`, {
    method: "POST",
    headers: authHeaders({
      "Content-Type": "application/json",
      Accept: "text/event-stream",
    }),
    body: JSON.stringify(payload),
    signal: options.signal,
  });

  if (!response.ok) {
    if (response.status === 409) {
      throw new Error("当前会话上一轮查询尚未结束，请等待完成或点击停止后再提问。");
    }
    throw new Error(`接口请求失败：HTTP ${response.status}`);
  }

  if (!response.body) {
    throw new Error("浏览器未返回可读取的流式响应。");
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";

  while (true) {
    const { value, done } = await reader.read();
    if (done) break;

    buffer += decoder.decode(value, { stream: true });
    const chunks = buffer.split(/\n\n/);
    buffer = chunks.pop() ?? "";

    for (const chunk of chunks) {
      const event = parseSseChunk(chunk);
      if (event) {
        options.onEvent(event);
      }
    }
  }

  buffer += decoder.decode();
  const tail = parseSseChunk(buffer);
  if (tail) {
    options.onEvent(tail);
  }
}

export async function cancelQuery(requestId: string): Promise<void> {
  try {
    await fetch(`${API_BASE_URL}/api/query/${encodeURIComponent(requestId)}/cancel`, {
      method: "POST",
      headers: authHeaders(),
      keepalive: true,
    });
  } catch {
    // 连接中断时静默忽略取消接口网络错误
  }
}

export async function submitFeedback(payload: FeedbackPayload): Promise<void> {
  const response = await fetch(`${API_BASE_URL}/api/feedback`, {
    method: "POST",
    headers: authHeaders({
      "Content-Type": "application/json",
    }),
    body: JSON.stringify(payload),
  });
  if (!response.ok) {
    throw new Error(`反馈提交失败：HTTP ${response.status}`);
  }
}

export async function listConversations(): Promise<ConversationSummary[]> {
  const response = await fetch(`${API_BASE_URL}/api/conversations`, {
    headers: authHeaders(),
  });
  if (!response.ok) {
    throw new Error(`获取历史会话失败：HTTP ${response.status}`);
  }
  const data = (await response.json()) as { items?: ConversationSummary[] };
  return data.items ?? [];
}

export async function getConversationTurns(
  threadId: string,
): Promise<ConversationTurnRecord[]> {
  const response = await fetch(
    `${API_BASE_URL}/api/conversations/${encodeURIComponent(threadId)}/turns`,
    {
      headers: authHeaders(),
    },
  );
  if (!response.ok) {
    throw new Error(`获取会话记录失败：HTTP ${response.status}`);
  }
  const data = (await response.json()) as { turns?: ConversationTurnRecord[] };
  return data.turns ?? [];
}

export async function renameConversation(
  threadId: string,
  title: string,
): Promise<ConversationSummary> {
  const response = await fetch(
    `${API_BASE_URL}/api/conversations/${encodeURIComponent(threadId)}`,
    {
      method: "PATCH",
      headers: authHeaders({ "Content-Type": "application/json" }),
      body: JSON.stringify({ title }),
    },
  );
  if (!response.ok) {
    throw new Error(`重命名会话失败：HTTP ${response.status}`);
  }
  return (await response.json()) as ConversationSummary;
}

export async function deleteConversation(threadId: string): Promise<void> {
  const response = await fetch(
    `${API_BASE_URL}/api/conversations/${encodeURIComponent(threadId)}`,
    {
      method: "DELETE",
      headers: authHeaders(),
    },
  );
  if (!response.ok) {
    throw new Error(`删除会话失败：HTTP ${response.status}`);
  }
}

export function parseSseChunk(chunk: string): AgentEvent | null {
  const payload = chunk
    .split("\n")
    .filter((line) => line.startsWith("data:"))
    .map((line) => line.replace(/^data:\s?/, ""))
    .join("\n")
    .trim();

  if (!payload) return null;

  try {
    return JSON.parse(payload) as AgentEvent;
  } catch {
    return {
      type: "error",
      message: `无法解析后端事件：${payload}`,
    };
  }
}
