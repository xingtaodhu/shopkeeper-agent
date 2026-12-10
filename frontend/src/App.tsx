/**
 * 前端应用主组件
 * 负责多会话侧边栏管理、页面刷新恢复、HITL 澄清恢复、SSE 事件消费、诊断面板与反馈提交
 */
import {
  Activity,
  BarChart3,
  Check,
  ChevronDown,
  ChevronRight,
  Eraser,
  History,
  Leaf,
  MessageSquare,
  MessageSquarePlus,
  Pencil,
  Server,
  Trash2,
  X,
} from "lucide-react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Composer } from "./components/Composer";
import { EmptyState } from "./components/EmptyState";
import { MessageBubble } from "./components/MessageBubble";
import {
  cancelQuery,
  deleteConversation,
  getConversationTurns,
  listConversations,
  renameConversation,
  streamQuery,
  submitFeedback,
  type QueryRequest,
} from "./lib/agentApi";
import { applyAgentEvent, hydrateMessagesFromTurns } from "./lib/agentReducer";
import { cn, summarizeResult } from "./lib/format";
import type {
  AgentEvent,
  ChatMessage,
  ConversationSummary,
  PendingClarification,
} from "./types/agent";

const examples = [
  "统计 2025 年第一季度各大区的 GMV，并按 GMV 从高到低排序",
  "统计 2025 年 3 月各商品品类的销量和销售额",
  "查询华东地区 2025 年第一季度销售额最高的前 5 个商品",
  "按会员等级统计 2025 年第一季度的订单数和销售额",
];

const API_BASE_URL = import.meta.env.VITE_API_BASE_URL || "Vite /api proxy";
const ACTIVE_THREAD_STORAGE_KEY = "shopkeeper_active_thread_id";

function makeId() {
  return crypto.randomUUID?.() ?? `${Date.now()}-${Math.random().toString(16).slice(2)}`;
}

export default function App() {
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [draft, setDraft] = useState("");
  const [activeController, setActiveController] = useState<AbortController | null>(null);
  const [activeRequestId, setActiveRequestId] = useState<string | null>(null);
  const [activeThreadId, setActiveThreadId] = useState<string | null>(() => {
    try {
      return window.localStorage.getItem(ACTIVE_THREAD_STORAGE_KEY);
    } catch {
      return null;
    }
  });
  const [conversations, setConversations] = useState<ConversationSummary[]>([]);
  const [editingThreadId, setEditingThreadId] = useState<string | null>(null);
  const [editingTitle, setEditingTitle] = useState("");
  const [examplesOpen, setExamplesOpen] = useState(false);
  const [pendingClarification, setPendingClarification] =
    useState<PendingClarification | null>(null);
  const scrollRef = useRef<HTMLDivElement | null>(null);

  const isStreaming = Boolean(activeController);
  const canSubmit = draft.trim().length > 0 && !isStreaming;

  const completedCount = useMemo(
    () =>
      messages.filter((message) => message.role === "assistant" && message.status === "done")
        .length,
    [messages],
  );

  const persistActiveThread = useCallback((threadId: string | null) => {
    setActiveThreadId(threadId);
    try {
      if (threadId) {
        window.localStorage.setItem(ACTIVE_THREAD_STORAGE_KEY, threadId);
      } else {
        window.localStorage.removeItem(ACTIVE_THREAD_STORAGE_KEY);
      }
    } catch {
      // ignore storage errors
    }
  }, []);

  const refreshConversations = useCallback(async () => {
    try {
      const items = await listConversations();
      setConversations(items);
    } catch {
      // 后端不可达或未开启会话列表时静默降级
    }
  }, []);

  const loadConversation = useCallback(
    async (threadId: string) => {
      if (isStreaming) return;
      try {
        const turns = await getConversationTurns(threadId);
        const hydrated = hydrateMessagesFromTurns(turns);
        setMessages(hydrated.messages);
        setPendingClarification(hydrated.pendingClarification);
        persistActiveThread(threadId);
      } catch {
        persistActiveThread(null);
      }
    },
    [isStreaming, persistActiveThread],
  );

  useEffect(() => {
    void refreshConversations();
    if (activeThreadId) {
      void loadConversation(activeThreadId);
    }
    // 仅在首次挂载时自动恢复会话
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    scrollRef.current?.scrollTo({
      top: scrollRef.current.scrollHeight,
      behavior: "smooth",
    });
  }, [messages]);

  const startQuery = async (
    rawQuery = draft,
    clarifyOverride?: { threadId: string },
    threadOverride?: string | null,
  ) => {
    const query = rawQuery.trim();
    if (!query || isStreaming) return;

    const resumeThreadId = clarifyOverride?.threadId ?? pendingClarification?.threadId;
    const isClarificationReply = Boolean(resumeThreadId);
    const targetThreadId =
      resumeThreadId ?? (threadOverride !== undefined ? threadOverride : activeThreadId);

    const userMessage: ChatMessage = {
      id: makeId(),
      role: "user",
      content: query,
      createdAt: Date.now(),
    };

    const assistantId = makeId();
    const assistantMessage: ChatMessage = {
      id: assistantId,
      role: "assistant",
      content: "正在连接问数智能体...",
      createdAt: Date.now(),
      status: "streaming",
      steps: [],
    };

    const controller = new AbortController();
    setActiveController(controller);
    if (!clarifyOverride) {
      setDraft("");
    }
    setPendingClarification(null);
    setMessages((current) => [...current, userMessage, assistantMessage]);

    const onEvent = (event: AgentEvent) => {
      if (event.type === "meta") {
        setActiveRequestId(event.request_id);
        if (event.thread_id) {
          persistActiveThread(event.thread_id);
        }
      }
      if (event.type === "clarify") {
        setPendingClarification({
          threadId: event.thread_id,
          question: event.question,
          options: event.options,
          round: event.round,
          maxRounds: event.max_rounds,
        });
      }
      setMessages((current) =>
        current.map((message) =>
          message.id === assistantId ? applyAgentEvent(message, event) : message,
        ),
      );
    };

    try {
      const requestPayload: QueryRequest = isClarificationReply
        ? { query, thread_id: resumeThreadId, is_clarification_reply: true }
        : targetThreadId
          ? { query, thread_id: targetThreadId }
          : { query };

      await streamQuery(requestPayload, { signal: controller.signal, onEvent });
      setMessages((current) =>
        current.map((message) =>
          message.id === assistantId && message.status === "streaming"
            ? {
                ...message,
                status: "done",
                content:
                  message.result !== undefined
                    ? summarizeResult(message.result)
                    : message.summaryText || "流程已结束，后端未返回查询结果。",
              }
            : message,
        ),
      );
    } catch (error) {
      const isAbort = error instanceof DOMException && error.name === "AbortError";
      setMessages((current) =>
        current.map((message) =>
          message.id === assistantId
            ? {
                ...message,
                status: isAbort ? "cancelled" : "error",
                statusNotice: undefined,
                content: isAbort ? "已停止本次查询" : "无法连接问数接口。",
                error: isAbort
                  ? undefined
                  : error instanceof Error
                    ? error.message
                    : String(error),
              }
            : message,
        ),
      );
    } finally {
      setActiveController(null);
      setActiveRequestId(null);
      void refreshConversations();
    }
  };

  const handleFeedback = async (messageId: string, score: 0 | 1, comment?: string) => {
    const target = messages.find((m) => m.id === messageId);
    if (!target?.trace) return;

    await submitFeedback({
      trace_id: target.trace.trace_id,
      thread_id: target.trace.thread_id,
      request_id: target.trace.request_id,
      score,
      comment,
    });

    setMessages((current) =>
      current.map((m) =>
        m.id === messageId
          ? { ...m, feedback: { score, comment, submittedAt: Date.now() } }
          : m,
      ),
    );
  };

  const stopQuery = () => {
    if (activeRequestId) {
      void cancelQuery(activeRequestId);
    }
    activeController?.abort();
  };

  const clearConversation = () => {
    if (isStreaming) return;
    setMessages([]);
    setDraft("");
    setPendingClarification(null);
    persistActiveThread(null);
  };

  const handleRenameSubmit = async (threadId: string) => {
    const nextTitle = editingTitle.trim();
    setEditingThreadId(null);
    if (!nextTitle) return;
    try {
      await renameConversation(threadId, nextTitle);
      await refreshConversations();
    } catch {
      // ignore
    }
  };

  const handleDeleteConversation = async (threadId: string) => {
    if (isStreaming) return;
    try {
      await deleteConversation(threadId);
      if (activeThreadId === threadId) {
        clearConversation();
      }
      await refreshConversations();
    } catch {
      // ignore
    }
  };

  return (
    <div className="h-dvh overflow-hidden bg-parchment text-ink">
      <div className="pointer-events-none fixed inset-0 bg-[linear-gradient(90deg,rgba(32,32,29,0.045)_1px,transparent_1px),linear-gradient(rgba(32,32,29,0.035)_1px,transparent_1px)] bg-[size:48px_48px]" />
      <div className="pointer-events-none fixed inset-0 grain" />

      <div className="relative grid h-full min-h-0 overflow-hidden lg:grid-cols-[300px_minmax(0,1fr)]">
        <aside className="hidden min-h-0 border-r border-ink/10 bg-[#efe6d8]/85 backdrop-blur lg:flex lg:flex-col">
          <div className="border-b border-ink/10 px-5 py-5">
            <div className="flex items-center gap-3">
              <div className="grid h-10 w-10 place-items-center bg-ink text-parchment">
                <BarChart3 className="h-5 w-5" aria-hidden="true" />
              </div>
              <div>
                <div className="text-base font-semibold tracking-[0.02em]">电商问数</div>
                <div className="text-xs text-ink/50">shopkeeper-agent</div>
              </div>
            </div>
          </div>

          <div className="min-h-0 flex-1 space-y-5 overflow-y-auto px-4 py-4">
            <button
              type="button"
              onClick={clearConversation}
              disabled={isStreaming}
              className="flex h-11 w-full items-center justify-center gap-2 bg-ink text-sm font-semibold text-parchment transition hover:bg-soot disabled:cursor-not-allowed disabled:bg-ink/35"
            >
              <MessageSquarePlus className="h-4 w-4" aria-hidden="true" />
              新会话
            </button>

            <section>
              <div className="mb-2 flex items-center gap-2 px-1 text-xs font-semibold uppercase tracking-[0.16em] text-ink/45">
                <History className="h-3.5 w-3.5" aria-hidden="true" />
                历史会话
              </div>
              {conversations.length === 0 ? (
                <div className="border border-dashed border-ink/10 px-3 py-3 text-xs text-ink/45">
                  暂无历史记录，发起提问后将自动保存。
                </div>
              ) : (
                <div className="space-y-1.5">
                  {conversations.map((conv) => {
                    const isActive = conv.thread_id === activeThreadId;
                    const isEditing = editingThreadId === conv.thread_id;
                    return (
                      <div
                        key={conv.thread_id}
                        className={cn(
                          "group flex items-center justify-between gap-1 border px-2.5 py-2 text-sm transition",
                          isActive
                            ? "border-moss bg-white/85 font-medium text-ink"
                            : "border-ink/10 bg-white/40 text-ink/75 hover:border-moss/35 hover:bg-white/70",
                        )}
                      >
                        {isEditing ? (
                          <div className="flex flex-1 items-center gap-1">
                            <input
                              type="text"
                              value={editingTitle}
                              onChange={(e) => setEditingTitle(e.target.value)}
                              onKeyDown={(e) => {
                                if (e.key === "Enter") {
                                  void handleRenameSubmit(conv.thread_id);
                                } else if (e.key === "Escape") {
                                  setEditingThreadId(null);
                                }
                              }}
                              autoFocus
                              className="min-w-0 flex-1 border border-ink/20 bg-white px-1.5 py-0.5 text-xs outline-none"
                            />
                            <button
                              type="button"
                              onClick={() => void handleRenameSubmit(conv.thread_id)}
                              className="p-0.5 text-moss hover:text-ink"
                              aria-label="确认重命名"
                            >
                              <Check className="h-3.5 w-3.5" />
                            </button>
                            <button
                              type="button"
                              onClick={() => setEditingThreadId(null)}
                              className="p-0.5 text-ink/45 hover:text-ink"
                              aria-label="取消重命名"
                            >
                              <X className="h-3.5 w-3.5" />
                            </button>
                          </div>
                        ) : (
                          <>
                            <button
                              type="button"
                              disabled={isStreaming}
                              onClick={() => void loadConversation(conv.thread_id)}
                              className="flex min-w-0 flex-1 items-center gap-2 text-left disabled:cursor-not-allowed"
                            >
                              <MessageSquare
                                className="h-3.5 w-3.5 shrink-0 text-ink/45"
                                aria-hidden="true"
                              />
                              <span className="truncate">{conv.title}</span>
                            </button>
                            <div className="flex shrink-0 items-center gap-0.5 opacity-0 transition group-hover:opacity-100">
                              <button
                                type="button"
                                disabled={isStreaming}
                                onClick={() => {
                                  setEditingThreadId(conv.thread_id);
                                  setEditingTitle(conv.title);
                                }}
                                className="p-1 text-ink/45 hover:text-ink"
                                title="重命名"
                                aria-label="重命名"
                              >
                                <Pencil className="h-3 w-3" />
                              </button>
                              <button
                                type="button"
                                disabled={isStreaming}
                                onClick={() => void handleDeleteConversation(conv.thread_id)}
                                className="p-1 text-ink/45 hover:text-tomato"
                                title="删除"
                                aria-label="删除"
                              >
                                <Trash2 className="h-3 w-3" />
                              </button>
                            </div>
                          </>
                        )}
                      </div>
                    );
                  })}
                </div>
              )}
            </section>

            <section>
              <button
                type="button"
                onClick={() => setExamplesOpen((v) => !v)}
                className="mb-2 flex w-full items-center justify-between px-1 text-xs font-semibold uppercase tracking-[0.16em] text-ink/45 hover:text-ink/75"
              >
                <span>问数样例</span>
                {examplesOpen ? (
                  <ChevronDown className="h-3.5 w-3.5" aria-hidden="true" />
                ) : (
                  <ChevronRight className="h-3.5 w-3.5" aria-hidden="true" />
                )}
              </button>
              {examplesOpen && (
                <div className="space-y-2">
                  {examples.map((example) => (
                    <button
                      key={example}
                      type="button"
                      disabled={isStreaming}
                      onClick={() => {
                        setPendingClarification(null);
                        void startQuery(example, undefined, null);
                      }}
                      className="w-full border border-ink/10 bg-white/42 px-3 py-2.5 text-left text-xs leading-5 text-ink/75 transition hover:border-moss/35 hover:bg-white/75 disabled:cursor-not-allowed disabled:opacity-55"
                    >
                      {example}
                    </button>
                  ))}
                </div>
              )}
            </section>
          </div>

          <div className="border-t border-ink/10 p-4">
            <div className="grid gap-2 text-xs text-ink/55">
              <div className="flex items-center justify-between gap-3">
                <span className="inline-flex items-center gap-2">
                  <Server className="h-3.5 w-3.5" aria-hidden="true" />
                  API
                </span>
                <span className="truncate font-mono">{API_BASE_URL}</span>
              </div>
              <div className="flex items-center justify-between">
                <span className="inline-flex items-center gap-2">
                  <Activity className="h-3.5 w-3.5" aria-hidden="true" />
                  完成
                </span>
                <span>{completedCount}</span>
              </div>
            </div>
          </div>
        </aside>

        <main className="flex min-h-0 min-w-0 flex-col overflow-hidden">
          <header className="flex h-16 shrink-0 items-center justify-between border-b border-ink/10 bg-parchment/88 px-4 backdrop-blur lg:px-6">
            <div className="flex min-w-0 items-center gap-3">
              <div className="grid h-9 w-9 shrink-0 place-items-center bg-moss text-white lg:hidden">
                <BarChart3 className="h-4 w-4" aria-hidden="true" />
              </div>
              <div className="min-w-0">
                <div className="truncate text-sm font-semibold text-ink">智能数据分析 Agent</div>
                <div className="truncate text-xs text-ink/45">FastAPI SSE / LangGraph</div>
              </div>
            </div>
            <button
              type="button"
              onClick={clearConversation}
              disabled={messages.length === 0 || isStreaming}
              className={cn(
                "grid h-9 w-9 place-items-center rounded-full text-ink/55 transition hover:bg-ink/5 hover:text-ink disabled:cursor-not-allowed disabled:opacity-35",
              )}
              title="清空"
              aria-label="清空"
            >
              <Eraser className="h-4 w-4" aria-hidden="true" />
            </button>
          </header>

          <div ref={scrollRef} className="min-h-0 flex-1 overflow-y-auto overscroll-contain">
            {messages.length === 0 ? (
              <EmptyState examples={examples} onUseExample={(example) => setDraft(example)} />
            ) : (
              <div className="mx-auto flex max-w-6xl flex-col gap-6 px-4 py-6 lg:px-8">
                {messages.map((message, index) => (
                  <MessageBubble
                    key={message.id}
                    message={message}
                    isStreaming={isStreaming}
                    isLatestClarification={
                      Boolean(pendingClarification) &&
                      index === messages.length - 1 &&
                      message.clarify?.threadId === pendingClarification?.threadId
                    }
                    onSelectClarificationOption={(threadId, option) =>
                      void startQuery(option, { threadId })
                    }
                    onUseSuggestion={(suggestion) => {
                      setPendingClarification(null);
                      void startQuery(suggestion);
                    }}
                    onRetry={
                      index > 0 && messages[index - 1]?.role === "user"
                        ? () => void startQuery(messages[index - 1].content)
                        : undefined
                    }
                    onSubmitFeedback={handleFeedback}
                  />
                ))}
              </div>
            )}
          </div>

          <div className="border-t border-ink/10 bg-[#efe6d8]/45 px-4 py-2 text-center text-xs text-ink/45">
            <span className="inline-flex items-center gap-2">
              <Leaf className="h-3.5 w-3.5 text-moss" aria-hidden="true" />
              {isStreaming ? "运行中" : pendingClarification ? "等待澄清回复" : "就绪"}
            </span>
          </div>
          <Composer
            value={draft}
            disabled={!canSubmit}
            isStreaming={isStreaming}
            pendingClarification={pendingClarification}
            onCancelClarification={() => setPendingClarification(null)}
            onChange={setDraft}
            onSubmit={() => void startQuery()}
            onStop={stopQuery}
          />
        </main>
      </div>
    </div>
  );
}
