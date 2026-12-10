/**
 * 聊天消息气泡组件
 * 组合展示用户问题、智能体回复、澄清选项卡片、拒答/能力引导推荐、执行流程、结果表格、可折叠诊断面板及反馈打分
 */
import {
  Bot,
  ChevronDown,
  ChevronUp,
  Copy,
  ExternalLink,
  HelpCircle,
  Sparkles,
  ThumbsDown,
  ThumbsUp,
  UserRound,
} from "lucide-react";
import { useState } from "react";
import { cn, formatTime, toClipboardText } from "../lib/format";
import type { ChatMessage } from "../types/agent";
import { LogicCard } from "./LogicCard";
import { ResultTable } from "./ResultTable";
import { StepRail } from "./StepRail";
import { WarningBanner } from "./WarningBanner";

type MessageBubbleProps = {
  message: ChatMessage;
  isLatestClarification?: boolean;
  isStreaming?: boolean;
  onSelectClarificationOption?: (threadId: string, option: string) => void;
  onUseSuggestion?: (suggestion: string) => void;
  onRetry?: () => void;
  onSubmitFeedback?: (messageId: string, score: 0 | 1, comment?: string) => Promise<void>;
};

export function MessageBubble({
  message,
  isLatestClarification = false,
  isStreaming = false,
  onSelectClarificationOption,
  onUseSuggestion,
  onRetry,
  onSubmitFeedback,
}: MessageBubbleProps) {
  const isUser = message.role === "user";
  const [diagOpen, setDiagOpen] = useState(false);
  const [dislikeOpen, setDislikeOpen] = useState(false);
  const [dislikeReason, setDislikeReason] = useState("");
  const [submittingFeedback, setSubmittingFeedback] = useState(false);

  const hasDataResult =
    !isUser && (message.result !== undefined || Boolean(message.logicCard));
  const isSummarizing =
    !isUser &&
    message.status === "streaming" &&
    Boolean(
      message.steps?.some(
        (s) => s.step === "生成业务结论" && s.status === "running",
      ),
    );
  const showSummaryCard =
    hasDataResult && (Boolean(message.summaryText) || isSummarizing);
  const topText =
    !isUser && !hasDataResult && message.summaryText
      ? message.summaryText
      : message.content;

  const copy = async () => {
    const text = message.result
      ? toClipboardText(message.result)
      : message.summaryText || message.content;
    await navigator.clipboard.writeText(text);
  };

  const copySql = async () => {
    if (message.trace?.sql) {
      await navigator.clipboard.writeText(message.trace.sql);
    }
  };

  const handleFeedback = async (score: 0 | 1, comment?: string) => {
    if (!onSubmitFeedback || submittingFeedback || message.feedback) return;
    setSubmittingFeedback(true);
    try {
      await onSubmitFeedback(message.id, score, comment);
      setDislikeOpen(false);
    } finally {
      setSubmittingFeedback(false);
    }
  };

  return (
    <article className={cn("group flex gap-3", isUser && "justify-end")}>
      {!isUser && (
        <div className="mt-1 grid h-9 w-9 shrink-0 place-items-center rounded-full bg-ink text-parchment">
          <Bot className="h-4 w-4" aria-hidden="true" />
        </div>
      )}

      <div
        className={cn(
          "min-w-0 max-w-[920px] flex-1",
          isUser && "flex max-w-[760px] justify-end",
        )}
      >
        <div
          className={cn(
            "relative border px-5 py-4 shadow-line",
            isUser
              ? "border-ink/80 bg-ink text-parchment"
              : "border-ink/10 bg-[#fffaf1]/78 text-ink backdrop-blur",
          )}
        >
          <div className="flex items-start justify-between gap-3">
            <p className="whitespace-pre-wrap text-[15px] leading-7">{topText}</p>
            {!isUser && message.status !== "streaming" && (
              <button
                type="button"
                onClick={copy}
                className="shrink-0 rounded-full p-1.5 text-ink/45 opacity-0 outline-none transition hover:bg-ink/5 hover:text-ink focus:opacity-100 focus:ring-2 focus:ring-moss/40 group-hover:opacity-100"
                title="复制"
                aria-label="复制"
              >
                <Copy className="h-4 w-4" aria-hidden="true" />
              </button>
            )}
          </div>

          {!isUser && message.clarify && (
            <div className="mt-3 border border-brass/35 bg-brass/10 px-4 py-3">
              <div className="mb-2 flex items-center justify-between text-xs text-ink/65">
                <span className="inline-flex items-center gap-1.5 font-semibold">
                  <HelpCircle className="h-3.5 w-3.5 text-brass" aria-hidden="true" />
                  需要补充确认
                </span>
                <span>
                  第 {message.clarify.round}/{message.clarify.maxRounds} 轮
                </span>
              </div>
              {message.clarify.options.length > 0 && (
                <div className="flex flex-wrap gap-2">
                  {message.clarify.options.map((option) => (
                    <button
                      key={option}
                      type="button"
                      disabled={!isLatestClarification || isStreaming}
                      onClick={() =>
                        onSelectClarificationOption?.(message.clarify!.threadId, option)
                      }
                      className="border border-ink/15 bg-white/80 px-3 py-1.5 text-sm font-medium text-ink transition hover:border-moss hover:bg-moss/10 disabled:cursor-not-allowed disabled:opacity-50"
                    >
                      {option}
                    </button>
                  ))}
                </div>
              )}
            </div>
          )}

          {!isUser && message.suggestions && message.suggestions.length > 0 && (
            <div className="mt-3 border border-ink/10 bg-white/50 px-4 py-3">
              <div className="mb-2 text-xs font-semibold text-ink/55">你可以这样问：</div>
              <div className="flex flex-wrap gap-2">
                {message.suggestions.map((suggestion) => (
                  <button
                    key={suggestion}
                    type="button"
                    disabled={isStreaming}
                    onClick={() => onUseSuggestion?.(suggestion)}
                    className="border border-ink/15 bg-white/85 px-3 py-1.5 text-xs text-ink/80 transition hover:border-moss hover:text-ink disabled:cursor-not-allowed disabled:opacity-50"
                  >
                    {suggestion}
                  </button>
                ))}
              </div>
            </div>
          )}

          {!isUser && message.statusNotice && message.status === "streaming" && (
            <div className="mt-3 border border-brass/35 bg-brass/10 px-3 py-2 text-xs text-ink/80">
              {message.statusNotice}
            </div>
          )}

          {message.error && (
            <div className="mt-3 flex items-center justify-between gap-3 border border-tomato/30 bg-tomato/10 px-3 py-2 text-sm text-tomato">
              <span>{message.error}</span>
              {onRetry && !isStreaming && (
                <button
                  type="button"
                  onClick={onRetry}
                  className="shrink-0 border border-tomato/40 bg-white/80 px-2.5 py-1 text-xs font-medium text-tomato transition hover:bg-white"
                >
                  重试
                </button>
              )}
            </div>
          )}

          {!isUser && <StepRail steps={message.steps} />}
          {showSummaryCard && (
            <section
              aria-label="业务结论"
              className="mt-4 border border-moss/30 bg-moss/5 px-4 py-3 text-ink"
            >
              <div className="mb-1.5 flex items-center justify-between gap-2">
                <span className="inline-flex items-center gap-1.5 text-xs font-semibold text-ink">
                  <Sparkles className="h-3.5 w-3.5 text-moss" aria-hidden="true" />
                  业务结论
                </span>
                {isSummarizing && (
                  <span className="text-[11px] text-brass">生成中…</span>
                )}
              </div>
              <p className="whitespace-pre-wrap text-[14px] leading-6 text-ink/90">
                {message.summaryText || "正在结合查询口径与数据结果生成业务结论..."}
              </p>
            </section>
          )}
          {!isUser && <WarningBanner warnings={message.warnings} />}
          {!isUser && message.logicCard && <LogicCard card={message.logicCard} />}
          {!isUser && message.result !== undefined && (
            <ResultTable data={message.result} columnMeta={message.columnMeta} />
          )}

          {!isUser && message.trace && (
            <div className="mt-4 border border-ink/10 bg-white/45 px-3 py-2 text-xs">
              <button
                type="button"
                onClick={() => setDiagOpen((v) => !v)}
                className="flex w-full items-center justify-between gap-2 text-left font-medium text-ink/70 hover:text-ink"
              >
                <span>
                  执行详情 · 耗时 {message.trace.total_duration_ms}ms · Tokens{" "}
                  {message.trace.token_usage.total_tokens}
                </span>
                {diagOpen ? (
                  <ChevronUp className="h-4 w-4" aria-hidden="true" />
                ) : (
                  <ChevronDown className="h-4 w-4" aria-hidden="true" />
                )}
              </button>

              {diagOpen && (
                <div className="mt-3 space-y-2 border-t border-ink/10 pt-2.5 text-ink/75">
                  <div className="grid gap-1 sm:grid-cols-2">
                    <div>意图判定：{message.trace.intent ?? "-"}</div>
                    <div>执行结果：{message.trace.outcome ?? "-"}</div>
                    <div className="truncate font-mono">
                      request_id: {message.trace.request_id}
                    </div>
                    <div className="truncate font-mono">
                      trace_id: {message.trace.trace_id}
                    </div>
                    {message.trace.degraded_nodes &&
                      message.trace.degraded_nodes.length > 0 && (
                        <div className="text-brass sm:col-span-2">
                          降级节点：{message.trace.degraded_nodes.join("、")}
                        </div>
                      )}
                  </div>
                  {message.trace.sql && (
                    <div>
                      <div className="mb-1 flex items-center justify-between">
                        <span className="font-semibold">最终 SQL：</span>
                        <button
                          type="button"
                          onClick={copySql}
                          className="inline-flex items-center gap-1 text-moss hover:underline"
                        >
                          <Copy className="h-3 w-3" aria-hidden="true" />
                          复制 SQL
                        </button>
                      </div>
                      <pre className="overflow-x-auto bg-ink/5 p-2 font-mono text-[11px] leading-5">
                        {message.trace.sql}
                      </pre>
                    </div>
                  )}
                  {message.trace.langfuse_url && (
                    <div>
                      <a
                        href={message.trace.langfuse_url}
                        target="_blank"
                        rel="noreferrer"
                        className="inline-flex items-center gap-1 text-moss hover:underline"
                      >
                        在 Langfuse 中查看完整链路
                        <ExternalLink className="h-3 w-3" aria-hidden="true" />
                      </a>
                    </div>
                  )}
                </div>
              )}
            </div>
          )}

          <div
            className={cn(
              "mt-3 flex items-center justify-between gap-3 text-xs",
              isUser ? "text-parchment/55" : "text-ink/45",
            )}
          >
            <span>{formatTime(message.createdAt)}</span>

            {!isUser && message.status === "done" && message.trace && onSubmitFeedback && (
              <div className="flex items-center gap-2">
                {message.feedback ? (
                  <span className="text-moss">
                    已反馈（{message.feedback.score === 1 ? "有帮助" : "待改进"}）
                  </span>
                ) : (
                  <>
                    <button
                      type="button"
                      disabled={submittingFeedback}
                      onClick={() => handleFeedback(1)}
                      className="rounded p-1 text-ink/50 transition hover:bg-moss/10 hover:text-moss"
                      title="有帮助"
                      aria-label="有帮助"
                    >
                      <ThumbsUp className="h-3.5 w-3.5" aria-hidden="true" />
                    </button>
                    <button
                      type="button"
                      disabled={submittingFeedback}
                      onClick={() => setDislikeOpen((v) => !v)}
                      className="rounded p-1 text-ink/50 transition hover:bg-tomato/10 hover:text-tomato"
                      title="结果不准确"
                      aria-label="结果不准确"
                    >
                      <ThumbsDown className="h-3.5 w-3.5" aria-hidden="true" />
                    </button>
                  </>
                )}
              </div>
            )}
          </div>

          {dislikeOpen && !message.feedback && (
            <div className="mt-2 flex items-center gap-2 border-t border-ink/10 pt-2">
              <input
                type="text"
                value={dislikeReason}
                onChange={(e) => setDislikeReason(e.target.value)}
                placeholder="可选：简述原因（如口径不对、缺少筛选条件）"
                className="flex-1 border border-ink/15 bg-white/80 px-2.5 py-1 text-xs text-ink outline-none"
              />
              <button
                type="button"
                disabled={submittingFeedback}
                onClick={() => handleFeedback(0, dislikeReason.trim() || undefined)}
                className="bg-ink px-3 py-1 text-xs font-medium text-parchment hover:bg-soot"
              >
                提交
              </button>
            </div>
          )}
        </div>
      </div>

      {isUser && (
        <div className="mt-1 grid h-9 w-9 shrink-0 place-items-center rounded-full bg-moss text-white">
          <UserRound className="h-4 w-4" aria-hidden="true" />
        </div>
      )}
    </article>
  );
}
