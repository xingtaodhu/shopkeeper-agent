/**
 * 聊天输入区组件
 * 处理问题输入、发送、停止当前流式请求以及澄清回复态提示
 */
import { ArrowUp, Square, WandSparkles, X } from "lucide-react";
import { FormEvent, KeyboardEvent, useRef } from "react";
import { cn } from "../lib/format";
import type { PendingClarification } from "../types/agent";

type ComposerProps = {
  value: string;
  disabled: boolean;
  isStreaming: boolean;
  pendingClarification?: PendingClarification | null;
  onCancelClarification?: () => void;
  onChange: (value: string) => void;
  onSubmit: () => void;
  onStop: () => void;
};

export function Composer({
  value,
  disabled,
  isStreaming,
  pendingClarification,
  onCancelClarification,
  onChange,
  onSubmit,
  onStop,
}: ComposerProps) {
  const textareaRef = useRef<HTMLTextAreaElement | null>(null);

  const submit = (event: FormEvent) => {
    event.preventDefault();
    if (!disabled) onSubmit();
  };

  const onKeyDown = (event: KeyboardEvent<HTMLTextAreaElement>) => {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      if (!disabled) onSubmit();
    }
  };

  return (
    <form
      onSubmit={submit}
      className="border-t border-ink/10 bg-parchment/80 px-4 py-4 backdrop-blur"
    >
      {pendingClarification && (
        <div className="mx-auto mb-2 flex max-w-5xl items-center justify-between gap-2 border border-brass/35 bg-brass/10 px-3 py-1.5 text-xs text-ink">
          <span className="truncate">
            正在回复第 {pendingClarification.round}/{pendingClarification.maxRounds} 轮澄清：
            {pendingClarification.question}
          </span>
          <button
            type="button"
            onClick={onCancelClarification}
            className="inline-flex shrink-0 items-center gap-1 text-ink/60 hover:text-ink"
          >
            <X className="h-3.5 w-3.5" aria-hidden="true" />
            取消澄清
          </button>
        </div>
      )}

      <div className="mx-auto flex max-w-5xl items-end gap-3 border border-ink/15 bg-white/75 p-2 shadow-panel">
        <div className="hidden h-11 w-11 shrink-0 place-items-center bg-moss/10 text-moss sm:grid">
          <WandSparkles className="h-5 w-5" aria-hidden="true" />
        </div>
        <textarea
          ref={textareaRef}
          value={value}
          onChange={(event) => onChange(event.target.value)}
          onKeyDown={onKeyDown}
          rows={1}
          placeholder={
            pendingClarification
              ? "输入补充说明以继续原查询（或点击上方选项）..."
              : "问一个电商数据问题..."
          }
          className="max-h-36 min-h-11 flex-1 resize-none bg-transparent px-2 py-3 text-[15px] leading-6 text-ink outline-none placeholder:text-ink/35"
        />
        <button
          type={isStreaming ? "button" : "submit"}
          onClick={isStreaming ? onStop : undefined}
          disabled={!isStreaming && disabled}
          className={cn(
            "grid h-11 w-11 shrink-0 place-items-center rounded-full text-white transition focus:outline-none focus:ring-2 focus:ring-moss/40 focus:ring-offset-2",
            isStreaming
              ? "bg-tomato hover:bg-tomato/90"
              : "bg-ink hover:bg-soot disabled:cursor-not-allowed disabled:bg-ink/25",
          )}
          title={isStreaming ? "停止" : "发送"}
          aria-label={isStreaming ? "停止" : "发送"}
        >
          {isStreaming ? (
            <Square className="h-4 w-4 fill-current" aria-hidden="true" />
          ) : (
            <ArrowUp className="h-5 w-5" aria-hidden="true" />
          )}
        </button>
      </div>
    </form>
  );
}
