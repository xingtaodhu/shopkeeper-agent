/**
 * 主动风险预警条组件
 * 展示截断上限、空结果、高比例空值及筛选条件未生效等提示
 */
import { AlertTriangle, Info } from "lucide-react";
import type { ResultWarningItem } from "../types/agent";

export function WarningBanner({ warnings }: { warnings?: ResultWarningItem[] }) {
  if (!warnings || warnings.length === 0) return null;

  return (
    <div className="mt-3 space-y-2" role="region" aria-label="风险预警">
      {warnings.map((w, idx) => {
        const isWarn = w.level === "warning";
        return (
          <div
            key={`${w.code}-${idx}`}
            className={
              isWarn
                ? "flex items-start gap-2 border border-brass/50 bg-brass/15 px-3 py-2 text-xs text-ink"
                : "flex items-start gap-2 border border-ink/15 bg-white/60 px-3 py-2 text-xs text-ink/80"
            }
          >
            {isWarn ? (
              <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0 text-brass" aria-hidden="true" />
            ) : (
              <Info className="mt-0.5 h-3.5 w-3.5 shrink-0 text-ink/55" aria-hidden="true" />
            )}
            <span>{w.message}</span>
          </div>
        );
      })}
    </div>
  );
}
