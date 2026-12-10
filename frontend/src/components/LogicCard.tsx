/**
 * 人话版「查询口径卡片」组件
 * 严格基于后端 sqlglot AST 确定性解析结果渲染：指标认证状态、时间范围、生效筛选条件、分组排序与来源表
 */
import { BadgeCheck, CalendarClock, Database, Filter, Layers, ListOrdered } from "lucide-react";
import type { LogicCardData } from "../types/agent";

export function LogicCard({ card }: { card: LogicCardData }) {
  return (
    <section
      aria-label="查询口径卡片"
      className="mt-3 border border-moss/25 bg-[#f7f4ec] px-4 py-3 text-xs text-ink"
    >
      <div className="mb-2 flex flex-wrap items-center justify-between gap-2 border-b border-ink/10 pb-2">
        <span className="font-semibold text-ink">查询口径说明</span>
        <div className="flex flex-wrap gap-1.5">
          {card.metrics.map((m) => (
            <span
              key={m.name}
              title={m.definition || m.name}
              className={
                m.certified
                  ? "inline-flex items-center gap-1 border border-moss/35 bg-moss/10 px-2 py-0.5 font-medium text-moss"
                  : "inline-flex items-center gap-1 border border-ink/15 bg-white/70 px-2 py-0.5 text-ink/70"
              }
            >
              {m.certified && <BadgeCheck className="h-3 w-3" aria-hidden="true" />}
              {m.name}
              {m.certified ? "（认证口径）" : "（临时计算）"}
            </span>
          ))}
        </div>
      </div>

      <div className="grid gap-1.5 sm:grid-cols-2">
        <div className="flex items-start gap-1.5">
          <CalendarClock className="mt-0.5 h-3.5 w-3.5 shrink-0 text-ink/50" aria-hidden="true" />
          <span>
            <strong className="font-medium text-ink/75">时间范围：</strong>
            {card.time_range || "全量历史数据"}
          </span>
        </div>

        <div className="flex items-start gap-1.5">
          <Database className="mt-0.5 h-3.5 w-3.5 shrink-0 text-ink/50" aria-hidden="true" />
          <span>
            <strong className="font-medium text-ink/75">来源表：</strong>
            {card.source_tables.length > 0 ? card.source_tables.join("、") : "-"}
          </span>
        </div>

        <div className="flex items-start gap-1.5 sm:col-span-2">
          <Filter className="mt-0.5 h-3.5 w-3.5 shrink-0 text-ink/50" aria-hidden="true" />
          <span>
            <strong className="font-medium text-ink/75">生效筛选：</strong>
            {card.filters.length > 0 ? card.filters.join(" 且 ") : "无额外筛选"}
          </span>
        </div>

        {card.dimensions.length > 0 && (
          <div className="flex items-start gap-1.5">
            <Layers className="mt-0.5 h-3.5 w-3.5 shrink-0 text-ink/50" aria-hidden="true" />
            <span>
              <strong className="font-medium text-ink/75">分组维度：</strong>
              {card.dimensions.join("、")}
            </span>
          </div>
        )}

        <div className="flex items-start gap-1.5">
          <ListOrdered className="mt-0.5 h-3.5 w-3.5 shrink-0 text-ink/50" aria-hidden="true" />
          <span>
            <strong className="font-medium text-ink/75">排序与上限：</strong>
            {card.order_and_limit}
          </span>
        </div>
      </div>
    </section>
  );
}
