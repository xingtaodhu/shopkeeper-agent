/**
 * 查询结果表格组件
 * 支持元数据中文列名映射（保留原英文字段名于悬浮提示）以及金额、百分比、整数等数值格式化
 */
import { Database, FileJson } from "lucide-react";
import type { ColumnMetaItem } from "../types/agent";

function normalizeRows(data: unknown): Array<Record<string, unknown>> {
  if (Array.isArray(data)) {
    return data.map((item, index) =>
      item && typeof item === "object" && !Array.isArray(item)
        ? (item as Record<string, unknown>)
        : { 序号: index + 1, 值: item },
    );
  }

  if (data && typeof data === "object") {
    return [data as Record<string, unknown>];
  }

  return [{ 值: data ?? "" }];
}

function formatCell(value: unknown, format?: string) {
  if (value === null || value === undefined) return "-";
  if (typeof value === "object") return JSON.stringify(value);

  const num = typeof value === "number" ? value : Number(value);
  if (format && !Number.isNaN(num) && String(value).trim() !== "") {
    if (format === "currency") {
      return `¥${num.toLocaleString("zh-CN", {
        minimumFractionDigits: 2,
        maximumFractionDigits: 2,
      })}`;
    }
    if (format === "percent") {
      const pct = Math.abs(num) <= 1 ? num * 100 : num;
      return `${pct.toFixed(2)}%`;
    }
    if (format === "integer") {
      return Math.round(num).toLocaleString("zh-CN");
    }
    if (format === "number") {
      return num.toLocaleString("zh-CN", { maximumFractionDigits: 2 });
    }
  }
  return String(value);
}

export function ResultTable({
  data,
  columnMeta,
}: {
  data: unknown;
  columnMeta?: ColumnMetaItem[];
}) {
  const rows = normalizeRows(data);
  if (Array.isArray(data) && data.length === 0) {
    return (
      <section className="mt-4 border border-dashed border-ink/15 bg-white/50 px-4 py-6 text-center text-xs text-ink/55">
        当前查询条件下暂无匹配数据。
      </section>
    );
  }

  const columns = Array.from(
    rows.reduce((keys, row) => {
      Object.keys(row).forEach((key) => keys.add(key));
      return keys;
    }, new Set<string>()),
  );

  if (columns.length === 0) {
    return null;
  }

  const metaMap = new Map((columnMeta ?? []).map((m) => [m.key, m]));

  return (
    <section className="mt-4 overflow-hidden border border-ink/10 bg-white/70 shadow-line">
      <div className="flex items-center justify-between border-b border-ink/10 px-4 py-3">
        <div className="flex items-center gap-2 text-sm font-semibold text-ink">
          <Database className="h-4 w-4 text-moss" aria-hidden="true" />
          查询结果
        </div>
        <div className="flex items-center gap-2 text-xs text-ink/55">
          <FileJson className="h-3.5 w-3.5" aria-hidden="true" />
          {rows.length} 行
        </div>
      </div>
      <div className="max-h-[360px] overflow-auto">
        <table className="min-w-full border-separate border-spacing-0 text-left text-sm">
          <thead className="sticky top-0 z-10 bg-[#efe6d8]">
            <tr>
              {columns.map((column) => {
                const meta = metaMap.get(column);
                const label = meta?.label || column;
                const showKey = meta && meta.label && meta.label !== column;
                return (
                  <th
                    key={column}
                    scope="col"
                    title={showKey ? `原始字段：${column}` : column}
                    className="border-b border-ink/10 px-4 py-3 font-semibold text-ink/75"
                  >
                    <div>{label}</div>
                    {showKey && (
                      <div className="font-mono text-[10px] font-normal text-ink/40">
                        {column}
                      </div>
                    )}
                  </th>
                );
              })}
            </tr>
          </thead>
          <tbody>
            {rows.map((row, rowIndex) => (
              <tr key={rowIndex} className="odd:bg-white/45 even:bg-white/20">
                {columns.map((column) => {
                  const meta = metaMap.get(column);
                  return (
                    <td key={column} className="border-b border-ink/5 px-4 py-3 text-ink/80">
                      {formatCell(row[column], meta?.format)}
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}
