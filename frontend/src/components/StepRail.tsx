/**
 * 智能体执行流程图组件
 * 按 LangGraph 节点拓扑展示各步骤状态与单节点耗时
 */
import { Check, ChevronDown, ChevronUp, Circle, LoaderCircle, X } from "lucide-react";
import { useId, useState } from "react";
import { cn } from "../lib/format";
import type { ProgressStatus, StepState } from "../types/agent";

type FlowStatus = ProgressStatus | "pending";

type FlowNode = {
  step: string;
  x: number;
  y: number;
  w?: number;
};

type FlowConnector = {
  d: string;
  dashed?: boolean;
};

const nodes: FlowNode[] = [
  { step: "意图识别", x: 430, y: 16, w: 164 },
  { step: "意图澄清", x: 148, y: 112, w: 164 },
  { step: "抽取关键词", x: 430, y: 112, w: 176 },
  { step: "能力引导", x: 712, y: 112, w: 164 },
  { step: "结果二次解读", x: 148, y: 180, w: 186 },
  { step: "礼貌拒答", x: 712, y: 180, w: 164 },
  { step: "召回字段信息", x: 148, y: 276, w: 186 },
  { step: "召回指标信息", x: 430, y: 276, w: 186 },
  { step: "召回字段取值", x: 712, y: 276, w: 186 },
  { step: "合并召回信息", x: 430, y: 368, w: 186 },
  { step: "过滤指标信息", x: 290, y: 460, w: 186 },
  { step: "过滤表信息", x: 570, y: 460, w: 176 },
  { step: "核查数据边界", x: 430, y: 552, w: 186 },
  { step: "添加额外上下文", x: 430, y: 644, w: 200 },
  { step: "生成SQL", x: 430, y: 736, w: 164 },
  { step: "校验SQL", x: 430, y: 828, w: 164 },
  { step: "校正SQL", x: 700, y: 828, w: 164 },
  { step: "执行SQL", x: 430, y: 920, w: 164 },
  { step: "解析查询口径", x: 430, y: 1012, w: 186 },
  { step: "生成业务结论", x: 430, y: 1104, w: 186 },
];

const connectors: FlowConnector[] = [
  { d: "M430 56 L430 110" },
  { d: "M348 30 L148 30 L148 110" },
  { d: "M376 56 L376 76 L286 76 L286 200 L243 200" },
  { d: "M512 36 L712 36 L712 110" },
  { d: "M484 56 L484 76 L574 76 L574 200 L628 200" },
  { d: "M430 152 L430 248 L148 248 L148 274" },
  { d: "M430 152 L430 274" },
  { d: "M430 152 L430 248 L712 248 L712 274" },
  { d: "M148 316 L148 342 L430 342 L430 366" },
  { d: "M430 316 L430 366" },
  { d: "M712 316 L712 342 L430 342 L430 366" },
  { d: "M430 408 L430 434 L290 434 L290 458" },
  { d: "M430 408 L430 434 L570 434 L570 458" },
  { d: "M290 500 L290 526 L430 526 L430 550" },
  { d: "M570 500 L570 526 L430 526 L430 550" },
  { d: "M430 592 L430 642" },
  { d: "M430 684 L430 734" },
  { d: "M430 776 L430 826" },
  { d: "M512 848 L616 848" },
  { d: "M430 868 L430 918" },
  { d: "M430 960 L430 1010" },
  { d: "M430 1052 L430 1102" },
  { d: "M204 112 L204 48 L346 48", dashed: true },
  { d: "M337 572 L26 572 L26 132 L64 132", dashed: true },
  { d: "M523 572 L834 572 L834 200 L796 200", dashed: true },
  { d: "M700 828 L700 798 L472 798 L472 826", dashed: true },
];

const branchLabels = [
  { text: "澄清", x: 236, y: 24 },
  { text: "补充后重判", x: 214, y: 44 },
  { text: "追问解读", x: 294, y: 194 },
  { text: "直答", x: 604, y: 30 },
  { text: "拒答", x: 542, y: 194 },
  { text: "缺口径澄清", x: 148, y: 566 },
  { text: "数据不足拒答", x: 632, y: 566 },
  { text: "充分", x: 438, y: 622 },
  { text: "有误", x: 552, y: 841 },
  { text: "重校", x: 576, y: 792 },
  { text: "无误", x: 438, y: 898 },
];

function getStatusMap(steps: StepState[]) {
  return steps.reduce<Record<string, StepState>>((map, item) => {
    map[item.step] = item;
    return map;
  }, {});
}

function formatDuration(durationMs?: number) {
  if (durationMs === undefined) return null;
  if (durationMs < 1000) return `${durationMs}ms`;
  return `${(durationMs / 1000).toFixed(1)}s`;
}

function NodeIcon({ status }: { status: FlowStatus }) {
  if (status === "running") {
    return <LoaderCircle className="h-3.5 w-3.5 animate-spin" aria-hidden="true" />;
  }
  if (status === "success") {
    return <Check className="h-3.5 w-3.5" aria-hidden="true" />;
  }
  if (status === "error") {
    return <X className="h-3.5 w-3.5" aria-hidden="true" />;
  }
  return <Circle className="h-3.5 w-3.5" aria-hidden="true" />;
}

function FlowNodeCard({ node, state }: { node: FlowNode; state?: StepState }) {
  const width = node.w ?? 164;
  const status: FlowStatus = state?.status ?? "pending";
  const durationLabel = formatDuration(state?.durationMs);

  return (
    <div
      className="absolute -translate-x-1/2"
      style={{ left: node.x, top: node.y, width }}
      title={node.step}
    >
      <div
        className={cn(
          "flex h-10 items-center gap-1.5 border px-2 text-[13px] font-semibold shadow-line transition",
          status === "pending" && "border-ink/10 bg-white/55 text-ink/45",
          status === "running" && "border-brass/45 bg-brass/15 text-ink",
          status === "success" && "border-moss/25 bg-moss/10 text-ink",
          status === "error" && "border-tomato/35 bg-tomato/10 text-tomato",
        )}
      >
        <span
          className={cn(
            "grid h-5 w-5 shrink-0 place-items-center rounded-full",
            status === "pending" && "bg-ink/5 text-ink/35",
            status === "running" && "bg-brass/20 text-brass",
            status === "success" && "bg-moss/15 text-moss",
            status === "error" && "bg-tomato/15 text-tomato",
          )}
        >
          <NodeIcon status={status} />
        </span>
        <span className="min-w-0 flex-1 whitespace-nowrap">{node.step}</span>
        {durationLabel && (
          <span className="shrink-0 font-mono text-[11px] font-normal text-ink/55">
            {durationLabel}
          </span>
        )}
      </div>
    </div>
  );
}

export function StepRail({ steps = [] }: { steps?: StepState[] }) {
  const [expanded, setExpanded] = useState(true);
  const rawId = useId().replace(/:/g, "");
  const solidMarkerId = `flow-arrow-${rawId}`;
  const dashedMarkerId = `flow-arrow-dashed-${rawId}`;

  if (steps.length === 0) return null;

  const statusMap = getStatusMap(steps);

  return (
    <section className="mt-4 border border-ink/10 bg-white/40 px-3 py-4 shadow-line">
      <div className="flex items-center justify-between gap-3 px-1">
        <div className="text-sm font-semibold text-ink">执行流程</div>
        <div className="flex items-center gap-3 text-xs text-ink/45">
          <span>已执行 {steps.length} 步 · LangGraph</span>
          <button
            type="button"
            onClick={() => setExpanded((v) => !v)}
            className="inline-flex items-center gap-1 border border-ink/10 bg-white/60 px-2 py-0.5 text-ink/65 transition hover:border-ink/25 hover:text-ink"
          >
            <span>{expanded ? "收起" : "展开"}</span>
            {expanded ? (
              <ChevronUp className="h-3.5 w-3.5" aria-hidden="true" />
            ) : (
              <ChevronDown className="h-3.5 w-3.5" aria-hidden="true" />
            )}
          </button>
        </div>
      </div>

      {expanded && (
        <div className="mt-3 overflow-x-auto">
          <div className="relative mx-auto h-[1164px] w-[860px]">
            <svg
              className="pointer-events-none absolute inset-0 h-full w-full"
              viewBox="0 0 860 1164"
              fill="none"
              aria-hidden="true"
            >
              <defs>
                <marker
                  id={solidMarkerId}
                  markerHeight="7"
                  markerWidth="7"
                  orient="auto"
                  refX="6"
                  refY="3.5"
                >
                  <path d="M0 0 L7 3.5 L0 7 Z" fill="rgba(32,32,29,0.58)" />
                </marker>
                <marker
                  id={dashedMarkerId}
                  markerHeight="7"
                  markerWidth="7"
                  orient="auto"
                  refX="6"
                  refY="3.5"
                >
                  <path d="M0 0 L7 3.5 L0 7 Z" fill="rgba(32,32,29,0.42)" />
                </marker>
              </defs>
              {connectors.map((connector) => (
                <path
                  key={connector.d}
                  d={connector.d}
                  stroke={connector.dashed ? "rgba(32,32,29,0.34)" : "rgba(32,32,29,0.5)"}
                  strokeWidth={connector.dashed ? "1.4" : "1.5"}
                  strokeDasharray={connector.dashed ? "4 4" : undefined}
                  markerEnd={`url(#${connector.dashed ? dashedMarkerId : solidMarkerId})`}
                />
              ))}
              {branchLabels.map((label) => (
                <text
                  key={label.text}
                  x={label.x}
                  y={label.y}
                  fill="rgba(32,32,29,0.62)"
                  fontSize="12"
                  fontWeight="600"
                >
                  {label.text}
                </text>
              ))}
            </svg>

            {nodes.map((node) => (
              <FlowNodeCard key={node.step} node={node} state={statusMap[node.step]} />
            ))}
          </div>
        </div>
      )}
    </section>
  );
}
