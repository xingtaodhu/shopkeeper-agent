/**
 * 智能体执行流程图组件
 * 按 LangGraph 节点拓扑展示各步骤状态与单节点耗时
 */
import { Check, Circle, LoaderCircle, X } from "lucide-react";
import { cn } from "../lib/format";
import type { ProgressStatus, StepState } from "../types/agent";

type FlowStatus = ProgressStatus | "pending";

type FlowNode = {
  step: string;
  x: number;
  y: number;
  w?: number;
};

const nodes: FlowNode[] = [
  { step: "意图识别", x: 410, y: 16 },
  { step: "意图澄清", x: 140, y: 108 },
  { step: "能力引导", x: 650, y: 108 },
  { step: "礼貌拒答", x: 650, y: 172 },
  { step: "抽取关键词", x: 410, y: 112 },
  { step: "召回字段信息", x: 150, y: 204 },
  { step: "召回指标信息", x: 410, y: 204 },
  { step: "召回字段取值", x: 670, y: 204 },
  { step: "合并召回信息", x: 410, y: 304 },
  { step: "过滤指标信息", x: 290, y: 404 },
  { step: "过滤表信息", x: 530, y: 404 },
  { step: "核查数据边界", x: 410, y: 504, w: 176 },
  { step: "添加额外上下文", x: 410, y: 604, w: 176 },
  { step: "生成SQL", x: 410, y: 704 },
  { step: "校验SQL", x: 410, y: 804 },
  { step: "校正SQL", x: 670, y: 804 },
  { step: "执行SQL", x: 410, y: 896 },
];

const connectors = [
  "M410 56 L410 106",
  "M332 36 L140 36 L140 102",
  "M488 36 L650 36 L650 102",
  "M488 42 L575 42 L575 192 L572 192",
  "M410 152 L410 176 L150 176 L150 198",
  "M410 152 L410 198",
  "M410 152 L410 176 L670 176 L670 198",
  "M150 244 L150 270 L410 270 L410 298",
  "M410 244 L410 298",
  "M670 244 L670 270 L410 270 L410 298",
  "M410 344 L410 370 L290 370 L290 398",
  "M410 344 L410 370 L530 370 L530 398",
  "M290 444 L290 470 L410 470 L410 498",
  "M530 444 L530 470 L410 470 L410 498",
  "M410 544 L410 598",
  "M410 644 L410 698",
  "M410 744 L410 798",
  "M410 844 L410 890",
  "M488 824 L586 824",
  "M670 844 L670 870 L410 870 L410 890",
];

const branchLabels = [
  { text: "澄清", x: 220, y: 28 },
  { text: "直答/拒答", x: 545, y: 28 },
  { text: "有误", x: 530, y: 816 },
  { text: "无误", x: 366, y: 878 },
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
    >
      <div
        className={cn(
          "flex h-10 items-center gap-2 border px-2.5 text-sm font-semibold shadow-line transition",
          status === "pending" && "border-ink/10 bg-white/55 text-ink/45",
          status === "running" && "border-brass/45 bg-brass/15 text-ink",
          status === "success" && "border-moss/25 bg-moss/10 text-ink",
          status === "error" && "border-tomato/35 bg-tomato/10 text-tomato",
        )}
      >
        <span
          className={cn(
            "grid h-6 w-6 shrink-0 place-items-center rounded-full",
            status === "pending" && "bg-ink/5 text-ink/35",
            status === "running" && "bg-brass/20 text-brass",
            status === "success" && "bg-moss/15 text-moss",
            status === "error" && "bg-tomato/15 text-tomato",
          )}
        >
          <NodeIcon status={status} />
        </span>
        <span className="min-w-0 flex-1 truncate">{node.step}</span>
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
  if (steps.length === 0) return null;

  const statusMap = getStatusMap(steps);

  return (
    <section className="mt-4 border border-ink/10 bg-white/40 px-3 py-4 shadow-line">
      <div className="mb-3 flex items-center justify-between gap-3 px-1">
        <div className="text-sm font-semibold text-ink">执行流程</div>
        <div className="text-xs text-ink/45">LangGraph</div>
      </div>

      <div className="overflow-x-auto">
        <div className="relative mx-auto h-[950px] w-[820px]">
          <svg
            className="pointer-events-none absolute inset-0 h-full w-full"
            viewBox="0 0 820 950"
            fill="none"
            aria-hidden="true"
          >
            <defs>
              <marker
                id="flow-arrow"
                markerHeight="8"
                markerWidth="8"
                orient="auto"
                refX="6"
                refY="4"
              >
                <path d="M0 0 L8 4 L0 8 Z" fill="rgba(32,32,29,0.58)" />
              </marker>
            </defs>
            {connectors.map((path) => (
              <path
                key={path}
                d={path}
                stroke="rgba(32,32,29,0.5)"
                strokeWidth="1.5"
                markerEnd="url(#flow-arrow)"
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
    </section>
  );
}
