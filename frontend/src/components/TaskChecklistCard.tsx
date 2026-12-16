import React, { useEffect, useMemo, useRef, useState } from "react";
import { AnimatePresence, motion } from "motion/react";
import { CheckCircle2, ChevronDown, ChevronUp, Circle, Slash, X, XCircle } from "lucide-react";
import { AgentAvatar, AgentBadgePill, type AgentIdentity } from "@/components/AgentAvatar";
import { IOS_SPRING, IOS_SPRING_SNAPPY } from "@/lib/motion";
import type { TaskStepItem } from "@/types";

export const MAX_VISIBLE_TASK_STEPS = 4;
export const MAX_PREVIOUS_COMPLETED_STEPS = 3;

export interface IndexedTaskStep {
  step: TaskStepItem;
  origIndex: number;
}

/**
 * 裁剪运行任务清单的默认可见窗口（最多 4 项）：
 * - 有正在执行项（streaming && in_progress）时：仅展示其前最多 3 个已完成/已结束项 + 当前进行项，共 4 项；
 * - 无进行中项（如工具间隙思考态或本轮结束后）时：仅展示最近 4 个已完成/已结束项，保持高度稳定不占界面。
 */
export function selectVisibleTaskSteps(
  steps: TaskStepItem[],
  streaming: boolean,
  maxVisible = MAX_VISIBLE_TASK_STEPS,
  maxPrevCompleted = MAX_PREVIOUS_COMPLETED_STEPS
): IndexedTaskStep[] {
  if (!steps || steps.length === 0) return [];

  const indexed: IndexedTaskStep[] = steps.map((step, origIndex) => ({ step, origIndex }));
  const isRunning = (s: TaskStepItem) => streaming && s.status === "in_progress";
  const isCompletedLike = (s: TaskStepItem) =>
    s.status === "done" ||
    s.status === "failed" ||
    s.status === "cancelled" ||
    (!streaming && s.status === "in_progress");

  const runningItems = indexed.filter((item) => isRunning(item.step));
  if (runningItems.length > 0) {
    const activeSlice = runningItems.slice(-maxVisible);
    const firstActiveOrigIndex = activeSlice[0].origIndex;
    const prevBudget = Math.min(maxPrevCompleted, Math.max(0, maxVisible - activeSlice.length));
    const prevCompleted =
      prevBudget > 0
        ? indexed
            .filter((item) => item.origIndex < firstActiveOrigIndex && isCompletedLike(item.step))
            .slice(-prevBudget)
        : [];
    return [...prevCompleted, ...activeSlice];
  }

  const completedItems = indexed.filter((item) => isCompletedLike(item.step));
  if (completedItems.length > 0) {
    return completedItems.slice(-maxVisible);
  }

  return indexed.slice(0, maxVisible);
}

interface TaskChecklistCardProps {
  steps: TaskStepItem[];
  streaming: boolean;
  activeAgent?: AgentIdentity | null;
  onDismiss: () => void;
}

/** 2×2 四点液态蓝脉冲指示器：iOS 灵动岛运行态核心微动效 */
const RunningDotsIcon: React.FC = () => (
  <svg
    viewBox="0 0 16 16"
    className="h-[15px] w-[15px] shrink-0 text-[var(--accent)]"
    aria-hidden="true"
  >
    <circle cx="5.2" cy="5.2" r="1.75" fill="currentColor" className="task-dot-1" />
    <circle cx="10.8" cy="5.2" r="1.75" fill="currentColor" className="task-dot-2" />
    <circle cx="5.2" cy="10.8" r="1.75" fill="currentColor" className="task-dot-4" />
    <circle cx="10.8" cy="10.8" r="1.75" fill="currentColor" className="task-dot-3" />
  </svg>
);

export const TaskChecklistCard: React.FC<TaskChecklistCardProps> = ({
  steps,
  streaming,
  activeAgent,
  onDismiss,
}) => {
  const [collapsed, setCollapsed] = useState(false);
  const [showAll, setShowAll] = useState(false);
  const prevStreamingRef = useRef(streaming);

  // 新一轮任务启动时自动回到紧凑 4 项滑动窗口（不影响运行中手动点「展开全部」）
  useEffect(() => {
    if (!prevStreamingRef.current && streaming) {
      setShowAll(false);
    }
    prevStreamingRef.current = streaming;
  }, [streaming]);

  useEffect(() => {
    if (!steps || steps.length <= MAX_VISIBLE_TASK_STEPS) {
      setShowAll(false);
    }
  }, [steps?.length]);

  const windowedSteps = useMemo(
    () => selectVisibleTaskSteps(steps || [], streaming),
    [steps, streaming]
  );

  if (!steps || steps.length === 0) {
    if (!streaming || !activeAgent) return null;
    return (
      <div className="mb-2 flex justify-center">
        <motion.div
          key={`live-agent-${activeAgent.id}`}
          initial={{ opacity: 0, y: 6 }}
          animate={{ opacity: 1, y: 0 }}
          exit={{ opacity: 0, y: 4 }}
          transition={IOS_SPRING_SNAPPY}
          className="task-island inline-flex items-center gap-2 rounded-lg py-1.5 pl-2 pr-3"
        >
          <AgentAvatar identity={activeAgent} size={20} pulsing />
          <span className="text-[12px] font-medium text-[var(--ink)]">{activeAgent.name}</span>
          <span className="text-[12px] text-[var(--ink-muted)]">
            {activeAgent.zhRole} 执行中
          </span>
          <RunningDotsIcon />
        </motion.div>
      </div>
    );
  }

  const doneCount = steps.filter(
    (s) => s.status === "done" || (!streaming && s.status === "in_progress")
  ).length;
  const activeStep = streaming ? steps.find((s) => s.status === "in_progress") : undefined;
  const hiddenCount = Math.max(0, steps.length - windowedSteps.length);
  const displayedSteps: IndexedTaskStep[] =
    showAll && hiddenCount > 0
      ? steps.map((step, origIndex) => ({ step, origIndex }))
      : windowedSteps;

  return (
    <div className="mb-2 flex justify-center">
      <motion.div
        id="taskChecklistCard"
        initial={{ opacity: 0, y: 6 }}
        animate={{ opacity: 1, y: 0 }}
        exit={{ opacity: 0, y: 4 }}
        transition={IOS_SPRING}
        className={`task-island group overflow-hidden ${
          collapsed ? "w-auto max-w-full rounded-lg px-3 py-1.5" : "w-full rounded-xl px-4 py-2.5"
        }`}
      >
        {collapsed ? (
          <div className="flex items-center justify-between gap-2.5">
            <button
              type="button"
              onClick={() => setCollapsed(false)}
              className="btn-press flex min-w-0 items-center gap-2 text-left"
            >
              {streaming && activeAgent ? (
                <AgentAvatar identity={activeAgent} size={18} pulsing />
              ) : streaming ? (
                <RunningDotsIcon />
              ) : (
                <CheckCircle2 className="h-4 w-4 shrink-0 text-[var(--ok)]" strokeWidth={1.65} />
              )}
              <span className="max-w-[340px] truncate text-[13px] font-medium text-[var(--ink)]">
                {activeStep
                  ? activeAgent
                    ? `${activeAgent.shortTag} · ${activeStep.title}`
                    : activeStep.title
                  : streaming
                    ? activeAgent
                      ? `${activeAgent.shortTag} · 模型推理规划中`
                      : "模型推理规划中"
                    : `阶段任务已完成（${doneCount}/${steps.length}）`}
              </span>
            </button>
            <div className="flex items-center gap-1">
              <span className="font-mono-code text-[12px] text-[var(--ink-muted)]">
                {doneCount}/{steps.length}
              </span>
              <button
                type="button"
                title="展开任务列表"
                onClick={() => setCollapsed(false)}
                className="btn-press rounded-md p-1 text-[var(--ink-muted)] hover:bg-[var(--bg-hover)] hover:text-[var(--ink)]"
              >
                <ChevronDown strokeWidth={1.65} className="h-3.5 w-3.5" />
              </button>
              {!streaming && (
                <button
                  type="button"
                  title="关闭任务列表"
                  onClick={onDismiss}
                  className="btn-press rounded-md p-1 text-[var(--ink-muted)] hover:bg-[var(--bg-hover)] hover:text-[var(--ink)]"
                >
                  <X strokeWidth={1.65} className="h-3.5 w-3.5" />
                </button>
              )}
            </div>
          </div>
        ) : (
          <div className="relative">
            <div className="mb-1.5 flex items-center justify-between gap-2">
              <div className="flex items-center gap-2 text-[12px] font-medium text-[var(--ink-secondary)]">
                {streaming ? (
                  <span className="inline-flex items-center gap-1.5 text-[var(--accent)]">
                    <RunningDotsIcon />
                    <span>{activeStep ? "实时执行中" : "模型推理规划中"}</span>
                  </span>
                ) : (
                  <span className="inline-flex items-center gap-1.5 text-[var(--ok)]">
                    <CheckCircle2 strokeWidth={1.65} className="h-3.5 w-3.5" />
                    <span>阶段任务已完成</span>
                  </span>
                )}
                {streaming && activeAgent && (
                  <AgentBadgePill identity={activeAgent} live />
                )}
                <span className="font-mono-code text-[12px] text-[var(--ink-muted)]">
                  {doneCount} / {steps.length}
                </span>
                {hiddenCount > 0 && (
                  <button
                    type="button"
                    onClick={() => setShowAll((prev) => !prev)}
                    title={showAll ? "仅显示最近 4 项" : `展开全部 ${steps.length} 项步骤`}
                    className="btn-press rounded border border-[var(--border)] bg-[var(--bg-rail)] px-2 py-0.5 text-[11px] font-medium text-[var(--ink-muted)] transition-colors hover:text-[var(--ink)]"
                  >
                    {showAll ? "仅看4项" : `展开全部(${steps.length})`}
                  </button>
                )}
              </div>

              <div className="flex items-center gap-1">
                <button
                  type="button"
                  title="收起任务栏"
                  onClick={() => setCollapsed(true)}
                  className="btn-press rounded-md p-1 text-[var(--ink-muted)] hover:bg-[var(--bg-hover)] hover:text-[var(--ink)]"
                >
                  <ChevronUp strokeWidth={1.65} className="h-3.5 w-3.5" />
                </button>
                {!streaming && (
                  <button
                    type="button"
                    title="关闭任务列表"
                    onClick={onDismiss}
                    className="btn-press rounded-md p-1 text-[var(--ink-muted)] hover:bg-[var(--bg-hover)] hover:text-[var(--ink)]"
                  >
                    <X strokeWidth={1.65} className="h-3.5 w-3.5" />
                  </button>
                )}
              </div>
            </div>

            <ul className="m-0 list-none space-y-1 p-0">
              <AnimatePresence initial={false}>
                {displayedSteps.map(({ step, origIndex }) => {
                  const isRunning = streaming && step.status === "in_progress";
                  const isDone = step.status === "done" || (!streaming && step.status === "in_progress");
                  const isFailed = step.status === "failed";
                  const isCancelled = step.status === "cancelled";

                  return (
                    <motion.li
                      key={`${origIndex}_${step.title}`}
                      initial={{ opacity: 0, x: -4 }}
                      animate={{ opacity: 1, x: 0 }}
                      transition={IOS_SPRING_SNAPPY}
                      className={`flex h-7 items-center gap-2 rounded-lg px-2 transition-colors ${
                        isRunning ? "bg-[var(--accent-soft)]" : ""
                      }`}
                    >
                      <span className="flex h-4 w-4 shrink-0 items-center justify-center">
                        {isRunning ? (
                          <RunningDotsIcon />
                        ) : isDone ? (
                          <CheckCircle2
                            className="h-3.5 w-3.5 text-[var(--ok)]"
                            strokeWidth={1.65}
                          />
                        ) : isFailed ? (
                          <XCircle className="h-3.5 w-3.5 text-[var(--danger)]" strokeWidth={1.65} />
                        ) : isCancelled ? (
                          <Slash
                            className="h-3.5 w-3.5 text-[var(--ink-muted)]"
                            strokeWidth={1.65}
                          />
                        ) : (
                          <Circle className="h-3.5 w-3.5 text-[var(--ink-muted)]" strokeWidth={1.5} />
                        )}
                      </span>

                      <span
                        className={`truncate text-[13px] leading-snug ${
                          isRunning
                            ? "font-medium text-[var(--ink)]"
                            : isFailed
                              ? "font-medium text-[var(--danger)]"
                              : isCancelled
                                ? "text-[var(--ink-muted)] line-through"
                                : isDone
                                  ? "text-[var(--ink-secondary)]"
                                  : "text-[var(--ink-muted)]"
                        }`}
                      >
                        {step.title}
                      </span>
                    </motion.li>
                  );
                })}
              </AnimatePresence>
            </ul>
          </div>
        )}
      </motion.div>
    </div>
  );
};
