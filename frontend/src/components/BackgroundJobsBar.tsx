import React, { useEffect, useState } from "react";
import {
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Cpu,
  FileText,
  Loader2,
  Square,
  X,
  XCircle,
} from "lucide-react";
import { api } from "@/lib/api";
import type { BackgroundJobItem, FileLinkRequest } from "@/types";

interface BackgroundJobsBarProps {
  jobs: BackgroundJobItem[];
  onCancelJob: (jobId: string) => Promise<void> | void;
  onDismissJob: (jobId: string) => void;
  onOpenFileLink: (req: FileLinkRequest) => void;
}

function formatElapsed(sec: number): string {
  const s = Math.max(0, Math.floor(sec));
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const rem = s % 60;
  if (h > 0) {
    return `${h}:${String(m).padStart(2, "0")}:${String(rem).padStart(2, "0")}`;
  }
  return `${String(m).padStart(2, "0")}:${String(rem).padStart(2, "0")}`;
}

export const BackgroundJobsBar: React.FC<BackgroundJobsBarProps> = ({
  jobs,
  onCancelJob,
  onDismissJob,
  onOpenFileLink,
}) => {
  const [expandedId, setExpandedId] = useState<string | null>(null);
  const [liveTailMap, setLiveTailMap] = useState<Record<string, string>>({});
  const [cancellingId, setCancellingId] = useState<string | null>(null);
  const [nowTs, setNowTs] = useState<number>(() => Date.now());

  const hasRunning = jobs.some((j) => j.status === "running");

  // Running job elapsed timer (1s tick)
  useEffect(() => {
    if (!hasRunning) return;
    const timer = window.setInterval(() => setNowTs(Date.now()), 1000);
    return () => window.clearInterval(timer);
  }, [hasRunning]);

  // Poll expanded job log tail every 2.5s while running
  useEffect(() => {
    if (!expandedId) return;
    const target = jobs.find((j) => j.job_id === expandedId);
    if (!target) return;

    let cancelled = false;
    const fetchTail = async () => {
      try {
        const res = await api<{ job: BackgroundJobItem }>(
          `/api/jobs/${encodeURIComponent(expandedId)}?tail_lines=80`
        );
        if (!cancelled && res.job && typeof res.job.log_tail === "string") {
          setLiveTailMap((prev) => ({ ...prev, [expandedId]: res.job.log_tail || "" }));
        }
      } catch {
        // ignore transient poll error
      }
    };

    void fetchTail();
    if (target.status !== "running") return;
    const iv = window.setInterval(() => {
      void fetchTail();
    }, 2500);
    return () => {
      cancelled = true;
      window.clearInterval(iv);
    };
  }, [expandedId, jobs]);

  if (!jobs.length) return null;

  return (
    <div className="mb-2 flex flex-col gap-1.5">
      {jobs.slice(0, 3).map((job) => {
        const isRunning = job.status === "running";
        const isCompleted = job.status === "completed";
        const isFailed = job.status === "failed" || job.status === "timed_out";
        const isExpanded = expandedId === job.job_id;
        const startedMs = Date.parse(job.started_at || "");
        const elapsedSec =
          isRunning && Number.isFinite(startedMs)
            ? Math.max(job.duration_seconds || 0, (nowTs - startedMs) / 1000)
            : job.duration_seconds || 0;
        const tailText = liveTailMap[job.job_id] ?? job.log_tail ?? "";

        return (
          <div
            key={job.job_id}
            className="glass-card overflow-hidden rounded-2xl border border-[var(--border)] px-3 py-2 text-xs shadow-sm"
          >
            <div className="flex items-center justify-between gap-2">
              <button
                type="button"
                onClick={() => setExpandedId(isExpanded ? null : job.job_id)}
                className="flex min-w-0 flex-1 items-center gap-2 text-left"
                title="点击展开或收起实时运行日志"
              >
                {isRunning ? (
                  <Loader2 className="h-3.5 w-3.5 shrink-0 animate-spin text-[var(--accent)]" />
                ) : isCompleted ? (
                  <CheckCircle2 className="h-3.5 w-3.5 shrink-0 text-emerald-600 dark:text-emerald-400" />
                ) : isFailed ? (
                  <XCircle className="h-3.5 w-3.5 shrink-0 text-rose-500" />
                ) : (
                  <Cpu className="h-3.5 w-3.5 shrink-0 text-[var(--ink-muted)]" />
                )}

                <span className="truncate font-medium text-[var(--ink)]">{job.label}</span>

                <span
                  className={`shrink-0 rounded-full px-1.5 py-0.5 text-[10px] font-medium ${
                    isRunning
                      ? "bg-[var(--accent-soft)] text-[var(--accent)]"
                      : isCompleted
                      ? "bg-emerald-500/12 text-emerald-700 dark:text-emerald-300"
                      : isFailed
                      ? "bg-rose-500/12 text-rose-600 dark:text-rose-300"
                      : "bg-[var(--bg-rail)] text-[var(--ink-muted)]"
                  }`}
                >
                  {isRunning
                    ? `后台运行中 · ${formatElapsed(elapsedSec)}`
                    : isCompleted
                    ? `已完成 · ${formatElapsed(elapsedSec)}`
                    : job.status === "timed_out"
                    ? "超时已停"
                    : isFailed
                    ? `报错退出 (${job.exit_code ?? "?"})`
                    : "已终止"}
                </span>

                {isRunning && job.auto_resume && (
                  <span className="hidden shrink-0 text-[10px] text-[var(--ink-muted)] sm:inline">
                    完成后自动读结果续答
                  </span>
                )}

                {isExpanded ? (
                  <ChevronUp className="h-3.5 w-3.5 shrink-0 text-[var(--ink-muted)]" />
                ) : (
                  <ChevronDown className="h-3.5 w-3.5 shrink-0 text-[var(--ink-muted)]" />
                )}
              </button>

              <div className="flex shrink-0 items-center gap-1.5">
                {job.log_path && (
                  <button
                    type="button"
                    onClick={() =>
                      onOpenFileLink({
                        target: job.log_path,
                        label: `${job.job_id}.log`,
                      })
                    }
                    className="inline-flex items-center gap-1 rounded-lg border border-[var(--border)] bg-[var(--bg-surface)] px-2 py-0.5 text-[11px] text-[var(--ink-muted)] transition hover:border-[var(--accent)] hover:text-[var(--accent)]"
                    title="在右侧预览栏打开完整日志文件"
                  >
                    <FileText className="h-3 w-3" />
                    <span>日志</span>
                  </button>
                )}

                {isRunning ? (
                  <button
                    type="button"
                    disabled={cancellingId === job.job_id}
                    onClick={async () => {
                      setCancellingId(job.job_id);
                      try {
                        await onCancelJob(job.job_id);
                      } finally {
                        setCancellingId(null);
                      }
                    }}
                    className="inline-flex items-center gap-1 rounded-lg border border-rose-500/30 bg-rose-500/10 px-2 py-0.5 text-[11px] font-medium text-rose-600 transition hover:bg-rose-500/20 disabled:opacity-50 dark:text-rose-300"
                    title="终止进程树并立即释放显存"
                  >
                    <Square className="h-2.5 w-2.5 fill-current" />
                    <span>{cancellingId === job.job_id ? "停止中" : "停止"}</span>
                  </button>
                ) : (
                  <button
                    type="button"
                    onClick={() => onDismissJob(job.job_id)}
                    className="rounded-lg p-1 text-[var(--ink-muted)] transition hover:bg-[var(--bg-rail)] hover:text-[var(--ink)]"
                    title="隐藏此条记录"
                  >
                    <X className="h-3.5 w-3.5" />
                  </button>
                )}
              </div>
            </div>

            {isExpanded && (
              <div className="mt-2 rounded-xl border border-[var(--border)] bg-[var(--bg-rail)] p-2">
                <div className="mb-1 flex flex-wrap items-center justify-between gap-2 text-[10px] text-[var(--ink-muted)]">
                  <span className="truncate font-mono">
                    $ {job.command}
                  </span>
                  {job.pid ? <span className="shrink-0 font-mono">PID {job.pid}</span> : null}
                </div>
                <pre className="max-h-44 overflow-auto whitespace-pre-wrap break-all rounded-lg bg-[var(--bg-surface)] p-2 font-mono text-[11px] leading-relaxed text-[var(--ink)]">
                  {tailText || (isRunning ? "进程已启动，正在等待输出..." : "（无日志输出）")}
                </pre>
              </div>
            )}
          </div>
        );
      })}
    </div>
  );
};
