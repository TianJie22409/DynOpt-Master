import React, { useEffect, useRef, useState } from "react";
import { AnimatePresence, motion } from "motion/react";
import {
  IOS_POPOVER_ANIMATE,
  IOS_POPOVER_EXIT,
  IOS_POPOVER_INITIAL,
  IOS_SPRING_SNAPPY,
} from "@/lib/motion";
import {
  Check,
  ChevronDown,
  Eye,
  Info,
  Lock,
  RotateCcw,
  Shield,
  ShieldAlert,
} from "lucide-react";
import type { PermissionMode } from "@/types";

export interface PermissionOptionSpec {
  mode: PermissionMode;
  label: string;
  zhLabel: string;
  description: string;
  zhTooltip: string;
  icon: React.FC<{ className?: string }>;
}

export const PERMISSION_OPTIONS: PermissionOptionSpec[] = [
  {
    mode: "request_review",
    label: "逐条审批",
    zhLabel: "逐条审批",
    description: "每次执行命令都需要人工审批",
    zhTooltip: "逐条审批：每次命令、脚本运行、文件写入或删库都需要人工审批",
    icon: Eye,
  },
  {
    mode: "default",
    label: "默认保护",
    zhLabel: "默认保护",
    description: "敏感操作前暂停并询问确认",
    zhTooltip: "默认保护：只读命令与常规短时计算放行，写盘、非只读命令与重算力任务前弹窗审批",
    icon: Lock,
  },
  {
    mode: "auto",
    label: "智能放行",
    zhLabel: "智能放行",
    description: "自动判断命令是否可直接运行",
    zhTooltip: "智能放行：常规文件编辑、开发命令与科研脚本自动放行，仅破坏性命令或删库确认",
    icon: Shield,
  },
  {
    mode: "turbo",
    label: "极速无阻",
    zhLabel: "极速无阻",
    description: "无限制自动执行全部允许命令",
    zhTooltip: "极速无阻：免弹窗审批，直接执行所有允许范围内的命令与写操作（保留敏感凭证隔离）",
    icon: ShieldAlert,
  },
];

export function getPermissionSpec(mode: PermissionMode): PermissionOptionSpec {
  return PERMISSION_OPTIONS.find((o) => o.mode === mode) || PERMISSION_OPTIONS[1];
}

interface LocalPermissionsPickerProps {
  effectiveMode: PermissionMode;
  defaultMode: PermissionMode;
  source: "settings" | "workspace";
  workspaceName?: string;
  placement?: "up" | "down";
  align?: "left" | "right";
  triggerId?: string;
  popoverId?: string;
  variant?: "composer" | "rail";
  onSelectWorkspaceMode: (mode: PermissionMode) => Promise<void> | void;
  onSetGlobalDefault: (mode: PermissionMode) => Promise<void> | void;
  onResetToSettings: () => Promise<void> | void;
}

export const LocalPermissionsPicker: React.FC<LocalPermissionsPickerProps> = ({
  effectiveMode,
  defaultMode,
  source,
  workspaceName,
  placement = "up",
  align = "left",
  triggerId,
  popoverId,
  variant = "composer",
  onSelectWorkspaceMode,
  onSetGlobalDefault,
  onResetToSettings,
}) => {
  const [open, setOpen] = useState(false);
  const [busy, setBusy] = useState(false);
  const wrapRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (!open) return;
    const onDown = (e: MouseEvent) => {
      if (wrapRef.current && !wrapRef.current.contains(e.target as Node)) {
        setOpen(false);
      }
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") setOpen(false);
    };
    document.addEventListener("mousedown", onDown);
    document.addEventListener("keydown", onKey);
    return () => {
      document.removeEventListener("mousedown", onDown);
      document.removeEventListener("keydown", onKey);
    };
  }, [open]);

  const current = getPermissionSpec(effectiveMode);
  const CurrentIcon = current.icon;

  const isTurbo = effectiveMode === "turbo";
  const isReview = effectiveMode === "request_review";

  const iconColorClass = isTurbo
    ? "text-[var(--accent)]"
    : "text-[var(--ink-muted)]";

  const handlePick = async (mode: PermissionMode) => {
    if (busy) return;
    setBusy(true);
    try {
      await onSelectWorkspaceMode(mode);
    } finally {
      setBusy(false);
    }
  };

  const handlePromoteDefault = async () => {
    if (busy) return;
    setBusy(true);
    try {
      await onSetGlobalDefault(effectiveMode);
    } finally {
      setBusy(false);
    }
  };

  const handleReset = async () => {
    if (busy) return;
    setBusy(true);
    try {
      await onResetToSettings();
    } finally {
      setBusy(false);
    }
  };

  const posClass =
    placement === "up"
      ? align === "right"
        ? "bottom-full right-0 mb-2 origin-bottom-right"
        : "bottom-full left-0 mb-2 origin-bottom-left"
      : align === "right"
        ? "top-full right-0 mt-1.5 origin-top-right"
        : "top-full left-0 mt-1.5 origin-top-left";

  return (
    <div
      ref={wrapRef}
      className={variant === "rail" ? "relative flex w-full" : "relative inline-flex shrink-0"}
    >
      {variant === "rail" ? (
        <button
          id={triggerId}
          type="button"
          title={`项目本地权限：${current.zhTooltip}`}
          onClick={() => setOpen((o) => !o)}
          className={`btn-press flex h-8 w-full items-center justify-between gap-2 rounded-lg border px-2.5 text-[12px] ${
            open
              ? "border-[var(--accent-border)] bg-[var(--accent-soft)] text-[var(--accent)]"
              : isTurbo
                ? "border-[var(--accent-border)] bg-[var(--accent-soft)] text-[var(--ink)]"
                : "border-[var(--border-strong)] bg-[var(--bg-canvas)] text-[var(--ink)] hover:bg-[var(--bg-subtle)]"
          }`}
        >
          <span className="flex min-w-0 items-center gap-1.5">
            <CurrentIcon className={`h-3.5 w-3.5 shrink-0 ${iconColorClass}`} />
            <span className="truncate font-medium">{current.label}</span>
            <span className="shrink-0 rounded border border-[var(--border)] bg-[var(--bg-rail)] px-1.5 py-0.5 text-[10px] leading-none text-[var(--ink-muted)]">
              {source === "settings" ? "全局" : "本项目"}
            </span>
          </span>
          <ChevronDown
            strokeWidth={1.65}
            className={`h-3.5 w-3.5 shrink-0 text-[var(--ink-muted)] transition-transform ${
              open ? "rotate-180" : ""
            }`}
          />
        </button>
      ) : (
        <button
          id={triggerId}
          type="button"
          title={`项目本地权限：${current.zhTooltip}`}
          onClick={() => setOpen((o) => !o)}
          className={`btn-press inline-flex h-8 shrink-0 items-center gap-1 whitespace-nowrap rounded-lg px-2 text-[12px] @min-[480px]/composer:gap-1.5 @min-[480px]/composer:px-2.5 ${
            open
              ? "bg-[var(--accent-soft)] text-[var(--accent)] ring-1 ring-[var(--accent-border)]"
              : isTurbo
                ? "bg-[var(--accent-soft)] text-[var(--accent)]"
                : "text-[var(--ink-secondary)] hover:bg-[var(--bg-hover)] hover:text-[var(--ink)]"
          }`}
        >
          <CurrentIcon className={`h-3.5 w-3.5 shrink-0 ${iconColorClass}`} />
          <span className="hidden font-medium @min-[480px]/composer:inline">{current.label}</span>
          <ChevronDown strokeWidth={1.65} className="h-3.5 w-3.5 shrink-0 text-[var(--ink-muted)]" />
        </button>
      )}

      <AnimatePresence>
        {open && (
          <motion.div
            key="localPermPopover"
            id={popoverId || "localPermissionsPopover"}
            initial={IOS_POPOVER_INITIAL}
            animate={IOS_POPOVER_ANIMATE}
            exit={IOS_POPOVER_EXIT}
            transition={IOS_SPRING_SNAPPY}
            className={`surface-popover absolute z-50 w-[min(336px,calc(100vw-24px))] overflow-hidden rounded-2xl ${posClass}`}
          >
          <div className="flex items-center justify-between px-3 pb-1.5 pt-3">
            <span className="text-[12px] font-medium text-[var(--ink-muted)]">
              项目本地权限
            </span>
            {workspaceName && (
              <span
                title={`当前生效项目：${workspaceName}`}
                className="max-w-[160px] truncate rounded border border-[var(--border)] bg-[var(--bg-rail)] px-1.5 py-0.5 font-mono-code text-[11px] text-[var(--ink-muted)]"
              >
                {workspaceName}
              </span>
            )}
          </div>

          <div className="space-y-0.5 px-2 pb-2">
            {PERMISSION_OPTIONS.map((opt) => {
              const Icon = opt.icon;
              const isSelected = effectiveMode === opt.mode;
              const isFromSettings = defaultMode === opt.mode;
              return (
                <button
                  key={opt.mode}
                  data-permission-mode={opt.mode}
                  type="button"
                  disabled={busy}
                  title={opt.zhTooltip}
                  onClick={() => handlePick(opt.mode)}
                  className={`group flex w-full items-center gap-2.5 rounded-lg px-2.5 py-2 text-left transition-colors ${
                    isSelected
                      ? "bg-[var(--accent-soft)]"
                      : "hover:bg-[var(--bg-hover)]"
                  }`}
                >
                  <div className="flex h-5 w-5 shrink-0 items-center justify-center">
                    <Icon
                      className={`h-4 w-4 ${
                        isSelected
                          ? "text-[var(--accent)]"
                          : "text-[var(--ink-muted)]"
                      }`}
                    />
                  </div>
                  <div className="min-w-0 flex-1">
                    <div className="flex items-center gap-1.5">
                      <span className="text-[13px] font-medium leading-tight text-[var(--ink)]">
                        {opt.label}
                      </span>
                      {isFromSettings && (
                        <span
                          title="当前全局默认设置：新建或未单独覆盖的项目会自动继承此权限档位"
                          className="inline-flex items-center gap-1 rounded border border-[var(--border)] bg-[var(--bg-rail)] px-1.5 py-0.5 text-[11px] leading-none font-normal text-[var(--ink-muted)]"
                        >
                          <span>全局默认</span>
                          <Info strokeWidth={1.65} className="h-3 w-3 text-[var(--ink-muted)]" />
                        </span>
                      )}
                    </div>
                    <div className="mt-0.5 text-[12px] leading-snug text-[var(--ink-secondary)]">
                      {opt.description}
                    </div>
                  </div>
                  <div className="flex w-5 shrink-0 items-center justify-end">
                    {isSelected && <Check strokeWidth={1.75} className="h-4 w-4 text-[var(--accent)]" />}
                  </div>
                </button>
              );
            })}
          </div>

          <div className="flex min-h-[40px] items-center justify-between gap-2 border-t border-[var(--border)] bg-[var(--bg-rail)] px-3 py-2 text-[11px] text-[var(--ink-muted)]">
            <span className="truncate">
              {source === "settings"
                ? `继承全局默认 · ${current.zhLabel}`
                : `本项目独立覆盖 · ${current.zhLabel}`}
            </span>
            <div className="flex shrink-0 items-center gap-1.5">
              {source === "workspace" && (
                <button
                  type="button"
                  disabled={busy}
                  onClick={handleReset}
                  title="清除当前项目的独立权限覆盖，恢复继承全局默认"
                  className="inline-flex items-center gap-1 rounded-md px-1.5 py-0.5 text-[11px] text-[var(--ink-secondary)] hover:bg-[var(--bg-hover)] hover:text-[var(--ink)]"
                >
                  <RotateCcw strokeWidth={1.65} className="h-3 w-3" />
                  <span>继承全局</span>
                </button>
              )}
              {effectiveMode !== defaultMode && (
                <button
                  type="button"
                  disabled={busy}
                  onClick={handlePromoteDefault}
                  title="将当前选中档位保存为所有项目的全局默认设置"
                  className="rounded-md border border-[var(--accent-border)] bg-[var(--bg-canvas)] px-2 py-0.5 text-[11px] font-medium text-[var(--accent)] hover:bg-[var(--accent-soft)]"
                >
                  设为全局默认
                </button>
              )}
            </div>
          </div>
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  );
};
