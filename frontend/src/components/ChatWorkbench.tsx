import React, { useEffect, useMemo, useRef, useState } from "react";
import { AnimatePresence, motion } from "motion/react";
import {
  IOS_POPOVER_ANIMATE,
  IOS_POPOVER_EXIT,
  IOS_POPOVER_INITIAL,
  IOS_SPRING,
  IOS_SPRING_SNAPPY,
} from "@/lib/motion";
import {
  AlertCircle,
  ArrowDown,
  ArrowUp,
  BookOpen,
  Brain,
  Check,
  ChevronDown,
  ChevronRight,
  ClipboardList,
  Clock,
  Copy,
  CornerUpLeft,
  Cpu,
  Database,
  FileCode2,
  FileSpreadsheet,
  FileText,
  FileUp,
  Folder,
  Globe,
  Info,
  Paperclip,
  Plus,
  Presentation,
  ShieldAlert,
  SlidersHorizontal,
  Square,
  Target,
  X,
} from "lucide-react";
import {
  AGENT_SQUAD_LIST,
  AgentAvatar,
  AgentBadgePill,
  ProjectLogo,
  resolveAgentIdentity,
} from "@/components/AgentAvatar";
import {
  api,
  artifactUrl,
  formatCtxKM,
  formatEffortShort,
  splitThinkContent,
} from "@/lib/api";
import { copyTextToClipboard } from "@/lib/clipboard";
import { BackgroundJobsBar } from "@/components/BackgroundJobsBar";
import { LocalPermissionsPicker } from "@/components/LocalPermissionsPicker";
import { MarkdownMath } from "@/components/MarkdownMath";
import { QueuedMessagesBar } from "@/components/QueuedMessagesBar";
import { TaskChecklistCard } from "@/components/TaskChecklistCard";
import { UserOptionsCard } from "@/components/UserOptionsCard";
import type {
  BackgroundJobItem,
  ExecutionMode,
  FileLinkRequest,
  KernelDefaultInfo,
  McpServerStatusItem,
  ModelCapabilities,
  ModelConfigVO,
  PendingFile,
  PendingImage,
  PermissionMode,
  QueuedMessageItem,
  SlashCommandItem,
  TabId,
  TargetAgentOption,
  TaskStepItem,
  UserOptionAnswer,
  UserOptionsCardData,
} from "@/types";

export interface UiChatEntry {
  id: string;
  kind: "user" | "assistant" | "process" | "critical" | "options";
  roleLabel?: string;
  content?: string;
  images?: string[];
  files?: PendingFile[];
  injected?: boolean;
  runStateSummary?: any;
  eventType?: string;
  agentName?: string;
  stage?: string;
  meta?: Record<string, any>;
  optionsData?: UserOptionsCardData;
}

export interface ModelPickerEntry {
  key: string;
  configId: string | null;
  isKernel?: boolean;
  displayName: string;
  model: string;
  protocol?: string;
  protocolWarning?: string | null;
  defaultEffort: string;
  defaultContext: number;
  capabilities: ModelCapabilities;
}

interface ChatWorkbenchProps {
  chatId?: string | null;
  entries: UiChatEntry[];
  runMode: "chat" | "solve";
  streaming: boolean;
  hideProcess: boolean;
  promptText: string;
  onPromptTextChange: (val: string) => void;
  pendingImages: PendingImage[];
  onUploadImages: (files: FileList | File[]) => void;
  onRemoveImage: (idx: number) => void;
  pendingFiles: PendingFile[];
  uploadingFiles?: boolean;
  onUploadFiles: (files: FileList | File[]) => void;
  onRemoveFile: (idx: number) => void;
  allCommands: SlashCommandItem[];
  onSend: (overrideText?: string) => void;
  onCancel: () => void;
  onQueueMessage: () => void;
  queuedMessages: QueuedMessageItem[];
  onInsertQueuedNow: (id: string) => void;
  onEditQueued: (id: string, nextText: string) => void;
  onCancelQueued: (id: string) => void;
  taskSteps: TaskStepItem[];
  onDismissTaskSteps: () => void;
  backgroundJobs: BackgroundJobItem[];
  onCancelBackgroundJob: (jobId: string) => Promise<void> | void;
  onDismissBackgroundJob: (jobId: string) => void;
  onQuickSlashAction: (item: SlashCommandItem) => void;
  // Model Picker props
  modelEntries: ModelPickerEntry[];
  activeModelKey: string;
  modelPrefs: Record<string, { effort?: string; context_window?: number }>;
  onSelectModel: (key: string) => void;
  onSelectEffort: (key: string, effort: string) => void;
  onSelectContext: (key: string, tokens: number) => void;
  // Local Permissions props
  effectivePermissionMode: PermissionMode;
  defaultPermissionMode: PermissionMode;
  permissionSource: "settings" | "workspace";
  activeWorkspaceName?: string;
  onSelectWorkspacePermission: (mode: PermissionMode) => Promise<void> | void;
  onSetGlobalDefaultPermission: (mode: PermissionMode) => Promise<void> | void;
  onResetWorkspacePermission: () => Promise<void> | void;
  // External MCP & Execution Mode (+ Menu) props
  enabledMcps: string[];
  onToggleMcp: (mcpName: string) => void;
  mcpStatuses: McpServerStatusItem[];
  executionMode: ExecutionMode;
  onSelectExecutionMode: (mode: ExecutionMode) => void;
  targetAgent: TargetAgentOption;
  onSelectTargetAgent: (agent: TargetAgentOption) => void;
  onOpenWorkspaceModal: () => void;
  onSwitchTab: (tab: TabId) => void;
  onOpenFileLink: (req: FileLinkRequest) => void;
  onSubmitUserOptions: (questionId: string, answers: UserOptionAnswer[], cancelled: boolean) => Promise<void>;
  onToast: (msg: string) => void;
}

const STARTER_PROMPTS = [
  {
    tag: "LQR",
    title: "LQR 理论推导",
    text: "推导 1D 有限时域 LQR 系统的 Hamiltonian、伴随方程、最优控制律和 Riccati 微分方程，并给出标准 LaTeX 表达。",
  },
  {
    tag: "ODE",
    title: "五阶段闭环求解 Duffing",
    text: "/solve 2D Duffing 振子最优镇定：dx1/dt=x2, dx2/dt=-x1-0.5*x1**3-0.2*x2+u, L=x1**2+x2**2+u**2, Phi=x1**2+x2**2, x(0)=[1,0], t in [0,3]",
  },
  {
    tag: "MFG",
    title: "检索本地文献库",
    text: "检索本地知识库中关于 Mean-Field Game Fokker-Planck 质量守恒与耦合求解的文献结论，并给出引用出处。",
  },
  {
    tag: "FIG",
    title: "实验产物与框架图规划",
    text: "梳理当前工作区与最近沙盒实验指标，帮我规划一张适合 IEEE 期刊的方法框架图结构。",
  },
];

function getEffectivePref(
  entry: ModelPickerEntry,
  prefs: Record<string, { effort?: string; context_window?: number }>
) {
  const saved = prefs[entry.key] || {};
  const caps = entry.capabilities;
  const allowed = new Set((caps.effort_options || []).map((o) => o.value));
  let effort = saved.effort !== undefined ? saved.effort : entry.defaultEffort;
  if (caps.supports_effort && effort && !allowed.has(effort)) {
    effort = caps.default_effort || caps.effort_options[0]?.value || "";
  }
  if (!caps.supports_effort) effort = "";
  const context_window = saved.context_window || entry.defaultContext || 128000;
  return { effort, context_window };
}

function formatFileSize(bytes?: number): string {
  const b = Number(bytes || 0);
  if (b < 1024) return `${b} B`;
  if (b < 1024 * 1024) return `${(b / 1024).toFixed(1)} KB`;
  return `${(b / (1024 * 1024)).toFixed(1)} MB`;
}

function getDocVisualMeta(ext?: string) {
  const e = (ext || "").toLowerCase();
  if (e === ".pdf") {
    return {
      tag: "PDF",
      Icon: FileText,
      badgeCls: "bg-red-500/12 text-red-600 dark:text-red-400 border-red-500/20",
    };
  }
  if (e === ".docx" || e === ".doc") {
    return {
      tag: "WORD",
      Icon: FileText,
      badgeCls: "bg-sky-500/12 text-sky-600 dark:text-sky-400 border-sky-500/20",
    };
  }
  if (e === ".xlsx" || e === ".csv" || e === ".tsv") {
    return {
      tag: e === ".xlsx" ? "XLSX" : e.slice(1).toUpperCase(),
      Icon: FileSpreadsheet,
      badgeCls: "bg-emerald-500/12 text-emerald-600 dark:text-emerald-400 border-emerald-500/20",
    };
  }
  if (e === ".pptx") {
    return {
      tag: "PPTX",
      Icon: Presentation,
      badgeCls: "bg-amber-500/12 text-amber-600 dark:text-amber-400 border-amber-500/20",
    };
  }
  if ([".tex", ".bib", ".py", ".m", ".r", ".json", ".yaml", ".yml", ".xml", ".html"].includes(e)) {
    return {
      tag: e.slice(1).toUpperCase(),
      Icon: FileCode2,
      badgeCls: "bg-indigo-500/12 text-indigo-600 dark:text-indigo-400 border-indigo-500/20",
    };
  }
  return {
    tag: (e.replace(/^\./, "") || "FILE").toUpperCase().slice(0, 6),
    Icon: FileText,
    badgeCls: "bg-[var(--bg-subtle)] text-[var(--ink-secondary)] border-[var(--border)]",
  };
}

function formatFileSubtitle(f: PendingFile): string {
  const parts: string[] = [formatFileSize(f.size)];
  if (typeof f.page_count === "number" && f.page_count > 0) parts.push(`${f.page_count} 页`);
  else if (typeof f.slide_count === "number" && f.slide_count > 0) parts.push(`${f.slide_count} 幻灯片`);
  else if (typeof f.sheet_count === "number" && f.sheet_count > 0) parts.push(`${f.sheet_count} 工作表`);
  return parts.join(" · ");
}

type RenderBlock =
  | { type: "item"; item: UiChatEntry }
  | { type: "process_group"; id: string; items: UiChatEntry[] };

export const ChatWorkbench: React.FC<ChatWorkbenchProps> = ({
  chatId,
  entries,
  runMode,
  streaming,
  hideProcess,
  promptText,
  onPromptTextChange,
  pendingImages,
  onUploadImages,
  onRemoveImage,
  pendingFiles,
  uploadingFiles,
  onUploadFiles,
  onRemoveFile,
  allCommands,
  onSend,
  onCancel,
  onQueueMessage,
  queuedMessages,
  onInsertQueuedNow,
  onEditQueued,
  onCancelQueued,
  taskSteps,
  onDismissTaskSteps,
  backgroundJobs,
  onCancelBackgroundJob,
  onDismissBackgroundJob,
  onQuickSlashAction,
  modelEntries,
  activeModelKey,
  modelPrefs,
  onSelectModel,
  onSelectEffort,
  onSelectContext,
  effectivePermissionMode,
  defaultPermissionMode,
  permissionSource,
  activeWorkspaceName,
  onSelectWorkspacePermission,
  onSetGlobalDefaultPermission,
  onResetWorkspacePermission,
  enabledMcps,
  onToggleMcp,
  mcpStatuses,
  executionMode,
  onSelectExecutionMode,
  targetAgent,
  onSelectTargetAgent,
  onOpenWorkspaceModal,
  onSwitchTab,
  onOpenFileLink,
  onSubmitUserOptions,
  onToast,
}) => {
  const scrollRef = useRef<HTMLDivElement>(null);
  const inputRef = useRef<HTMLTextAreaElement>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const docInputRef = useRef<HTMLInputElement>(null);
  const pickerRef = useRef<HTMLDivElement>(null);
  const triggerRef = useRef<HTMLButtonElement>(null);
  const contextMenuRef = useRef<HTMLDivElement>(null);
  const contextTriggerRef = useRef<HTMLButtonElement>(null);
  const dragDepthRef = useRef(0);

  const [slashIdx, setSlashIdx] = useState(0);
  const [slashDismissed, setSlashDismissed] = useState(false);
  const [pickerOpen, setPickerOpen] = useState(false);
  const [contextMenuOpen, setContextMenuOpen] = useState(false);
  const [isDragOver, setIsDragOver] = useState(false);
  const [hoverModelKey, setHoverModelKey] = useState(activeModelKey);
  const [copiedId, setCopiedId] = useState<string | null>(null);
  const [composerHeight, setComposerHeight] = useState<number>(() => {
    try {
      const saved = parseInt(localStorage.getItem("dynopt_composer_height") || "72", 10);
      if (Number.isFinite(saved) && saved >= 48 && saved <= 480) return saved;
    } catch {}
    return 72;
  });
  const [resizingComposer, setResizingComposer] = useState(false);
  const composerDragRef = useRef<{ y: number; h: number }>({ y: 0, h: 72 });

  useEffect(() => {
    if (!resizingComposer) return;
    const onMove = (e: MouseEvent) => {
      const delta = composerDragRef.current.y - e.clientY;
      const maxH = Math.max(160, Math.min(480, Math.floor(window.innerHeight * 0.55)));
      const next = Math.max(48, Math.min(maxH, Math.round(composerDragRef.current.h + delta)));
      setComposerHeight(next);
    };
    const onUp = () => setResizingComposer(false);
    window.addEventListener("mousemove", onMove);
    window.addEventListener("mouseup", onUp);
    return () => {
      window.removeEventListener("mousemove", onMove);
      window.removeEventListener("mouseup", onUp);
    };
  }, [resizingComposer]);

  useEffect(() => {
    try {
      localStorage.setItem("dynopt_composer_height", String(composerHeight));
    } catch {}
  }, [composerHeight]);

  // Close + Add Context popover on outside click / Escape
  useEffect(() => {
    if (!contextMenuOpen) return;
    const onDocClick = (e: MouseEvent) => {
      if (
        contextMenuRef.current &&
        contextTriggerRef.current &&
        !contextMenuRef.current.contains(e.target as Node) &&
        !contextTriggerRef.current.contains(e.target as Node)
      ) {
        setContextMenuOpen(false);
      }
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") setContextMenuOpen(false);
    };
    document.addEventListener("mousedown", onDocClick);
    document.addEventListener("keydown", onKey);
    return () => {
      document.removeEventListener("mousedown", onDocClick);
      document.removeEventListener("keydown", onKey);
    };
  }, [contextMenuOpen]);

  const mcpStatusMap = useMemo(() => {
    const map: Record<string, McpServerStatusItem> = {};
    for (const s of mcpStatuses || []) {
      if (s?.name) map[s.name] = s;
    }
    return map;
  }, [mcpStatuses]);

  const SUBAGENT_CHOICES: ReadonlyArray<{
    id: Exclude<TargetAgentOption, "auto">;
    label: string;
    zhRole: string;
  }> = [
    { id: "Formulator", label: "Formulator", zhRole: "理论建模" },
    { id: "Solver", label: "Solver", zhRole: "数值求解" },
    { id: "Coder", label: "Coder", zhRole: "科研编程" },
    { id: "Debugger", label: "Debugger", zhRole: "物理排障" },
    { id: "Analyst", label: "Analyst", zhRole: "数据分析" },
    { id: "Illustrator", label: "Illustrator", zhRole: "学术绘图" },
    { id: "PaperWriter", label: "PaperWriter", zhRole: "论文排版" },
    { id: "Reviewer", label: "Reviewer", zhRole: "学术审查" },
  ];

  const activeAddonsCount =
    enabledMcps.length +
    (executionMode !== "standard" ? 1 : 0) +
    (targetAgent !== "auto" ? 1 : 0);

  // 智能贴底跟随：仅当用户停留在底部时跟随新流式输出；用户一旦向上滑即锁定阅读位置，绝不强行拉回底部
  const stickToBottomRef = useRef(true);
  const isProgrammaticScrollRef = useRef(false);
  const lastScrollTopRef = useRef(0);
  const prevChatIdRef = useRef<string | null | undefined>(chatId);
  const prevUserMsgCountRef = useRef(0);
  const [showScrollDown, setShowScrollDown] = useState(false);

  const scrollToBottomNow = (behavior: ScrollBehavior = "auto") => {
    const el = scrollRef.current;
    if (!el) return;
    isProgrammaticScrollRef.current = true;
    if (behavior === "smooth") {
      el.scrollTo({ top: el.scrollHeight, behavior: "smooth" });
      window.setTimeout(() => {
        isProgrammaticScrollRef.current = false;
        if (scrollRef.current) lastScrollTopRef.current = scrollRef.current.scrollTop;
      }, 360);
    } else {
      el.scrollTop = el.scrollHeight;
      lastScrollTopRef.current = el.scrollTop;
      window.requestAnimationFrame(() => {
        if (scrollRef.current) lastScrollTopRef.current = scrollRef.current.scrollTop;
        isProgrammaticScrollRef.current = false;
      });
    }
  };

  // 切换会话时重置为贴底并滚到该会话最新处
  useEffect(() => {
    if (prevChatIdRef.current !== chatId) {
      prevChatIdRef.current = chatId;
      prevUserMsgCountRef.current = entries.filter((e) => e.kind === "user").length;
      stickToBottomRef.current = true;
      setShowScrollDown(false);
      scrollToBottomNow("auto");
    }
  }, [chatId, entries]);

  // 仅当保持贴底状态或用户刚发送新消息时才自动滚动，绝不打断用户向上翻阅历史内容
  useEffect(() => {
    const el = scrollRef.current;
    if (!el) return;
    const userCount = entries.filter((e) => e.kind === "user").length;
    const userJustSent = userCount > prevUserMsgCountRef.current;
    prevUserMsgCountRef.current = userCount;

    if (userJustSent) {
      stickToBottomRef.current = true;
      setShowScrollDown(false);
      scrollToBottomNow("auto");
      return;
    }

    if (stickToBottomRef.current) {
      scrollToBottomNow("auto");
    } else {
      const dist = el.scrollHeight - el.scrollTop - el.clientHeight;
      setShowScrollDown(dist > 60);
    }
  }, [entries]);

  const handleMessagesWheel = (e: React.WheelEvent<HTMLDivElement>) => {
    if (e.deltaY < 0) {
      isProgrammaticScrollRef.current = false;
      stickToBottomRef.current = false;
      const el = scrollRef.current;
      if (el && el.scrollHeight - el.scrollTop - el.clientHeight > 24) {
        setShowScrollDown(true);
      }
    }
  };

  const handleMessagesScroll = () => {
    const el = scrollRef.current;
    if (!el) return;
    const distFromBottom = el.scrollHeight - el.scrollTop - el.clientHeight;
    const scrolledUp = el.scrollTop < lastScrollTopRef.current - 2;
    lastScrollTopRef.current = el.scrollTop;

    if (isProgrammaticScrollRef.current) {
      if (distFromBottom <= 8) isProgrammaticScrollRef.current = false;
      return;
    }

    if (scrolledUp && distFromBottom > 4) {
      stickToBottomRef.current = false;
      setShowScrollDown(distFromBottom > 40);
    } else if (!scrolledUp && distFromBottom <= 24) {
      stickToBottomRef.current = true;
      setShowScrollDown(false);
    } else if (!stickToBottomRef.current) {
      setShowScrollDown(distFromBottom > 60);
    }
  };

  // Close picker on outside click / Escape
  useEffect(() => {
    if (!pickerOpen) return;
    const onDocClick = (e: MouseEvent) => {
      if (
        pickerRef.current &&
        triggerRef.current &&
        !pickerRef.current.contains(e.target as Node) &&
        !triggerRef.current.contains(e.target as Node)
      ) {
        setPickerOpen(false);
      }
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") setPickerOpen(false);
    };
    document.addEventListener("mousedown", onDocClick);
    document.addEventListener("keydown", onKey);
    return () => {
      document.removeEventListener("mousedown", onDocClick);
      document.removeEventListener("keydown", onKey);
    };
  }, [pickerOpen]);

  // Slash command filtering
  const slashMatches = useMemo(() => {
    if (slashDismissed || !promptText.startsWith("/") || promptText.includes("\n")) return [];
    const q = promptText.slice(1).toLowerCase().trim();
    return allCommands
      .filter(
        (c) =>
          !q ||
          c.name.toLowerCase().includes(q) ||
          (c.short_name || "").toLowerCase().includes(q) ||
          (c.description || "").toLowerCase().includes(q)
      )
      .slice(0, 30);
  }, [allCommands, promptText, slashDismissed]);

  useEffect(() => {
    setSlashIdx(0);
    setSlashDismissed(false);
  }, [promptText]);

  // Group consecutive process items into a single collapsible timeline block
  const blocks = useMemo<RenderBlock[]>(() => {
    const out: RenderBlock[] = [];
    for (const item of entries) {
      if (item.kind === "process") {
        const last = out[out.length - 1];
        if (last && last.type === "process_group") {
          last.items.push(item);
        } else {
          out.push({ type: "process_group", id: `pg_${item.id}`, items: [item] });
        }
      } else {
        out.push({ type: "item", item });
      }
    }
    return out;
  }, [entries]);

  // Identify the currently active specialist subagent for live Dynamic Island display
  const liveActiveAgent = useMemo(() => {
    if (!streaming) return null;
    for (let i = entries.length - 1; i >= 0; i -= 1) {
      const ev = entries[i];
      if (ev.kind === "process" || ev.kind === "critical") {
        return resolveAgentIdentity(ev.agentName, ev.content, ev.stage);
      }
      if (ev.kind === "assistant") {
        return resolveAgentIdentity(ev.roleLabel);
      }
    }
    return resolveAgentIdentity("Coordinator");
  }, [entries, streaming]);

  const activeEntry =
    modelEntries.find((m) => m.key === activeModelKey) || modelEntries[0] || null;
  const activePref = activeEntry ? getEffectivePref(activeEntry, modelPrefs) : null;
  const hoverEntry =
    modelEntries.find((m) => m.key === hoverModelKey) || activeEntry || null;
  const hoverPref = hoverEntry ? getEffectivePref(hoverEntry, modelPrefs) : null;

  const copyMessage = async (id: string, text: string, label = "内容") => {
    if (!text) return;
    const ok = await copyTextToClipboard(text);
    if (ok) {
      setCopiedId(id);
      onToast(`已复制${label}`);
      setTimeout(() => setCopiedId((prev) => (prev === id ? null : prev)), 1500);
    } else {
      onToast("复制失败，请手动使用 Ctrl+C");
    }
  };

  const permissionLabelMap: Record<PermissionMode, string> = {
    request_review: "逐条审批",
    default: "默认保护",
    auto: "智能放行",
    turbo: "极速无阻",
  };

  return (
    <div className="flex h-full min-h-0 flex-col bg-[var(--bg-canvas)]">
      {/* Centered Reading Stream */}
      <div className="relative flex min-h-0 flex-1 flex-col">
        <div
          ref={scrollRef}
          id="messagesBox"
          onWheel={handleMessagesWheel}
          onScroll={handleMessagesScroll}
          onMouseDown={(e) => {
            const el = scrollRef.current;
            if (el && e.clientX >= el.getBoundingClientRect().right - 20) {
              isProgrammaticScrollRef.current = false;
            }
          }}
          onTouchStart={() => {
            isProgrammaticScrollRef.current = false;
          }}
          className={`quiet-scroll flex-1 px-6 py-6 ${hideProcess ? "hide-process" : ""}`}
        >
        <div
          className={`mx-auto flex w-full max-w-[820px] flex-col gap-5 ${
            blocks.length === 0 ? "min-h-full justify-center" : ""
          }`}
        >
          {blocks.length === 0 ? (
            <motion.div
              initial={{ opacity: 0, y: 8 }}
              animate={{ opacity: 1, y: 0 }}
              transition={IOS_SPRING}
              className="py-4"
            >
              <div className="mb-6 flex items-center gap-3">
                <ProjectLogo size={40} />
                <div className="min-w-0">
                  <h2 className="m-0 text-[20px] font-semibold leading-tight text-[var(--ink)]">
                    DynOpt-Master
                  </h2>
                  <p className="mt-0.5 text-[13px] text-[var(--ink-secondary)]">
                    最优控制、微分博弈、PDE、随机 BSDE、平均场博弈与神经算子科研工作台
                  </p>
                </div>
              </div>

              <div className="grid grid-cols-1 gap-4 lg:grid-cols-[minmax(0,1.35fr)_minmax(248px,1fr)]">
                {/* Left Column: Benchmark Quick-Start Workflows */}
                <div className="surface-card flex flex-col overflow-hidden rounded-xl">
                  <div className="flex shrink-0 items-center justify-between border-b border-[var(--border)] bg-[var(--bg-rail)] px-4 py-2.5">
                    <span className="text-[12px] font-medium text-[var(--ink-secondary)]">
                      常用科研工作流
                    </span>
                    <span className="flex items-center gap-1 text-[12px] text-[var(--ink-muted)]">
                      <span>键入</span>
                      <kbd className="keycap">/</kbd>
                      <span>调用技能</span>
                    </span>
                  </div>
                  <div className="flex flex-1 flex-col divide-y divide-[var(--border)]">
                    {STARTER_PROMPTS.map((sp) => (
                      <button
                        key={sp.title}
                        type="button"
                        onClick={() => onSend(sp.text)}
                        className="btn-press group flex flex-1 w-full items-start gap-3 px-4 py-3 text-left transition-colors hover:bg-[var(--bg-hover)]"
                      >
                        <span className="mt-0.5 inline-flex w-10 shrink-0 items-center justify-center rounded border border-[var(--border-strong)] bg-[var(--bg-rail)] py-0.5 font-mono-code text-[11px] font-medium text-[var(--ink-secondary)]">
                          {sp.tag}
                        </span>
                        <div className="min-w-0 flex-1">
                          <div className="flex items-center justify-between gap-2 text-[14px] font-medium text-[var(--ink)] group-hover:text-[var(--accent)]">
                            <span className="truncate">{sp.title}</span>
                            <ChevronRight
                              strokeWidth={1.65}
                              className="h-4 w-4 shrink-0 text-[var(--ink-muted)] group-hover:text-[var(--accent)]"
                            />
                          </div>
                          <div className="mt-0.5 line-clamp-2 text-[12px] leading-relaxed text-[var(--ink-muted)]">
                            {sp.text}
                          </div>
                        </div>
                      </button>
                    ))}
                  </div>
                </div>

                {/* Right Column: Live Harness Telemetry & Specialist Pipeline */}
                <div className="surface-card flex flex-col justify-between rounded-xl p-4">
                  <div>
                    <div className="mb-3 flex items-center justify-between">
                      <span className="text-[12px] font-medium text-[var(--ink-secondary)]">
                        运行环境
                      </span>
                      <span className="inline-flex items-center gap-1.5 font-mono-code text-[11px] text-[var(--ink-muted)]">
                        <span className="h-1.5 w-1.5 rounded-full bg-[var(--ok)]" />
                        <span>Harness 就绪</span>
                      </span>
                    </div>
                    <dl className="m-0 space-y-2 border-b border-[var(--border)] pb-3 text-[12px]">
                      <div className="flex items-center justify-between gap-2">
                        <dt className="text-[var(--ink-muted)]">推理模型</dt>
                        <dd className="m-0 truncate font-mono-code text-[var(--ink)]">
                          {activeEntry ? activeEntry.displayName : "未配置"}
                          {activePref ? ` · ${formatCtxKM(activePref.context_window)}` : ""}
                        </dd>
                      </div>
                      <div className="flex items-center justify-between gap-2">
                        <dt className="text-[var(--ink-muted)]">检索范围</dt>
                        <dd className="m-0 truncate text-[var(--ink)]">
                          {enabledMcps.length === 0
                            ? "仅本地科研文献库"
                            : `本地库 + ${enabledMcps.length} 项 MCP`}
                        </dd>
                      </div>
                      <div className="flex items-center justify-between gap-2">
                        <dt className="text-[var(--ink-muted)]">权限档位</dt>
                        <dd className="m-0 text-[var(--ink)]">
                          {permissionLabelMap[effectivePermissionMode]}
                        </dd>
                      </div>
                    </dl>
                  </div>

                  <div className="pt-3">
                    <div className="mb-2 text-[12px] font-medium text-[var(--ink-secondary)]">
                      专家协作成员（8）
                    </div>
                    <div className="grid grid-cols-2 gap-1.5">
                      {AGENT_SQUAD_LIST.map((ag) => (
                        <div
                          key={ag.id}
                          title={`${ag.name} · ${ag.zhRole}：${ag.description}`}
                          className="flex items-center gap-2 rounded-lg border border-[var(--border)] bg-[var(--bg-rail)] px-2 py-1.5"
                        >
                          <AgentAvatar identity={ag} size={20} />
                          <div className="min-w-0 flex-1">
                            <div className="truncate text-[12px] font-medium leading-tight text-[var(--ink)]">
                              {ag.id === "verifier" ? "Verifier" : ag.name}
                            </div>
                            <div className="truncate text-[11px] leading-tight text-[var(--ink-muted)]">
                              {ag.shortTag}
                            </div>
                          </div>
                        </div>
                      ))}
                    </div>
                  </div>
                </div>
              </div>
            </motion.div>
          ) : (
            blocks.map((blk, blkIdx) => {
              if (blk.type === "process_group") {
                const lastEv = blk.items[blk.items.length - 1];
                const groupAgent = resolveAgentIdentity(
                  lastEv.agentName,
                  lastEv.content,
                  lastEv.stage
                );
                const isLiveGroup = streaming && blkIdx === blocks.length - 1;
                const latestSummary =
                  lastEv.eventType === "thinking"
                    ? `${groupAgent.zhRole}思考中`
                    : `${lastEv.eventType || "step"} · ${String(lastEv.content || "").slice(0, 52)}`;
                return (
                  <details
                    key={blk.id}
                    className="process-fold-block group overflow-hidden rounded-xl border border-[var(--border)] bg-[var(--bg-rail)]"
                  >
                    <summary className="flex cursor-pointer list-none items-center justify-between gap-3 px-3 py-2 text-[12px] text-[var(--ink-secondary)] select-none transition-colors hover:bg-[var(--bg-hover)]">
                      <span className="flex min-w-0 items-center gap-2 font-medium">
                        <AgentBadgePill identity={groupAgent} live={isLiveGroup} />
                        <span className="hidden text-[12px] text-[var(--ink-secondary)] sm:inline">
                          思考与工具过程
                        </span>
                        <span className="shrink-0 font-mono-code text-[12px] text-[var(--ink-muted)]">
                          {blk.items.length} 步
                        </span>
                      </span>
                      <span className="flex min-w-0 items-center gap-1.5 truncate font-mono-code text-[12px] text-[var(--ink-muted)]">
                        <span className="truncate">{latestSummary}</span>
                        <ChevronDown
                          strokeWidth={1.65}
                          className="h-4 w-4 shrink-0 transition-transform duration-150 group-open:rotate-180"
                        />
                      </span>
                    </summary>
                    <div className="space-y-2 border-t border-[var(--border)] bg-[var(--bg-canvas)] p-3">
                      {blk.items.map((ev) => {
                        const evAgent = resolveAgentIdentity(ev.agentName, ev.content, ev.stage);
                        const evFullText =
                          ev.eventType === "thinking"
                            ? ev.content || ""
                            : `${ev.content || ""}${ev.meta?.arguments ? `\n${ev.meta.arguments}` : ""}`;
                        return (
                          <div
                            key={ev.id}
                            data-copy-block="process"
                            data-copy-label="过程记录"
                            data-copy-text={evFullText}
                            className={`rounded-lg border px-3 py-2 text-[12px] ${
                              ev.eventType === "thinking"
                                ? "border-[var(--border-strong)] bg-[var(--bg-rail)] text-[var(--ink)]"
                                : "border-[var(--border)] bg-[var(--bg-canvas)] font-mono-code text-[var(--ink-secondary)]"
                            }`}
                          >
                            <div className="mb-1 flex items-center justify-between gap-2 text-[12px] font-medium text-[var(--ink-muted)]">
                              <span className="flex min-w-0 items-center gap-2">
                                <AgentAvatar identity={evAgent} size={18} />
                                <span className="text-[var(--ink-secondary)]">
                                  {evAgent.name} · {evAgent.shortTag}
                                </span>
                                <span className="font-mono-code font-normal text-[var(--ink-muted)]">
                                  {[ev.eventType, ev.stage].filter(Boolean).join(" · ")}
                                </span>
                              </span>
                              {evFullText && (
                                <button
                                  type="button"
                                  title="一键复制该步骤内容"
                                  onClick={() => copyMessage(`proc_${ev.id}`, evFullText, "过程内容")}
                                  className="btn-press inline-flex shrink-0 items-center gap-1 rounded px-1.5 py-0.5 text-[11px] font-normal text-[var(--ink-muted)] hover:bg-[var(--bg-hover)] hover:text-[var(--ink)]"
                                >
                                  {copiedId === `proc_${ev.id}` ? (
                                    <Check strokeWidth={1.65} className="h-3 w-3 text-[var(--ok)]" />
                                  ) : (
                                    <Copy strokeWidth={1.65} className="h-3 w-3" />
                                  )}
                                  <span>{copiedId === `proc_${ev.id}` ? "已复制" : "复制"}</span>
                                </button>
                              )}
                            </div>
                            <div data-copy-content="true">
                              {ev.eventType === "thinking" ? (
                                <MarkdownMath
                                  content={ev.content || ""}
                                  className="text-[13px]"
                                  onOpenFileLink={onOpenFileLink}
                                />
                              ) : (
                                <div className="whitespace-pre-wrap break-all">{evFullText}</div>
                              )}
                            </div>
                          </div>
                        );
                      })}
                    </div>
                  </details>
                );
              }

              const item = blk.item;

              if (item.kind === "options" && item.optionsData) {
                return (
                  <UserOptionsCard
                    key={item.id}
                    data={item.optionsData}
                    onSubmit={onSubmitUserOptions}
                  />
                );
              }

              if (item.kind === "critical") {
                const isApproval = item.eventType === "approval_required";
                const critHeader = [item.eventType, item.agentName, item.stage].filter(Boolean).join(" · ");
                const critText = [critHeader, item.content || ""].filter(Boolean).join("\n");
                return (
                  <div
                    key={item.id}
                    data-copy-block="critical"
                    data-copy-label="系统提示"
                    data-copy-text={critText}
                    className={`flex items-start gap-2.5 rounded-xl border px-4 py-3 text-[13px] ${
                      isApproval
                        ? "border-[var(--accent-border)] bg-[var(--accent-soft)] text-[var(--accent)]"
                        : "border-[var(--danger)]/30 bg-[var(--danger-soft)] text-[var(--danger)]"
                    }`}
                  >
                    {isApproval ? (
                      <ShieldAlert strokeWidth={1.65} className="mt-0.5 h-4 w-4 shrink-0" />
                    ) : (
                      <AlertCircle strokeWidth={1.65} className="mt-0.5 h-4 w-4 shrink-0" />
                    )}
                    <div data-copy-content="true" className="min-w-0 flex-1 whitespace-pre-wrap break-words">
                      <div className="font-medium">{critHeader}</div>
                      <div>{item.content}</div>
                    </div>
                    {critText && (
                      <button
                        type="button"
                        title="一键复制提示内容"
                        onClick={() => copyMessage(`crit_${item.id}`, critText, "提示内容")}
                        className="btn-press inline-flex shrink-0 items-center gap-1 rounded-md px-1.5 py-0.5 text-[11.5px] opacity-75 transition-opacity hover:bg-black/5 hover:opacity-100 dark:hover:bg-white/10"
                      >
                        {copiedId === `crit_${item.id}` ? (
                          <Check strokeWidth={1.65} className="h-3.5 w-3.5" />
                        ) : (
                          <Copy strokeWidth={1.65} className="h-3.5 w-3.5" />
                        )}
                        <span>{copiedId === `crit_${item.id}` ? "已复制" : "复制"}</span>
                      </button>
                    )}
                  </div>
                );
              }

              if (item.kind === "user") {
                const userText = item.content || "";
                return (
                  <div key={item.id} className="group flex flex-col items-end">
                    <div
                      data-copy-block="user"
                      data-copy-label="提问原文"
                      data-copy-text={userText}
                      className="user-bubble max-w-[82%] select-text rounded-2xl rounded-br-md px-4 py-3 text-[length:var(--font-size-prose,14px)] text-[var(--ink)]"
                    >
                      {item.injected && (
                        <div className="mb-1.5 inline-flex items-center gap-1 rounded border border-[var(--accent-border)] bg-[var(--accent-soft)] px-2 py-0.5 text-[11px] font-medium text-[var(--accent)]">
                          <span>顺带追加 · 不打断原问题</span>
                        </div>
                      )}
                      <div data-copy-content="true" className="whitespace-pre-wrap break-words">
                        {userText}
                      </div>
                      {item.images && item.images.length > 0 && (
                        <div className="mt-2 flex flex-wrap gap-2">
                          {item.images.map((u, idx) => (
                            <a key={idx} href={u} target="_blank" rel="noreferrer">
                              <img
                                src={u}
                                alt="uploaded"
                                className="max-h-36 max-w-[200px] rounded-lg border border-[var(--border)] bg-[var(--bg-canvas)] object-cover"
                              />
                            </a>
                          ))}
                        </div>
                      )}
                      {item.files && item.files.length > 0 && (
                        <div className="mt-2 flex flex-wrap gap-1.5">
                          {item.files.map((f, idx) => {
                            const visual = getDocVisualMeta(f.ext);
                            const DocIcon = visual.Icon;
                            return (
                              <button
                                key={`${f.file_id || f.filename}_${idx}`}
                                type="button"
                                title={`点击在右侧预览「${f.filename}」`}
                                onClick={() =>
                                  onOpenFileLink({
                                    target: f.abs_path || f.url,
                                    label: f.filename,
                                  })
                                }
                                className="btn-press inline-flex max-w-[240px] items-center gap-2 rounded-xl border border-[var(--border-strong)] bg-[var(--bg-canvas)]/90 px-2.5 py-1.5 text-left transition-colors hover:border-[var(--accent-border)] hover:bg-[var(--bg-canvas)]"
                              >
                                <span
                                  className={`inline-flex h-7 w-7 shrink-0 items-center justify-center rounded-lg border ${visual.badgeCls}`}
                                >
                                  <DocIcon strokeWidth={1.7} className="h-3.5 w-3.5" />
                                </span>
                                <span className="min-w-0 flex-1">
                                  <span className="block truncate text-[12px] font-medium text-[var(--ink)]">
                                    {f.filename}
                                  </span>
                                  <span className="block truncate font-mono-code text-[10.5px] text-[var(--ink-muted)]">
                                    {visual.tag} · {formatFileSubtitle(f)}
                                  </span>
                                </span>
                              </button>
                            );
                          })}
                        </div>
                      )}
                    </div>
                    {userText && (
                      <div className="mt-1 flex items-center justify-end gap-1 pr-1">
                        <button
                          type="button"
                          data-copy-btn="user"
                          title="一键复制整条提问"
                          onClick={() => copyMessage(item.id, userText, "提问原文")}
                          className="btn-press inline-flex items-center gap-1 rounded-md px-2 py-0.5 text-[11.5px] text-[var(--ink-muted)] opacity-75 transition-opacity hover:bg-[var(--bg-hover)] hover:text-[var(--ink)] group-hover:opacity-100"
                        >
                          {copiedId === item.id ? (
                            <Check strokeWidth={1.65} className="h-3.5 w-3.5 text-[var(--ok)]" />
                          ) : (
                            <Copy strokeWidth={1.65} className="h-3.5 w-3.5" />
                          )}
                          <span>{copiedId === item.id ? "已复制" : "复制"}</span>
                        </button>
                        <button
                          type="button"
                          title="填入输入框重新编辑"
                          onClick={() => {
                            onPromptTextChange(userText);
                            onToast("已填入输入框，可直接修改发送");
                          }}
                          className="btn-press inline-flex items-center gap-1 rounded-md px-2 py-0.5 text-[11.5px] text-[var(--ink-muted)] opacity-65 transition-opacity hover:bg-[var(--bg-hover)] hover:text-[var(--ink)] group-hover:opacity-100"
                        >
                          <CornerUpLeft strokeWidth={1.65} className="h-3.5 w-3.5" />
                          <span>填入输入框</span>
                        </button>
                      </div>
                    )}
                  </div>
                );
              }

              // Assistant editorial prose message
              const parsed = splitThinkContent(item.content || "");
              const roleMeta = resolveAgentIdentity(item.roleLabel);
              const figs: string[] = [
                ...(item.runStateSummary?.figure_paths || []),
                ...(item.runStateSummary?.diagram_paths || []).filter((p: string) =>
                  p.toLowerCase().endsWith(".png")
                ),
              ];
              const budgetInfo = item.runStateSummary?.budget_summary;
              const budgetTokens = Number(budgetInfo?.total_tokens || 0);
              const budgetTurns = Number(budgetInfo?.turns_used || 0);
              const budgetPruned = Number(budgetInfo?.pruned_tool_outputs || 0);
              const budgetSubTokens = Number(budgetInfo?.subagent_tokens || 0);
              const budgetLabel =
                !parsed.inProgress && budgetInfo && (budgetTokens > 0 || budgetTurns > 1 || budgetPruned > 0)
                  ? [
                      budgetTurns > 0 ? `${budgetTurns}/${budgetInfo.max_turns || 120} 步` : "",
                      budgetTokens > 0
                        ? `${budgetTokens >= 1000 ? `${(budgetTokens / 1000).toFixed(1)}k` : budgetTokens} tok${
                            budgetSubTokens > 0
                              ? `（含子专家 ${
                                  budgetSubTokens >= 1000
                                    ? `${(budgetSubTokens / 1000).toFixed(1)}k`
                                    : budgetSubTokens
                                }）`
                              : ""
                          }`
                        : "",
                      budgetPruned > 0 ? `已剪枝 ${budgetPruned} 条` : "",
                      budgetInfo.soft_nudge_emitted ? "软预算收敛" : "",
                    ]
                      .filter(Boolean)
                      .join(" · ")
                  : "";

              return (
                <div
                  key={item.id}
                  data-copy-block="assistant"
                  data-copy-label="回答原文"
                  data-copy-text={parsed.answerText || ""}
                  className="group flex items-start gap-3"
                >
                  {roleMeta.id === "project" ? (
                    <ProjectLogo size={28} className="mt-0.5" />
                  ) : (
                    <AgentAvatar identity={roleMeta} size={28} className="mt-0.5" />
                  )}
                  <div className="min-w-0 flex-1">
                    <div className="mb-1.5 flex items-center justify-between gap-2">
                      <span className="inline-flex min-w-0 items-baseline gap-2">
                        <span className="truncate text-[13px] font-semibold text-[var(--ink)]">
                          {item.roleLabel || roleMeta.name}
                        </span>
                        <span className="shrink-0 text-[12px] text-[var(--ink-muted)]">
                          {roleMeta.zhRole}
                        </span>
                        {budgetLabel && (
                          <span
                            className="hidden shrink-0 rounded-full border border-[var(--border)] bg-[var(--bg-rail)] px-2 py-0.5 text-[10.5px] font-normal text-[var(--ink-muted)] sm:inline-flex"
                            title="本轮主控与子专家共享预算消耗与上下文剪枝统计"
                          >
                            {budgetLabel}
                          </span>
                        )}
                      </span>
                      {parsed.answerText && (
                        <button
                          type="button"
                          title="一键复制整条回答"
                          onClick={() => copyMessage(item.id, parsed.answerText, "回答原文")}
                          className="btn-press inline-flex items-center gap-1 rounded-md px-2 py-0.5 text-[12px] text-[var(--ink-muted)] opacity-75 transition-opacity hover:bg-[var(--bg-hover)] hover:text-[var(--ink)] group-hover:opacity-100"
                        >
                          {copiedId === item.id ? (
                            <Check strokeWidth={1.65} className="h-3.5 w-3.5 text-[var(--ok)]" />
                          ) : (
                            <Copy strokeWidth={1.65} className="h-3.5 w-3.5" />
                          )}
                          <span>{copiedId === item.id ? "已复制" : "复制"}</span>
                        </button>
                      )}
                    </div>

                    {(parsed.thinkingText || parsed.inProgress) && (
                      <details
                        data-copy-block="process"
                        data-copy-label="模型思考过程"
                        data-copy-text={parsed.thinkingText || ""}
                        className="process-fold-block mb-3 overflow-hidden rounded-xl border border-[var(--border)] bg-[var(--bg-rail)]"
                      >
                        <summary className="flex cursor-pointer list-none items-center justify-between gap-2 px-3 py-2 text-[12px] font-medium text-[var(--ink-secondary)] select-none hover:bg-[var(--bg-hover)]">
                          <span className="flex items-center gap-2">
                            <Brain strokeWidth={1.65} className="h-3.5 w-3.5 text-[var(--ink-muted)]" />
                            <span>
                              {parsed.inProgress
                                ? "模型深度思考中"
                                : `模型思考过程（${parsed.thinkingText.length} 字）`}
                            </span>
                          </span>
                          {parsed.thinkingText && (
                            <span
                              role="button"
                              tabIndex={0}
                              title="一键复制思考过程"
                              onClick={(e) => {
                                e.preventDefault();
                                e.stopPropagation();
                                copyMessage(`think_${item.id}`, parsed.thinkingText, "思考过程");
                              }}
                              onKeyDown={(e) => {
                                if (e.key === "Enter" || e.key === " ") {
                                  e.preventDefault();
                                  copyMessage(`think_${item.id}`, parsed.thinkingText, "思考过程");
                                }
                              }}
                              className="inline-flex items-center gap-1 rounded px-1.5 py-0.5 text-[11px] font-normal text-[var(--ink-muted)] hover:bg-[var(--bg-canvas)] hover:text-[var(--ink)]"
                            >
                              {copiedId === `think_${item.id}` ? (
                                <Check strokeWidth={1.65} className="h-3 w-3 text-[var(--ok)]" />
                              ) : (
                                <Copy strokeWidth={1.65} className="h-3 w-3" />
                              )}
                              <span>{copiedId === `think_${item.id}` ? "已复制" : "复制"}</span>
                            </span>
                          )}
                        </summary>
                        <div
                          data-copy-content="true"
                          className="border-t border-[var(--border)] bg-[var(--bg-canvas)] px-3 py-2.5 text-[13px]"
                        >
                          <MarkdownMath content={parsed.thinkingText} onOpenFileLink={onOpenFileLink} />
                        </div>
                      </details>
                    )}

                    <div data-copy-content="true" className="select-text">
                      <MarkdownMath content={parsed.answerText} onOpenFileLink={onOpenFileLink} />
                    </div>

                    {figs.length > 0 && (
                      <div className="mt-3 flex flex-wrap gap-3">
                        {figs.map((fp) => (
                          <button
                            key={fp}
                            type="button"
                            onClick={() => onOpenFileLink({ target: fp, label: fp.split(/[\\/]/).pop() })}
                            className="surface-card btn-press block w-[224px] cursor-pointer overflow-hidden rounded-xl p-2 text-left transition-colors hover:border-[var(--accent-border)]"
                          >
                            <img
                              src={artifactUrl(fp)}
                              alt={fp}
                              className="h-32 w-full rounded-lg bg-white object-contain"
                            />
                            <div className="mt-1.5 truncate px-1 font-mono-code text-[11px] text-[var(--ink-muted)]">
                              {fp.split(/[\\/]/).pop()}
                            </div>
                          </button>
                        ))}
                      </div>
                    )}

                    {parsed.answerText && (
                      <div className="mt-2 flex items-center gap-1">
                        <button
                          type="button"
                          data-copy-btn="assistant"
                          title="一键复制整条回答全文"
                          onClick={() => copyMessage(`${item.id}_btm`, parsed.answerText, "回答全文")}
                          className="btn-press inline-flex items-center gap-1 rounded-md px-2 py-0.5 text-[11.5px] text-[var(--ink-muted)] opacity-75 transition-opacity hover:bg-[var(--bg-hover)] hover:text-[var(--ink)] group-hover:opacity-100"
                        >
                          {copiedId === `${item.id}_btm` ? (
                            <Check strokeWidth={1.65} className="h-3.5 w-3.5 text-[var(--ok)]" />
                          ) : (
                            <Copy strokeWidth={1.65} className="h-3.5 w-3.5" />
                          )}
                          <span>{copiedId === `${item.id}_btm` ? "已复制全文" : "复制全文"}</span>
                        </button>
                      </div>
                    )}
                  </div>
                </div>
              );
            })
          )}
        </div>
        </div>

        {/* Floating Back-to-Bottom Pill when reading history during or after streaming */}
        <AnimatePresence>
          {showScrollDown && (
            <motion.button
              id="btnScrollToBottom"
              key="btnScrollToBottom"
              type="button"
              initial={{ opacity: 0, y: 8 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: 8 }}
              transition={IOS_SPRING_SNAPPY}
              onClick={() => {
                stickToBottomRef.current = true;
                setShowScrollDown(false);
                scrollToBottomNow("smooth");
              }}
              className="surface-popover btn-press absolute bottom-3 right-6 z-20 inline-flex items-center gap-1.5 rounded-full px-3 py-1.5 text-[12px] font-medium text-[var(--ink)] hover:border-[var(--accent-border)] hover:text-[var(--accent)]"
            >
              {streaming && (
                <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-[var(--accent)]" />
              )}
              <ArrowDown strokeWidth={1.75} className="h-3.5 w-3.5" />
              <span>{streaming ? "回到最新输出" : "回到底部"}</span>
            </motion.button>
          )}
        </AnimatePresence>
      </div>

      {/* Bottom Matte Composer Dock */}
      <div className="relative shrink-0 border-t border-[var(--border)] bg-[var(--bg-canvas)] px-6 py-3">
        <div className="relative mx-auto w-full max-w-[820px]">
          {/* Slash Autocomplete Popover */}
          <AnimatePresence>
            {slashMatches.length > 0 && (
              <motion.div
                key="slashPopover"
                initial={IOS_POPOVER_INITIAL}
                animate={IOS_POPOVER_ANIMATE}
                exit={IOS_POPOVER_EXIT}
                transition={IOS_SPRING_SNAPPY}
                className="surface-popover absolute bottom-[calc(100%+8px)] left-0 right-0 z-40 origin-bottom overflow-hidden rounded-2xl"
              >
                <div className="flex items-center justify-between border-b border-[var(--border)] bg-[var(--bg-rail)] px-3 py-2 text-[12px] text-[var(--ink-muted)]">
                  <span>命令、本地技能与外接插件（{slashMatches.length}）</span>
                  <span className="flex items-center gap-1">
                    <kbd className="keycap">↑↓</kbd>
                    <kbd className="keycap">Tab</kbd>
                    <kbd className="keycap">Esc</kbd>
                  </span>
                </div>
                <div className="quiet-scroll max-h-[248px] p-2">
                  {slashMatches.map((c, idx) => (
                    <div
                      key={`${c.kind}_${c.name}`}
                      onMouseDown={(e) => {
                        e.preventDefault();
                        onQuickSlashAction(c);
                      }}
                      className={`btn-press flex h-9 cursor-pointer items-center justify-between gap-3 rounded-lg px-2.5 text-[13px] ${
                        idx === slashIdx
                          ? "bg-[var(--accent-soft)] text-[var(--accent)]"
                          : "text-[var(--ink)] hover:bg-[var(--bg-hover)]"
                      }`}
                    >
                      <span className="font-mono-code font-medium">/{c.name}</span>
                      <span className="flex-1 truncate text-[12px] text-[var(--ink-muted)]">
                        {c.description}
                      </span>
                      <span className="shrink-0 font-mono-code text-[11px] text-[var(--ink-muted)]">
                        {c.kind === "skill" ? "技能" : c.kind === "plugin" ? "插件" : "命令"}
                      </span>
                    </div>
                  ))}
                </div>
              </motion.div>
            )}
          </AnimatePresence>

          {/* Two-Pane Model / Thinking Effort / Context Window Picker */}
          <AnimatePresence>
            {pickerOpen && activeEntry && hoverEntry && hoverPref && (
              <motion.div
                ref={pickerRef}
                key="modelPickerPopoverKey"
                id="modelPickerPopover"
                initial={IOS_POPOVER_INITIAL}
                animate={IOS_POPOVER_ANIMATE}
                exit={IOS_POPOVER_EXIT}
                transition={IOS_SPRING_SNAPPY}
                className="absolute bottom-[calc(100%+8px)] left-0 z-40 flex origin-bottom-left items-end gap-2"
              >
                {/* Left Pane: Models (bottom-anchored & strictly isolated from right-pane content changes) */}
                <div
                  id="modelPickerListPane"
                  className="surface-popover flex max-h-[min(380px,calc(100vh-140px))] w-[308px] shrink-0 flex-col overflow-hidden rounded-2xl"
                >
                  <div className="shrink-0 px-3 pb-1.5 pt-3 text-[12px] font-medium text-[var(--ink-muted)]">
                    Model
                  </div>
                  <div className="quiet-scroll min-h-0 flex-1 px-2 pb-2">
                    {modelEntries.map((entry) => {
                      const pref = getEffectivePref(entry, modelPrefs);
                      const effTxt =
                        entry.capabilities.supports_effort === false
                          ? ""
                          : formatEffortShort(pref.effort, entry.capabilities);
                      const metaTxt = [effTxt, formatCtxKM(pref.context_window)]
                        .filter(Boolean)
                        .join(" · ");
                      const isSel = entry.key === activeEntry.key;
                      const isHov = entry.key === hoverEntry.key;
                      const showRealModelId =
                        !entry.isKernel &&
                        entry.displayName.trim().toLowerCase() !== entry.model.trim().toLowerCase();
                      return (
                        <button
                          key={entry.key}
                          type="button"
                          data-model-option={entry.key}
                          onMouseEnter={() => setHoverModelKey(entry.key)}
                          onFocus={() => setHoverModelKey(entry.key)}
                          onClick={() => {
                            onSelectModel(entry.key);
                            setHoverModelKey(entry.key);
                          }}
                          className={`btn-press flex w-full items-center justify-between gap-2 rounded-lg px-2.5 py-2 text-left text-[13px] ${
                            isSel
                              ? "bg-[var(--accent-soft)] text-[var(--ink)]"
                              : isHov
                              ? "bg-[var(--bg-hover)] text-[var(--ink)]"
                              : "text-[var(--ink)] hover:bg-[var(--bg-hover)]"
                          }`}
                        >
                          <div className="min-w-0 flex-1">
                            <div className="flex min-w-0 items-baseline gap-1.5">
                              <span className="truncate font-medium">{entry.displayName}</span>
                              {entry.isKernel && (
                                <span className="shrink-0 rounded border border-[var(--border)] bg-[var(--bg-rail)] px-1 font-mono-code text-[10px] text-[var(--ink-muted)]">
                                  .env
                                </span>
                              )}
                              <span className="shrink-0 font-mono-code text-[12px] text-[var(--ink-muted)]">
                                {metaTxt}
                              </span>
                            </div>
                            {(showRealModelId || entry.protocolWarning) && (
                              <div className="mt-0.5 flex items-center gap-1.5 truncate font-mono-code text-[11px] text-[var(--ink-muted)]">
                                {showRealModelId && <span className="truncate">ID: {entry.model}</span>}
                                {entry.protocolWarning && (
                                  <span
                                    title={entry.protocolWarning}
                                    className="shrink-0 rounded bg-[var(--warn-soft)] px-1.5 text-[10px] text-[var(--warn)]"
                                  >
                                    协议自动兼容
                                  </span>
                                )}
                              </div>
                            )}
                          </div>
                          {isSel ? (
                            <Check strokeWidth={1.75} className="h-4 w-4 shrink-0 text-[var(--accent)]" />
                          ) : (
                            <ChevronRight strokeWidth={1.65} className="h-4 w-4 shrink-0 text-[var(--ink-muted)]" />
                          )}
                        </button>
                      );
                    })}
                  </div>
                  <div className="shrink-0 border-t border-[var(--border)] p-2">
                    <button
                      type="button"
                      onClick={() => {
                        setPickerOpen(false);
                        onSwitchTab("models");
                      }}
                      className="btn-press flex h-8 w-full items-center justify-between rounded-lg px-2.5 text-[12px] text-[var(--ink-secondary)] hover:bg-[var(--bg-hover)] hover:text-[var(--ink)]"
                    >
                      <span className="inline-flex items-center gap-2">
                        <SlidersHorizontal strokeWidth={1.65} className="h-3.5 w-3.5" />
                        <span>管理模型配置与预设</span>
                      </span>
                      <ChevronRight strokeWidth={1.65} className="h-3.5 w-3.5" />
                    </button>
                  </div>
                </div>

                {/* Right Pane: Fixed-height Thinking Effort & Context Window inspector (zero reflow on hover) */}
                <div
                  id="modelPickerConfigPane"
                  className="surface-popover flex h-[min(380px,calc(100vh-140px))] w-[256px] shrink-0 flex-col overflow-hidden rounded-2xl"
                >
                  <div className="quiet-scroll min-h-0 flex-1">
                    <div className="flex items-center justify-between px-3 pb-1.5 pt-3 text-[12px] font-medium text-[var(--ink-muted)]">
                      <span>Thinking effort</span>
                      <span title={hoverEntry.capabilities.doc_note} className="cursor-help">
                        <Info strokeWidth={1.65} className="h-3.5 w-3.5" />
                      </span>
                    </div>
                    <div className="px-2 pb-2">
                      {!hoverEntry.capabilities.supports_effort ||
                      hoverEntry.capabilities.effort_options.length === 0 ? (
                        <div className="px-2.5 py-2 text-[12px] text-[var(--ink-muted)]">
                          该模型采用官方固定思考模式
                        </div>
                      ) : (
                        hoverEntry.capabilities.effort_options.map((opt) => {
                          const active = hoverPref.effort === opt.value;
                          return (
                            <button
                              key={opt.value}
                              type="button"
                              title={opt.desc}
                              onClick={() => {
                                onSelectModel(hoverEntry.key);
                                onSelectEffort(hoverEntry.key, opt.value);
                              }}
                              className={`btn-press flex h-8 w-full items-center justify-between rounded-lg px-2.5 text-left text-[13px] ${
                                active
                                  ? "bg-[var(--accent-soft)] font-medium text-[var(--accent)]"
                                  : "text-[var(--ink)] hover:bg-[var(--bg-hover)]"
                              }`}
                            >
                              <span>{opt.label}</span>
                              {active && <Check strokeWidth={1.75} className="h-4 w-4 text-[var(--accent)]" />}
                            </button>
                          );
                        })
                      )}
                    </div>

                    <div className="flex items-center justify-between border-t border-[var(--border)] px-3 pb-1.5 pt-2.5 text-[12px] font-medium text-[var(--ink-muted)]">
                      <span>Context window</span>
                      <span className="font-mono-code text-[11px] font-normal text-[var(--ink-muted)]">
                        上限 {hoverEntry.capabilities.max_context_label}
                      </span>
                    </div>
                    <div className="flex flex-wrap gap-1.5 px-3 pb-3 pt-1">
                      {hoverEntry.capabilities.context_options.map((c) => {
                        const active = hoverPref.context_window === c.tokens;
                        return (
                          <button
                            key={c.tokens}
                            type="button"
                            onClick={() => {
                              onSelectModel(hoverEntry.key);
                              onSelectContext(hoverEntry.key, c.tokens);
                            }}
                            className={`btn-press rounded-md border px-2 py-1 font-mono-code text-[12px] font-medium ${
                              active
                                ? "border-[var(--accent-border)] bg-[var(--accent-soft)] text-[var(--accent)]"
                                : "border-[var(--border-strong)] bg-[var(--bg-rail)] text-[var(--ink-secondary)] hover:bg-[var(--bg-subtle)] hover:text-[var(--ink)]"
                            }`}
                          >
                            {c.label}
                          </button>
                        );
                      })}
                    </div>
                  </div>
                  <div
                    title={hoverEntry.capabilities.doc_note}
                    className="quiet-scroll max-h-[84px] min-h-[56px] shrink-0 border-t border-[var(--border)] bg-[var(--bg-rail)] px-3 py-2 text-[11px] leading-relaxed text-[var(--ink-muted)]"
                  >
                    {hoverEntry.capabilities.doc_note}
                  </div>
                </div>
              </motion.div>
            )}
          </AnimatePresence>

          {/* Running / Recent Background Training & Long Script Jobs */}
          <BackgroundJobsBar
            jobs={backgroundJobs}
            onCancelJob={onCancelBackgroundJob}
            onDismissJob={onDismissBackgroundJob}
            onOpenFileLink={onOpenFileLink}
          />

          {/* Live Running Task Checklist (Max 4-item sliding window) */}
          <TaskChecklistCard
            steps={taskSteps}
            streaming={streaming}
            activeAgent={liveActiveAgent}
            onDismiss={onDismissTaskSteps}
          />

          {/* Send-After Queued Follow-ups */}
          <QueuedMessagesBar
            items={queuedMessages}
            streaming={streaming}
            onInsertNow={onInsertQueuedNow}
            onEditSave={onEditQueued}
            onCancelItem={onCancelQueued}
          />

          {/* Matte Instrument Composer */}
          <div
            onDragEnter={(e) => {
              if (!e.dataTransfer?.types?.includes("Files")) return;
              e.preventDefault();
              dragDepthRef.current += 1;
              setIsDragOver(true);
            }}
            onDragOver={(e) => {
              if (!e.dataTransfer?.types?.includes("Files")) return;
              e.preventDefault();
              e.dataTransfer.dropEffect = "copy";
            }}
            onDragLeave={(e) => {
              if (!e.dataTransfer?.types?.includes("Files")) return;
              e.preventDefault();
              dragDepthRef.current = Math.max(0, dragDepthRef.current - 1);
              if (dragDepthRef.current === 0) setIsDragOver(false);
            }}
            onDrop={(e) => {
              dragDepthRef.current = 0;
              setIsDragOver(false);
              const dropped = e.dataTransfer?.files;
              if (!dropped || dropped.length === 0) return;
              e.preventDefault();
              onUploadFiles(dropped);
            }}
            className={`composer-shell @container/composer relative rounded-2xl p-3 transition-all ${
              isDragOver
                ? "ring-2 ring-[var(--accent)] ring-offset-1 ring-offset-[var(--bg-canvas)]"
                : ""
            }`}
          >
            {isDragOver && (
              <div className="pointer-events-none absolute inset-0 z-30 flex items-center justify-center rounded-2xl border-2 border-dashed border-[var(--accent)] bg-[var(--accent-soft)]/85 backdrop-blur-[2px]">
                <div className="inline-flex items-center gap-2 rounded-xl border border-[var(--accent-border)] bg-[var(--bg-canvas)]/95 px-4 py-2 text-[13px] font-medium text-[var(--accent)] shadow-sm">
                  <FileUp strokeWidth={1.8} className="h-4 w-4" />
                  <span>松开即可上传文档或图片（PDF / Word / Excel / TeX / 截图）</span>
                </div>
              </div>
            )}
            {/* Top draggable resize handle for composer height */}
            <div
              id="composerResizeHandle"
              title="上下拖动调整输入框高度（双击恢复默认）"
              onMouseDown={(e) => {
                e.preventDefault();
                composerDragRef.current = { y: e.clientY, h: composerHeight };
                setResizingComposer(true);
              }}
              onDoubleClick={() => setComposerHeight(72)}
              className="group/grip absolute -top-1.5 left-4 right-4 z-20 flex h-3 cursor-ns-resize items-center justify-center"
            >
              <span
                className={`h-1 w-10 rounded-full transition-colors ${
                  resizingComposer
                    ? "bg-[var(--accent)]"
                    : "bg-[var(--border-strong)] opacity-60 group-hover/grip:bg-[var(--accent)] group-hover/grip:opacity-100"
                }`}
              />
            </div>
            {resizingComposer && <div className="fixed inset-0 z-50 cursor-ns-resize" />}
            {(executionMode !== "standard" || enabledMcps.length > 0 || targetAgent !== "auto") && (
              <div className="mb-2 flex flex-wrap items-center gap-1.5 px-1">
                {targetAgent !== "auto" && (() => {
                  const chosenId = resolveAgentIdentity(targetAgent);
                  return (
                    <span
                      data-active-target-agent={targetAgent}
                      className="inline-flex max-w-full items-center gap-1.5 rounded-md border border-[var(--accent-border)] bg-[var(--accent-soft)] px-2 py-0.5 text-[12px] font-medium text-[var(--accent)]"
                    >
                      <AgentAvatar identity={chosenId} size={15} />
                      <span className="min-w-0 truncate">
                        {targetAgent} · {chosenId.zhRole}
                      </span>
                      <button
                        type="button"
                        title="恢复由 Coordinator 自动调度"
                        onClick={() => onSelectTargetAgent("auto")}
                        className="shrink-0 rounded p-0.5 hover:bg-[var(--accent-soft-2)]"
                      >
                        <X strokeWidth={1.65} className="h-3 w-3" />
                      </button>
                    </span>
                  );
                })()}
                {executionMode === "plan" && (
                  <span className="inline-flex items-center gap-1.5 rounded-md border border-[var(--accent-border)] bg-[var(--accent-soft)] px-2 py-0.5 text-[12px] font-medium text-[var(--accent)]">
                    <ClipboardList strokeWidth={1.65} className="h-3.5 w-3.5" />
                    <span>计划模式 · 只读规划</span>
                    <button
                      type="button"
                      title="退出计划模式"
                      onClick={() => onSelectExecutionMode("standard")}
                      className="rounded p-0.5 hover:bg-[var(--accent-soft-2)]"
                    >
                      <X strokeWidth={1.65} className="h-3 w-3" />
                    </button>
                  </span>
                )}
                {executionMode === "goal" && (
                  <span className="inline-flex items-center gap-1.5 rounded-md border border-[var(--accent-border)] bg-[var(--accent-soft)] px-2 py-0.5 text-[12px] font-medium text-[var(--accent)]">
                    <Target strokeWidth={1.65} className="h-3.5 w-3.5" />
                    <span>目标模式 · 闭环达成</span>
                    <button
                      type="button"
                      title="退出目标模式"
                      onClick={() => onSelectExecutionMode("standard")}
                      className="rounded p-0.5 hover:bg-[var(--accent-soft-2)]"
                    >
                      <X strokeWidth={1.65} className="h-3 w-3" />
                    </button>
                  </span>
                )}
                {enabledMcps.includes("academic_mcp") && (
                  <span className="inline-flex items-center gap-1.5 rounded-md border border-[var(--border-strong)] bg-[var(--bg-rail)] px-2 py-0.5 text-[12px] font-medium text-[var(--ink-secondary)]">
                    <span className="h-1.5 w-1.5 rounded-full bg-[var(--accent)]" />
                    <span>Academic MCP</span>
                    <button
                      type="button"
                      title="关闭 Academic MCP 多源外部检索"
                      onClick={() => onToggleMcp("academic_mcp")}
                      className="rounded p-0.5 text-[var(--ink-muted)] hover:bg-[var(--bg-hover)] hover:text-[var(--ink)]"
                    >
                      <X strokeWidth={1.65} className="h-3 w-3" />
                    </button>
                  </span>
                )}
                {enabledMcps.includes("elsevier_research") && (
                  <span className="inline-flex items-center gap-1.5 rounded-md border border-[var(--border-strong)] bg-[var(--bg-rail)] px-2 py-0.5 text-[12px] font-medium text-[var(--ink-secondary)]">
                    <span className="h-1.5 w-1.5 rounded-full bg-[var(--accent)]" />
                    <span>Elsevier</span>
                    <button
                      type="button"
                      title="关闭 Elsevier ScienceDirect 外部检索"
                      onClick={() => onToggleMcp("elsevier_research")}
                      className="rounded p-0.5 text-[var(--ink-muted)] hover:bg-[var(--bg-hover)] hover:text-[var(--ink)]"
                    >
                      <X strokeWidth={1.65} className="h-3 w-3" />
                    </button>
                  </span>
                )}
                {enabledMcps.includes("arxiv_research") && (
                  <span className="inline-flex items-center gap-1.5 rounded-md border border-[var(--border-strong)] bg-[var(--bg-rail)] px-2 py-0.5 text-[12px] font-medium text-[var(--ink-secondary)]">
                    <span className="h-1.5 w-1.5 rounded-full bg-[var(--accent)]" />
                    <span>arXiv MCP</span>
                    <button
                      type="button"
                      title="关闭 arXiv MCP 外部检索"
                      onClick={() => onToggleMcp("arxiv_research")}
                      className="rounded p-0.5 text-[var(--ink-muted)] hover:bg-[var(--bg-hover)] hover:text-[var(--ink)]"
                    >
                      <X strokeWidth={1.65} className="h-3 w-3" />
                    </button>
                  </span>
                )}
                {enabledMcps.includes("lacuna_research") && (
                  <span className="inline-flex items-center gap-1.5 rounded-md border border-[var(--border-strong)] bg-[var(--bg-rail)] px-2 py-0.5 text-[12px] font-medium text-[var(--ink-secondary)]">
                    <span className="h-1.5 w-1.5 rounded-full bg-[var(--accent)]" />
                    <span>Lacuna MCP</span>
                    <button
                      type="button"
                      title="关闭 Lacuna MCP 外部检索"
                      onClick={() => onToggleMcp("lacuna_research")}
                      className="rounded p-0.5 text-[var(--ink-muted)] hover:bg-[var(--bg-hover)] hover:text-[var(--ink)]"
                    >
                      <X strokeWidth={1.65} className="h-3 w-3" />
                    </button>
                  </span>
                )}
              </div>
            )}

            {(pendingImages.length > 0 || pendingFiles.length > 0 || uploadingFiles) && (
              <div className="mb-2 flex flex-wrap items-center gap-2 px-1">
                {pendingImages.map((img, i) => (
                  <div
                    key={img.image_id}
                    className="relative rounded-lg border border-[var(--border)] bg-[var(--bg-rail)] p-1"
                  >
                    <img
                      src={img.url}
                      alt={img.filename}
                      className="h-14 w-18 rounded object-cover"
                    />
                    <button
                      type="button"
                      onClick={() => onRemoveImage(i)}
                      className="absolute -right-1.5 -top-1.5 flex h-5 w-5 items-center justify-center rounded-full bg-[var(--danger)] text-white"
                    >
                      <X strokeWidth={1.75} className="h-3 w-3" />
                    </button>
                  </div>
                ))}
                {pendingFiles.map((f, i) => {
                  const visual = getDocVisualMeta(f.ext);
                  const DocIcon = visual.Icon;
                  return (
                    <div
                      key={f.file_id}
                      data-pending-file={f.file_id}
                      className="relative flex max-w-[236px] items-center gap-2 rounded-xl border border-[var(--border-strong)] bg-[var(--bg-rail)] px-2.5 py-1.5 pr-6"
                    >
                      <span
                        className={`inline-flex h-7 w-7 shrink-0 items-center justify-center rounded-lg border ${visual.badgeCls}`}
                      >
                        <DocIcon strokeWidth={1.7} className="h-3.5 w-3.5" />
                      </span>
                      <span className="min-w-0 flex-1">
                        <span
                          title={f.filename}
                          className="block truncate text-[12px] font-medium text-[var(--ink)]"
                        >
                          {f.filename}
                        </span>
                        <span className="block truncate font-mono-code text-[10.5px] text-[var(--ink-muted)]">
                          {visual.tag} · {formatFileSubtitle(f)}
                        </span>
                      </span>
                      <button
                        type="button"
                        title="移除此附件"
                        onClick={() => onRemoveFile(i)}
                        className="absolute right-1.5 top-1.5 flex h-4 w-4 items-center justify-center rounded-full text-[var(--ink-muted)] hover:bg-[var(--danger-soft)] hover:text-[var(--danger)]"
                      >
                        <X strokeWidth={1.85} className="h-3 w-3" />
                      </button>
                    </div>
                  );
                })}
                {uploadingFiles && (
                  <div className="inline-flex items-center gap-1.5 rounded-xl border border-[var(--accent-border)] bg-[var(--accent-soft)] px-2.5 py-1.5 text-[12px] text-[var(--accent)]">
                    <span className="h-2 w-2 animate-pulse rounded-full bg-[var(--accent)]" />
                    <span>正在解析上传文档...</span>
                  </div>
                )}
              </div>
            )}

            <input
              ref={fileInputRef}
              type="file"
              accept="image/*"
              multiple
              className="hidden"
              onChange={(e) => {
                if (e.target.files?.length) onUploadImages(e.target.files);
                e.target.value = "";
              }}
            />

            <input
              ref={docInputRef}
              id="composerDocFileInput"
              type="file"
              accept=".pdf,.docx,.xlsx,.csv,.tsv,.pptx,.md,.markdown,.tex,.bib,.txt,.json,.yaml,.yml,.py,.m,.r,.log,.xml,.html,.htm,.toml,.ini,.cfg,.cls,.sty"
              multiple
              className="hidden"
              onChange={(e) => {
                if (e.target.files?.length) onUploadFiles(e.target.files);
                e.target.value = "";
              }}
            />

            <textarea
              ref={inputRef}
              rows={2}
              value={promptText}
              onChange={(e) => onPromptTextChange(e.target.value)}
              onKeyDown={(e) => {
                if (slashMatches.length > 0) {
                  if (e.key === "ArrowDown") {
                    e.preventDefault();
                    setSlashIdx((i) => (i + 1) % slashMatches.length);
                    return;
                  }
                  if (e.key === "ArrowUp") {
                    e.preventDefault();
                    setSlashIdx((i) => (i - 1 + slashMatches.length) % slashMatches.length);
                    return;
                  }
                  if (e.key === "Tab" || (e.key === "Enter" && !e.shiftKey)) {
                    e.preventDefault();
                    onQuickSlashAction(slashMatches[slashIdx]);
                    return;
                  }
                  if (e.key === "Escape") {
                    e.preventDefault();
                    setSlashDismissed(true);
                    return;
                  }
                }
                if (e.key === "Enter" && !e.shiftKey) {
                  e.preventDefault();
                  if (streaming) onQueueMessage();
                  else onSend();
                }
              }}
              onPaste={(e) => {
                const items = e.clipboardData?.items;
                if (!items) return;
                const pastedImgs: File[] = [];
                const pastedDocs: File[] = [];
                for (const it of Array.from(items)) {
                  if (it.kind !== "file") continue;
                  const f = it.getAsFile();
                  if (!f) continue;
                  if (it.type.startsWith("image/")) pastedImgs.push(f);
                  else pastedDocs.push(f);
                }
                if (pastedImgs.length || pastedDocs.length) {
                  e.preventDefault();
                  if (pastedImgs.length) onUploadImages(pastedImgs);
                  if (pastedDocs.length) onUploadFiles(pastedDocs);
                }
              }}
              placeholder={
                streaming
                  ? "运行中：回车加入队列，点「立即插入」并入当前轮"
                  : executionMode === "plan"
                    ? "计划模式：先只读调研并输出方案，确认后再执行"
                    : executionMode === "goal"
                      ? "目标模式：持续迭代直至通过确定性校验"
                      : runMode === "solve"
                        ? "输入五阶段求解问题，或键入 /solve"
                        : "输入科研任务，键入 / 调用命令与技能，或拖入 PDF/Word 与粘贴截图"
              }
              style={{ height: `${composerHeight}px` }}
              className="quiet-scroll w-full resize-none border-none bg-transparent px-2 py-1 text-[length:var(--font-size-prose,14px)] text-[var(--ink)] outline-none placeholder:text-[var(--ink-muted)]"
            />

            <div className="mt-2 flex items-center justify-between gap-1.5 border-t border-[var(--border)] pt-2 @min-[480px]/composer:gap-2">
              <div className="flex min-w-0 flex-1 items-center gap-1">
                <div className="relative shrink-0">
                  <button
                    ref={contextTriggerRef}
                    id="composerAddContextTrigger"
                    type="button"
                    title="添加上下文、外部 MCP 开关或切换执行模式"
                    onClick={() => {
                      setPickerOpen(false);
                      setContextMenuOpen((o) => !o);
                    }}
                    className={`btn-press relative inline-flex h-8 w-8 items-center justify-center rounded-lg transition-colors ${
                      contextMenuOpen || activeAddonsCount > 0
                        ? "bg-[var(--accent-soft)] text-[var(--accent)] ring-1 ring-[var(--accent-border)]"
                        : "text-[var(--ink-secondary)] hover:bg-[var(--bg-hover)] hover:text-[var(--ink)]"
                    }`}
                  >
                    <Plus
                      strokeWidth={1.65}
                      className={`h-4 w-4 transition-transform duration-150 ${
                        contextMenuOpen ? "rotate-45" : ""
                      }`}
                    />
                    {activeAddonsCount > 0 && (
                      <span className="absolute -right-1 -top-1 flex h-4 min-w-[16px] items-center justify-center rounded bg-[var(--accent)] px-1 font-mono-code text-[10px] font-medium text-white">
                        {activeAddonsCount}
                      </span>
                    )}
                  </button>

                  <AnimatePresence>
                    {contextMenuOpen && (
                      <motion.div
                        ref={contextMenuRef}
                        id="composerAddContextPopover"
                        initial={IOS_POPOVER_INITIAL}
                        animate={IOS_POPOVER_ANIMATE}
                        exit={IOS_POPOVER_EXIT}
                        transition={IOS_SPRING_SNAPPY}
                        className="surface-popover quiet-scroll absolute bottom-full left-0 z-40 mb-2 max-h-[76vh] w-[min(320px,calc(100vw-24px))] origin-bottom-left overflow-y-auto rounded-2xl p-2"
                      >
                        {/* Section 1: Context Actions */}
                        <div className="px-2.5 pb-1 pt-1 text-[12px] font-medium text-[var(--ink-muted)]">
                          上下文
                        </div>
                        <div className="space-y-0.5">
                          <button
                            id="btnUploadDocFile"
                            type="button"
                            onClick={() => {
                              setContextMenuOpen(false);
                              docInputRef.current?.click();
                            }}
                            className="btn-press flex h-9 w-full items-center justify-between rounded-lg px-2.5 text-left text-[13px] text-[var(--ink)] hover:bg-[var(--bg-hover)]"
                          >
                            <span className="inline-flex items-center gap-2">
                              <FileUp strokeWidth={1.65} className="h-4 w-4 text-[var(--ink-muted)]" />
                              <span>上传文档或文件</span>
                            </span>
                            <span className="font-mono-code text-[11px] text-[var(--ink-muted)]">
                              PDF / Word / 表格
                            </span>
                          </button>

                          <button
                            type="button"
                            onClick={() => {
                              setContextMenuOpen(false);
                              fileInputRef.current?.click();
                            }}
                            className="btn-press flex h-9 w-full items-center justify-between rounded-lg px-2.5 text-left text-[13px] text-[var(--ink)] hover:bg-[var(--bg-hover)]"
                          >
                            <span className="inline-flex items-center gap-2">
                              <Paperclip strokeWidth={1.65} className="h-4 w-4 text-[var(--ink-muted)]" />
                              <span>上传图片或截图</span>
                            </span>
                            <kbd className="keycap">Ctrl+V</kbd>
                          </button>

                          <button
                            type="button"
                            onClick={() => {
                              setContextMenuOpen(false);
                              onOpenWorkspaceModal();
                            }}
                            className="btn-press flex h-9 w-full items-center justify-between rounded-lg px-2.5 text-left text-[13px] text-[var(--ink)] hover:bg-[var(--bg-hover)]"
                          >
                            <span className="inline-flex items-center gap-2">
                              <Folder strokeWidth={1.65} className="h-4 w-4 text-[var(--ink-muted)]" />
                              <span>挂载项目目录</span>
                            </span>
                            <span className="max-w-[96px] truncate font-mono-code text-[11px] text-[var(--ink-muted)]">
                              {activeWorkspaceName || "切换"}
                            </span>
                          </button>

                          <button
                            type="button"
                            onClick={() => {
                              setContextMenuOpen(false);
                              onSwitchTab("browser");
                            }}
                            className="btn-press flex h-9 w-full items-center justify-between rounded-lg px-2.5 text-left text-[13px] text-[var(--ink)] hover:bg-[var(--bg-hover)]"
                          >
                            <span className="inline-flex items-center gap-2">
                              <Globe strokeWidth={1.65} className="h-4 w-4 text-[var(--ink-muted)]" />
                              <span>内置浏览器</span>
                            </span>
                            <ChevronRight strokeWidth={1.65} className="h-4 w-4 text-[var(--ink-muted)]" />
                          </button>
                        </div>

                        {/* Section 2: External Retrieval MCPs */}
                        <div className="my-2 border-t border-[var(--border)]" />
                        <div className="flex items-center justify-between px-2.5 pb-1 text-[12px] font-medium text-[var(--ink-muted)]">
                          <span>外部科研检索 (API / MCP)</span>
                          <span className="text-[11px] font-normal text-[var(--ink-muted)]">
                            未选仅查本地库
                          </span>
                        </div>
                        <div className="space-y-0.5">
                          {(
                            [
                              {
                                id: "academic_mcp",
                                label: "Academic MCP",
                                desc: "18 学术库聚合检索与下载（CrossRef/Semantic/IEEE/Springer 等）",
                                Icon: BookOpen,
                              },
                              {
                                id: "elsevier_research",
                                label: "Elsevier ScienceDirect",
                                desc: "校园网官方检索与全文 XML 入库",
                                Icon: Globe,
                              },
                              {
                                id: "arxiv_research",
                                label: "arXiv MCP",
                                desc: "最新预印本与公式检索",
                                Icon: BookOpen,
                              },
                              {
                                id: "lacuna_research",
                                label: "Lacuna MCP",
                                desc: "227 万+ 论文知识图谱",
                                Icon: Database,
                              },
                            ] as const
                          ).map(({ id, label, desc, Icon }) => {
                            const checked = enabledMcps.includes(id);
                            const st = mcpStatusMap[id];
                            const online = Boolean(st?.connected);
                            return (
                              <button
                                key={id}
                                type="button"
                                data-mcp-toggle={id}
                                onClick={() => onToggleMcp(id)}
                                className={`btn-press flex w-full items-center justify-between rounded-lg px-2.5 py-2 text-left transition-colors ${
                                  checked
                                    ? "bg-[var(--accent-soft)] text-[var(--accent)]"
                                    : "text-[var(--ink)] hover:bg-[var(--bg-hover)]"
                                }`}
                              >
                                <span className="flex min-w-0 items-center gap-2">
                                  <Icon
                                    strokeWidth={1.65}
                                    className={`h-4 w-4 shrink-0 ${
                                      checked ? "text-[var(--accent)]" : "text-[var(--ink-muted)]"
                                    }`}
                                  />
                                  <span className="min-w-0">
                                    <span className="block truncate text-[13px] font-medium leading-tight">
                                      {label}
                                    </span>
                                    <span className="block truncate text-[11px] text-[var(--ink-muted)]">
                                      {desc}
                                    </span>
                                  </span>
                                </span>
                                <span className="flex shrink-0 items-center gap-2 pl-2">
                                  <span
                                    className={`inline-flex items-center gap-1 text-[11px] ${
                                      online ? "text-[var(--ok)]" : "text-[var(--ink-muted)]"
                                    }`}
                                  >
                                    <span
                                      className={`h-1.5 w-1.5 rounded-full ${
                                        online ? "bg-[var(--ok)]" : "bg-[var(--border-strong)]"
                                      }`}
                                    />
                                    {online ? "在线" : "待连"}
                                  </span>
                                  <span
                                    className={`flex h-4 w-4 items-center justify-center rounded border ${
                                      checked
                                        ? "border-[var(--accent)] bg-[var(--accent)] text-white"
                                        : "border-[var(--border-strong)] bg-[var(--bg-canvas)]"
                                    }`}
                                  >
                                    {checked && <Check strokeWidth={2} className="h-3 w-3" />}
                                  </span>
                                </span>
                              </button>
                            );
                          })}
                        </div>

                        {/* Section 3: Execution Modes (Plan / Goal) */}
                        <div className="my-2 border-t border-[var(--border)]" />
                        <div className="px-2.5 pb-1 text-[12px] font-medium text-[var(--ink-muted)]">
                          执行模式
                        </div>
                        <div className="space-y-0.5">
                          <button
                            type="button"
                            data-exec-mode="plan"
                            onClick={() =>
                              onSelectExecutionMode(executionMode === "plan" ? "standard" : "plan")
                            }
                            className={`btn-press flex w-full items-center justify-between rounded-lg px-2.5 py-2 text-left transition-colors ${
                              executionMode === "plan"
                                ? "bg-[var(--accent-soft)] text-[var(--accent)]"
                                : "text-[var(--ink)] hover:bg-[var(--bg-hover)]"
                            }`}
                          >
                            <span className="flex min-w-0 items-center gap-2">
                              <ClipboardList
                                strokeWidth={1.65}
                                className={`h-4 w-4 shrink-0 ${
                                  executionMode === "plan"
                                    ? "text-[var(--accent)]"
                                    : "text-[var(--ink-muted)]"
                                }`}
                              />
                              <span className="min-w-0">
                                <span className="block text-[13px] font-medium leading-tight">
                                  计划模式
                                </span>
                                <span className="block truncate text-[11px] text-[var(--ink-muted)]">
                                  先只读调研并输出方案，确认后再动手
                                </span>
                              </span>
                            </span>
                            <span
                              className={`flex h-4 w-4 shrink-0 items-center justify-center rounded border ${
                                executionMode === "plan"
                                  ? "border-[var(--accent)] bg-[var(--accent)] text-white"
                                  : "border-[var(--border-strong)] bg-[var(--bg-canvas)]"
                              }`}
                            >
                              {executionMode === "plan" && <Check strokeWidth={2} className="h-3 w-3" />}
                            </span>
                          </button>

                          <button
                            type="button"
                            data-exec-mode="goal"
                            onClick={() =>
                              onSelectExecutionMode(executionMode === "goal" ? "standard" : "goal")
                            }
                            className={`btn-press flex w-full items-center justify-between rounded-lg px-2.5 py-2 text-left transition-colors ${
                              executionMode === "goal"
                                ? "bg-[var(--accent-soft)] text-[var(--accent)]"
                                : "text-[var(--ink)] hover:bg-[var(--bg-hover)]"
                            }`}
                          >
                            <span className="flex min-w-0 items-center gap-2">
                              <Target
                                strokeWidth={1.65}
                                className={`h-4 w-4 shrink-0 ${
                                  executionMode === "goal"
                                    ? "text-[var(--accent)]"
                                    : "text-[var(--ink-muted)]"
                                }`}
                              />
                              <span className="min-w-0">
                                <span className="block text-[13px] font-medium leading-tight">
                                  目标模式
                                </span>
                                <span className="block truncate text-[11px] text-[var(--ink-muted)]">
                                  持续推进并通过确定性校验后交付
                                </span>
                              </span>
                            </span>
                            <span
                              className={`flex h-4 w-4 shrink-0 items-center justify-center rounded border ${
                                executionMode === "goal"
                                  ? "border-[var(--accent)] bg-[var(--accent)] text-white"
                                  : "border-[var(--border-strong)] bg-[var(--bg-canvas)]"
                              }`}
                            >
                              {executionMode === "goal" && <Check strokeWidth={2} className="h-3 w-3" />}
                            </span>
                          </button>
                        </div>

                        {/* Section 4: Specialist Sub-Agent Selector */}
                        <div className="my-2 border-t border-[var(--border)]" />
                        <div className="flex items-center justify-between px-2.5 pb-1 text-[12px] font-medium text-[var(--ink-muted)]">
                          <span>执行专员</span>
                          {targetAgent !== "auto" ? (
                            <button
                              type="button"
                              onClick={() => onSelectTargetAgent("auto")}
                              className="text-[11px] font-normal text-[var(--accent)] hover:underline"
                            >
                              恢复自动调度
                            </button>
                          ) : (
                            <span className="text-[11px] font-normal text-[var(--ink-muted)]">
                              默认总控自动分配
                            </span>
                          )}
                        </div>
                        <div className="space-y-1">
                          <button
                            type="button"
                            data-target-agent="auto"
                            onClick={() => onSelectTargetAgent("auto")}
                            className={`btn-press flex w-full items-center justify-between rounded-lg px-2.5 py-1.5 text-left transition-colors ${
                              targetAgent === "auto"
                                ? "bg-[var(--accent-soft)] text-[var(--accent)]"
                                : "text-[var(--ink)] hover:bg-[var(--bg-hover)]"
                            }`}
                          >
                            <span className="flex min-w-0 items-center gap-2">
                              <AgentAvatar identity={resolveAgentIdentity("Coordinator")} size={18} />
                              <span className="min-w-0">
                                <span className="block truncate text-[12.5px] font-medium leading-tight">
                                  自动调度（Coordinator 判断）
                                </span>
                              </span>
                            </span>
                            <span
                              className={`flex h-4 w-4 shrink-0 items-center justify-center rounded border ${
                                targetAgent === "auto"
                                  ? "border-[var(--accent)] bg-[var(--accent)] text-white"
                                  : "border-[var(--border-strong)] bg-[var(--bg-canvas)]"
                              }`}
                            >
                              {targetAgent === "auto" && <Check strokeWidth={2} className="h-3 w-3" />}
                            </span>
                          </button>

                          <div className="grid grid-cols-2 gap-1 pt-0.5">
                            {SUBAGENT_CHOICES.map(({ id, label, zhRole }) => {
                              const selected = targetAgent === id;
                              const ident = resolveAgentIdentity(id);
                              return (
                                <button
                                  key={id}
                                  type="button"
                                  data-target-agent={id}
                                  onClick={() => onSelectTargetAgent(selected ? "auto" : id)}
                                  className={`btn-press flex items-center justify-between gap-1.5 rounded-lg border px-2 py-1.5 text-left transition-colors ${
                                    selected
                                      ? "border-[var(--accent-border)] bg-[var(--accent-soft)] text-[var(--accent)]"
                                      : "border-transparent bg-[var(--bg-rail)]/60 text-[var(--ink)] hover:border-[var(--border)] hover:bg-[var(--bg-hover)]"
                                  }`}
                                >
                                  <span className="flex min-w-0 items-center gap-1.5">
                                    <AgentAvatar identity={ident} size={18} />
                                    <span className="min-w-0">
                                      <span className="block truncate text-[12px] font-medium leading-tight">
                                        {label}
                                      </span>
                                      <span className="block truncate text-[10.5px] text-[var(--ink-muted)]">
                                        {zhRole}
                                      </span>
                                    </span>
                                  </span>
                                  {selected && (
                                    <Check strokeWidth={2.2} className="h-3.5 w-3.5 shrink-0 text-[var(--accent)]" />
                                  )}
                                </button>
                              );
                            })}
                          </div>
                        </div>

                        {/* Footer Scope Summary */}
                        <div className="mt-2 rounded-lg bg-[var(--bg-rail)] px-2.5 py-1.5 text-[11px] text-[var(--ink-muted)]">
                          <div className="truncate">
                            {targetAgent === "auto"
                              ? "当前调度：Coordinator 自动分配"
                              : `当前调度：用户指定 ${targetAgent} 直接接管`}
                          </div>
                          <div
                            title={
                              enabledMcps.length === 0
                                ? "当前检索策略：仅检索本地科研文献库"
                                : `当前检索策略：本地库 + ${enabledMcps
                                    .map((m) =>
                                      m === "academic_mcp"
                                        ? "Academic MCP"
                                        : m === "elsevier_research"
                                          ? "Elsevier"
                                          : m === "arxiv_research"
                                            ? "arXiv"
                                            : m === "lacuna_research"
                                              ? "Lacuna"
                                              : m
                                    )
                                    .join(" + ")}`
                            }
                            className="mt-0.5 truncate"
                          >
                            {enabledMcps.length === 0
                              ? "当前检索策略：仅检索本地科研文献库"
                              : `当前检索策略：本地库 + ${enabledMcps
                                  .map((m) =>
                                    m === "academic_mcp"
                                      ? "Academic MCP"
                                      : m === "elsevier_research"
                                        ? "Elsevier"
                                        : m === "arxiv_research"
                                          ? "arXiv"
                                          : m === "lacuna_research"
                                            ? "Lacuna"
                                            : m
                                  )
                                  .join(" + ")}`}
                          </div>
                        </div>
                      </motion.div>
                    )}
                  </AnimatePresence>
                </div>

                {activeEntry && activePref && (
                  <button
                    ref={triggerRef}
                    id="composerModelTrigger"
                    type="button"
                    title={`实际调用模型：${activeEntry.model} · ${formatEffortShort(
                      activePref.effort,
                      activeEntry.capabilities
                    )} · ${formatCtxKM(activePref.context_window)}（${
                      activeEntry.isKernel ? ".env 内核底座" : activeEntry.protocol || "chat_completions"
                    }）`}
                    onClick={() => {
                      setContextMenuOpen(false);
                      setHoverModelKey(activeEntry.key);
                      setPickerOpen((o) => !o);
                    }}
                    className={`btn-press inline-flex h-8 min-w-0 max-w-full items-center gap-1 overflow-hidden whitespace-nowrap rounded-lg px-2 text-[13px] @min-[480px]/composer:gap-1.5 @min-[480px]/composer:px-2.5 @min-[560px]/composer:max-w-[420px] ${
                      pickerOpen
                        ? "bg-[var(--accent-soft)] text-[var(--accent)] ring-1 ring-[var(--accent-border)]"
                        : "text-[var(--ink)] hover:bg-[var(--bg-hover)]"
                    }`}
                  >
                    <Cpu strokeWidth={1.65} className="h-4 w-4 shrink-0 text-[var(--ink-muted)]" />
                    <span className="min-w-0 truncate font-medium">{activeEntry.displayName}</span>
                    {!activeEntry.isKernel &&
                      activeEntry.displayName.trim().toLowerCase() !==
                        activeEntry.model.trim().toLowerCase() &&
                      !activeEntry.displayName
                        .toLowerCase()
                        .includes(activeEntry.model.trim().toLowerCase()) && (
                        <span className="hidden shrink-0 rounded bg-[var(--bg-subtle)] px-1.5 py-0.5 font-mono-code text-[11px] text-[var(--ink-muted)] @min-[620px]/composer:inline-block">
                          {activeEntry.model}
                        </span>
                      )}
                    <span className="hidden shrink-0 items-center gap-1 text-[12px] text-[var(--ink-muted)] @min-[520px]/composer:inline-flex">
                      <span>{formatEffortShort(activePref.effort, activeEntry.capabilities)}</span>
                      <span>·</span>
                      <span className="font-mono-code">{formatCtxKM(activePref.context_window)}</span>
                    </span>
                    <ChevronDown strokeWidth={1.65} className="h-3.5 w-3.5 shrink-0 text-[var(--ink-muted)]" />
                  </button>
                )}

                <span className="mx-0.5 hidden h-4 w-[1px] shrink-0 bg-[var(--border)] @min-[440px]/composer:inline-block @min-[480px]/composer:mx-1" />

                <LocalPermissionsPicker
                  effectiveMode={effectivePermissionMode}
                  defaultMode={defaultPermissionMode}
                  source={permissionSource}
                  workspaceName={activeWorkspaceName}
                  placement="up"
                  align="left"
                  variant="composer"
                  triggerId="composerPermissionTrigger"
                  popoverId="localPermissionsPopover"
                  onSelectWorkspaceMode={onSelectWorkspacePermission}
                  onSetGlobalDefault={onSetGlobalDefaultPermission}
                  onResetToSettings={onResetWorkspacePermission}
                />
              </div>

              {streaming ? (
                <div className="flex shrink-0 items-center gap-1.5">
                  <button
                    id="btnSendAfter"
                    type="button"
                    disabled={!promptText.trim() && pendingImages.length === 0 && pendingFiles.length === 0}
                    title="加入待本轮后发送队列，可随时立即插入、编辑或取消"
                    onClick={onQueueMessage}
                    className="btn-press inline-flex h-8 shrink-0 items-center gap-1.5 whitespace-nowrap rounded-lg border border-[var(--accent-border)] bg-[var(--accent-soft)] px-2 text-[12px] font-medium text-[var(--accent)] hover:bg-[var(--accent-soft-2)] disabled:opacity-40 @min-[460px]/composer:px-3"
                  >
                    <Clock strokeWidth={1.65} className="h-3.5 w-3.5 shrink-0" />
                    <span className="hidden @min-[460px]/composer:inline">待后发送</span>
                  </button>
                  <button
                    id="btnCancelRun"
                    type="button"
                    title="停止当前执行过程"
                    onClick={onCancel}
                    className="btn-press inline-flex h-8 shrink-0 items-center gap-1.5 whitespace-nowrap rounded-lg border border-[var(--danger)]/35 bg-[var(--danger-soft)] px-2 text-[12px] font-medium text-[var(--danger)] hover:bg-[var(--danger)]/15 @min-[400px]/composer:px-3"
                  >
                    <Square strokeWidth={1.65} className="h-3 w-3 shrink-0 fill-current" />
                    <span className="hidden @min-[400px]/composer:inline">停止</span>
                  </button>
                </div>
              ) : (
                <button
                  type="button"
                  title="发送消息 (Enter)"
                  disabled={!promptText.trim() && pendingImages.length === 0 && pendingFiles.length === 0}
                  onClick={() => onSend()}
                  className="btn-primary inline-flex h-8 shrink-0 items-center gap-1.5 whitespace-nowrap rounded-lg px-2.5 text-[13px] font-medium disabled:opacity-40 @min-[380px]/composer:px-3.5"
                >
                  <span className="hidden @min-[380px]/composer:inline">发送</span>
                  <ArrowUp strokeWidth={1.75} className="h-3.5 w-3.5 shrink-0" />
                </button>
              )}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};
