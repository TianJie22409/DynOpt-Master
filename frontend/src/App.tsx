import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { AnimatePresence, motion } from "motion/react";
import { IOS_SPRING_SNAPPY } from "@/lib/motion";
import {
  Activity,
  BookOpen,
  Command,
  Eye,
  EyeOff,
  FileCode2,
  FileText,
  Globe,
  MessageSquare,
  Moon,
  PanelLeft,
  PanelRight,
  Search,
  Settings as SettingsIcon,
  Sun,
  Terminal as TerminalIcon,
} from "lucide-react";
import { api, formatApiErrorDetail } from "@/lib/api";
import {
  applyAppearanceToDocument,
  DEFAULT_APPEARANCE,
  loadAppearanceSettings,
  resolveIsDark,
  saveAppearanceSettings,
  type AppearanceSettings,
} from "@/lib/appearance";
import { copyTextToClipboard } from "@/lib/clipboard";
import { ProjectLogo } from "@/components/AgentAvatar";
import { AuthGate } from "@/components/AuthGate";
import { ChatWorkbench, type ModelPickerEntry, type UiChatEntry } from "@/components/ChatWorkbench";
import { CommandPalette, type PaletteAction } from "@/components/CommandPalette";
import { LeftSessionDrawer } from "@/components/LeftSessionDrawer";
import { ApprovalModal, WorkspaceModal } from "@/components/Modals";
import { BrowserPanel, CodeEditorPanel, TerminalPanel } from "@/components/PanelsIDE";
import { PapersPanel, RagPanel, RunsPanel } from "@/components/PanelsResearch";
import { ProjectPickerPopover } from "@/components/ProjectPickerPopover";
import { RightWorkspaceRail } from "@/components/RightWorkspaceRail";
import { SETTINGS_NAV_GROUPS, SettingsCenter } from "@/components/SettingsCenter";
import { TextContextMenu } from "@/components/TextContextMenu";
import type {
  ApprovalEventData,
  BackgroundJobItem,
  ChatSummary,
  ExecutionMode,
  TargetAgentOption,
  ExternalPluginItem,
  FileLinkRequest,
  KernelDefaultInfo,
  McpServerStatusItem,
  ModelConfigVO,
  ModelPreset,
  PendingFile,
  PendingImage,
  PermissionMode,
  QueuedMessageItem,
  SettingsSectionId,
  SidebarPreviewDoc,
  SlashCommandItem,
  StoredChatItem,
  TabId,
  TaskStepItem,
  TreeEntry,
  UserInfo,
  UserOptionAnswer,
  WorkspaceRecord,
} from "@/types";

const PROCESS_EVENT_TYPES = new Set([
  "thinking",
  "stage_change",
  "agent_handoff",
  "tool_call",
  "tool_result",
]);

function readBoolLS(key: string, fallback = false): boolean {
  try {
    const v = localStorage.getItem(key);
    if (v === null) return fallback;
    return v === "1";
  } catch {
    return fallback;
  }
}

function storedToUiEntries(items: StoredChatItem[]): UiChatEntry[] {
  // 预先收集已解决的交互选项记录，供页面刷新后准确回显用户所选结果
  const resolvedOptions = new Map<string, { cancelled: boolean; answers: any[]; summary: string }>();
  for (const it of items) {
    const p = it.payload || {};
    const evType = p.event_type || it.event_type;
    if (evType === "user_options_resolved") {
      const qid = p.metadata?.question_id;
      if (qid) {
        resolvedOptions.set(qid, {
          cancelled: Boolean(p.metadata?.cancelled),
          answers: Array.isArray(p.metadata?.answers) ? p.metadata.answers : [],
          summary: String(p.metadata?.summary || p.content || ""),
        });
      }
    }
  }

  const out: UiChatEntry[] = [];
  for (const it of items) {
    const p = it.payload || {};
    if (it.event_type === "user_message") {
      out.push({
        id: it.item_id,
        kind: "user",
        content: p.content || "",
        images: p.images || [],
        files: Array.isArray(p.files) ? p.files : [],
        injected: Boolean(p.injected),
      });
    } else if (it.event_type === "assistant_message") {
      out.push({
        id: it.item_id,
        kind: "assistant",
        roleLabel: p.agent_name || "DynOpt-Master",
        content: p.content || "",
        runStateSummary: p.run_state_summary,
      });
    } else {
      const evType = p.event_type || it.event_type;
      if (evType === "user_options_resolved") {
        continue;
      }
      if (evType === "user_options_required") {
        const meta = p.metadata || {};
        const qid = String(meta.question_id || it.item_id);
        const res = resolvedOptions.get(qid);
        out.push({
          id: it.item_id,
          kind: "options",
          eventType: evType,
          optionsData: {
            question_id: qid,
            title: String(meta.title || p.content || "请确认你的偏好选项"),
            questions: Array.isArray(meta.questions) ? meta.questions : [],
            status: res ? (res.cancelled ? "cancelled" : "answered") : "cancelled",
            answers: res?.answers,
            summary: res?.summary || "会话已结束",
          },
        });
        continue;
      }
      out.push({
        id: it.item_id,
        kind: PROCESS_EVENT_TYPES.has(evType) ? "process" : "critical",
        eventType: evType,
        agentName: p.agent_name || "",
        stage: p.stage || "",
        content: p.content || "",
        meta: p.metadata || {},
      });
    }
  }
  return out;
}

const NAV_ITEMS: Array<{
  id: TabId;
  label: string;
  group: "workspace" | "research";
  icon: React.FC<{ className?: string }>;
}> = [
  { id: "workbench", label: "科研对话", group: "workspace", icon: MessageSquare },
  { id: "files", label: "代码编辑器", group: "workspace", icon: FileCode2 },
  { id: "terminal", label: "控制终端", group: "workspace", icon: TerminalIcon },
  { id: "browser", label: "内置浏览器", group: "workspace", icon: Globe },
  { id: "runs", label: "实验产物", group: "research", icon: Activity },
  { id: "papers", label: "框架图与论文", group: "research", icon: FileText },
  { id: "rag", label: "文献 RAG", group: "research", icon: BookOpen },
];

const SETTINGS_TAB_MAP: Partial<Record<TabId, SettingsSectionId>> = {
  models: "models",
  skills: "skills",
  plugins: "plugins",
  system: "system",
};

interface ChatRuntimeState {
  streaming: boolean;
  entries: UiChatEntry[];
  taskSteps: TaskStepItem[];
  queuedMessages: QueuedMessageItem[];
  pendingApproval: ApprovalEventData | null;
  backgroundJobs: BackgroundJobItem[];
}

interface ChatControlState {
  abortCtrl: AbortController | null;
  manualCancel: boolean;
  pendingInsert: QueuedMessageItem | null;
}

const EMPTY_CHAT_RUNTIME: ChatRuntimeState = {
  streaming: false,
  entries: [],
  taskSteps: [],
  queuedMessages: [],
  pendingApproval: null,
  backgroundJobs: [],
};

export default function App() {
  const [authChecked, setAuthChecked] = useState(false);
  const [authEnabled, setAuthEnabled] = useState(false);
  const [user, setUser] = useState<UserInfo | null>(null);
  const [activeTab, setActiveTab] = useState<TabId>("workbench");
  const [settingsSection, setSettingsSection] = useState<SettingsSectionId>("appearance");

  // Appearance, Theme & Collapsible Sidebars
  const [appearance, setAppearance] = useState<AppearanceSettings>(() => loadAppearanceSettings());
  const [dark, setDark] = useState<boolean>(() => resolveIsDark(loadAppearanceSettings().themeMode));
  const [leftHidden, setLeftHidden] = useState<boolean>(() => readBoolLS("dynopt_left_hidden", false));
  const [rightHidden, setRightHidden] = useState<boolean>(() => readBoolLS("dynopt_right_hidden", false));
  const [hideProcess, setHideProcess] = useState<boolean>(() => readBoolLS("dynopt_hide_process", false));
  const [paletteOpen, setPaletteOpen] = useState(false);
  const [toast, setToast] = useState<string | null>(null);

  // Chats & Per-Chat Isolated Workbench Runtime (strictly keyed by chat_id)
  const [chats, setChats] = useState<ChatSummary[]>([]);
  const chatsRef = useRef<ChatSummary[]>([]);
  const [chatSearch, setChatSearch] = useState("");
  const [activeChatId, setActiveChatId] = useState<string | null>(null);
  const activeChatIdRef = useRef<string | null>(null);
  const selectSeqRef = useRef(0);
  const [activeChatTitle, setActiveChatTitle] = useState("科研工作台");
  const [runMode, setRunMode] = useState<"chat" | "solve">("chat");
  const [chatStates, setChatStates] = useState<Record<string, ChatRuntimeState>>({});
  const chatStatesRef = useRef<Record<string, ChatRuntimeState>>({});
  const chatControlsRef = useRef<Record<string, ChatControlState>>({});
  const [promptText, setPromptText] = useState("");
  const [pendingImages, setPendingImages] = useState<PendingImage[]>([]);
  const [pendingFiles, setPendingFiles] = useState<PendingFile[]>([]);
  const [uploadingFiles, setUploadingFiles] = useState(false);
  const [allCommands, setAllCommands] = useState<SlashCommandItem[]>([]);
  const [enabledMcps, setEnabledMcps] = useState<string[]>(() => {
    try {
      const raw = JSON.parse(localStorage.getItem("dynopt_enabled_mcps") || "[]");
      return Array.isArray(raw) ? raw.filter((x) => typeof x === "string") : [];
    } catch {
      return [];
    }
  });
  const [executionMode, setExecutionMode] = useState<ExecutionMode>(() => {
    try {
      const saved = localStorage.getItem("dynopt_execution_mode");
      return saved === "plan" || saved === "goal" ? saved : "standard";
    } catch {
      return "standard";
    }
  });
  const [targetAgent, setTargetAgent] = useState<TargetAgentOption>(() => {
    try {
      const saved = localStorage.getItem("dynopt_target_agent") || "auto";
      const allowed: TargetAgentOption[] = [
        "auto",
        "Formulator",
        "Solver",
        "Coder",
        "Debugger",
        "Analyst",
        "Illustrator",
        "PaperWriter",
        "Reviewer",
      ];
      return allowed.includes(saved as TargetAgentOption) ? (saved as TargetAgentOption) : "auto";
    } catch {
      return "auto";
    }
  });

  const updateChatRuntime = useCallback(
    (chatId: string, updater: (prev: ChatRuntimeState) => ChatRuntimeState) => {
      const prev = chatStatesRef.current[chatId] || EMPTY_CHAT_RUNTIME;
      const next = updater(prev);
      chatStatesRef.current = { ...chatStatesRef.current, [chatId]: next };
      setChatStates((cur) => ({ ...cur, [chatId]: next }));
    },
    []
  );

  const getChatControl = useCallback((chatId: string): ChatControlState => {
    let ctrl = chatControlsRef.current[chatId];
    if (!ctrl) {
      ctrl = { abortCtrl: null, manualCancel: false, pendingInsert: null };
      chatControlsRef.current[chatId] = ctrl;
    }
    return ctrl;
  }, []);

  const activeRuntime: ChatRuntimeState =
    (activeChatId && chatStates[activeChatId]) || EMPTY_CHAT_RUNTIME;
  const entries = activeRuntime.entries;
  const streaming = activeRuntime.streaming;
  const taskSteps = activeRuntime.taskSteps;
  const queuedMessages = activeRuntime.queuedMessages;
  const pendingApproval = activeRuntime.pendingApproval;
  const backgroundJobs = activeRuntime.backgroundJobs;
  const dismissedJobsRef = useRef<Set<string>>(new Set());

  // Models & Picker
  const [models, setModels] = useState<ModelConfigVO[]>([]);
  const [modelPresets, setModelPresets] = useState<ModelPreset[]>([]);
  const [kernelDefault, setKernelDefault] = useState<KernelDefaultInfo | null>(null);
  const [activeModelKey, setActiveModelKey] = useState<string>(() => {
    try {
      return localStorage.getItem("dynopt_active_model_key") || "__kernel__";
    } catch {
      return "__kernel__";
    }
  });
  const [modelPrefs, setModelPrefs] = useState<
    Record<string, { effort?: string; context_window?: number }>
  >(() => {
    try {
      return JSON.parse(localStorage.getItem("dynopt_model_prefs") || "{}");
    } catch {
      return {};
    }
  });

  // Workspaces, Editor, Terminal, Browser, Plugins, Dashboard
  const [workspaces, setWorkspaces] = useState<WorkspaceRecord[]>([]);
  const workspacesRef = useRef<WorkspaceRecord[]>([]);
  const [activeWorkspace, setActiveWorkspace] = useState<WorkspaceRecord | null>(null);
  const activeWorkspaceRef = useRef<WorkspaceRecord | null>(null);
  const wsSwitchSeqRef = useRef(0);
  const [defaultPermissionMode, setDefaultPermissionMode] = useState<PermissionMode>("default");
  const [treeRelPath, setTreeRelPath] = useState("");
  const treeRelPathRef = useRef("");
  treeRelPathRef.current = treeRelPath;
  const [treeAbsPath, setTreeAbsPath] = useState("");
  const [treeEntries, setTreeEntries] = useState<TreeEntry[]>([]);
  const [wsModal, setWsModal] = useState<{ open: boolean; mode: "attach" | "create" }>({
    open: false,
    mode: "attach",
  });

  const [openFileRelPath, setOpenFileRelPath] = useState<string | null>(null);
  const [editorContent, setEditorContent] = useState("");
  const [editorSavedContent, setEditorSavedContent] = useState("");
  const [editorStatus, setEditorStatus] = useState("");

  // Right Sidebar Document Preview (MD / PDF / Image / Code / CSV / Office)
  const [rightMode, setRightMode] = useState<"tree" | "preview">("tree");
  const [previewTabs, setPreviewTabs] = useState<SidebarPreviewDoc[]>([]);
  const [activePreviewPath, setActivePreviewPath] = useState<string | null>(null);
  const [previewLoading, setPreviewLoading] = useState(false);
  const [previewError, setPreviewError] = useState<string | null>(null);

  const [termCwd, setTermCwd] = useState("");
  const [browserQuickUrl, setBrowserQuickUrl] = useState<string | undefined>(undefined);
  const [plugins, setPlugins] = useState<ExternalPluginItem[]>([]);
  const [dashboard, setDashboard] = useState<any>({});

  const showToast = useCallback((msg: string) => {
    setToast(msg);
    window.setTimeout(() => setToast((cur) => (cur === msg ? null : cur)), 2000);
  }, []);

  const handleToggleMcp = useCallback(
    (mcpName: string) => {
      setEnabledMcps((prev) => {
        const exists = prev.includes(mcpName);
        const next = exists ? prev.filter((x) => x !== mcpName) : [...prev, mcpName];
        try {
          localStorage.setItem("dynopt_enabled_mcps", JSON.stringify(next));
        } catch {}
        const label =
          mcpName === "arxiv_research"
            ? "arXiv MCP"
            : mcpName === "lacuna_research"
              ? "Lacuna MCP"
              : mcpName === "elsevier_research"
                ? "Elsevier ScienceDirect"
                : mcpName;
        showToast(
          exists
            ? `已关闭 ${label}（${next.length === 0 ? "当前仅检索本地文献库" : "仅保留已选外部源"}）`
            : `已开启 ${label}：检索阶段将结合本地库与 ${label}`
        );
        return next;
      });
    },
    [showToast]
  );

  const handleSelectExecutionMode = useCallback(
    (mode: ExecutionMode) => {
      setExecutionMode(mode);
      try {
        localStorage.setItem("dynopt_execution_mode", mode);
      } catch {}
      if (mode === "plan") {
        showToast("已切换至计划模式：先只读调研并输出执行计划待你确认");
      } else if (mode === "goal") {
        showToast("已切换至目标模式：320 步闭环彻底推进并通过验证后交付");
      } else {
        showToast("已恢复标准执行模式");
      }
    },
    [showToast]
  );

  const handleSelectTargetAgent = useCallback(
    (agent: TargetAgentOption) => {
      setTargetAgent(agent);
      try {
        localStorage.setItem("dynopt_target_agent", agent);
      } catch {}
      if (agent === "auto") {
        showToast("已恢复自动调度：由 Coordinator 自主判断是否派发或移交专员");
      } else {
        const zhMap: Record<Exclude<TargetAgentOption, "auto">, string> = {
          Formulator: "Formulator（理论建模与 SymPy 推导）",
          Solver: "Solver（白盒模板与 CUDA 沙盒求解）",
          Coder: "Coder（科研编程、私有代码库复用与长训练工程）",
          Debugger: "Debugger（报错排障与物理修复）",
          Analyst: "Analyst（科研分析与实验洞察）",
          Illustrator: "Illustrator（Nature-Figure 绘图与 PPTX 框架图）",
          PaperWriter: "PaperWriter（论文写作、引文门禁与 LaTeX 排版）",
          Reviewer: "Reviewer（自稿投稿前内审与期刊/会议外审，只出报告）",
        };
        showToast(`已指定直连 ${zhMap[agent]}，下一轮发送将直接由其接管`);
      }
    },
    [showToast]
  );

  // Apply appearance & theme tokens to <html> + sync OS system dark preference
  useEffect(() => {
    const resolved = applyAppearanceToDocument(appearance);
    setDark(resolved);
    saveAppearanceSettings(appearance);
    if (appearance.themeMode !== "system" || !window.matchMedia) return;
    const mq = window.matchMedia("(prefers-color-scheme: dark)");
    const onChange = () => {
      setDark(applyAppearanceToDocument(appearance));
    };
    mq.addEventListener?.("change", onChange);
    return () => mq.removeEventListener?.("change", onChange);
  }, [appearance]);

  const handleUpdateAppearance = useCallback((patch: Partial<AppearanceSettings>) => {
    setAppearance((prev) => ({ ...prev, ...patch }));
  }, []);

  const handleResetAppearance = useCallback(() => {
    setAppearance({ ...DEFAULT_APPEARANCE });
    showToast("已恢复默认外观与排版设置");
  }, [showToast]);

  const toggleDarkQuick = useCallback(() => {
    setAppearance((prev) => ({
      ...prev,
      themeMode: resolveIsDark(prev.themeMode) ? "light" : "dark",
    }));
  }, []);

  useEffect(() => {
    try {
      localStorage.setItem("dynopt_left_hidden", leftHidden ? "1" : "0");
    } catch {}
  }, [leftHidden]);

  useEffect(() => {
    try {
      localStorage.setItem("dynopt_right_hidden", rightHidden ? "1" : "0");
    } catch {}
  }, [rightHidden]);

  useEffect(() => {
    try {
      localStorage.setItem("dynopt_hide_process", hideProcess ? "1" : "0");
    } catch {}
  }, [hideProcess]);

  // Global keyboard shortcuts (Ctrl+K palette, Ctrl+, settings, Ctrl+B sidebars)
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        setPaletteOpen((o) => !o);
      } else if ((e.metaKey || e.ctrlKey) && e.key === ",") {
        e.preventDefault();
        setActiveTab("settings");
      } else if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "b") {
        e.preventDefault();
        if (e.shiftKey) setRightHidden((v) => !v);
        else setLeftHidden((v) => !v);
      }
    };
    document.addEventListener("keydown", onKey);
    return () => document.removeEventListener("keydown", onKey);
  }, []);

  /* ===================== Data Loaders ===================== */
  const loadSlashCommands = useCallback(async () => {
    try {
      const res = await api<{ commands: SlashCommandItem[] }>("/api/commands");
      setAllCommands(res.commands || []);
    } catch {}
  }, []);

  const loadModels = useCallback(async () => {
    try {
      const [mRes, pRes] = await Promise.all([api<any>("/api/models"), api<any>("/api/models/presets")]);
      const list: ModelConfigVO[] = mRes.models || [];
      setModels(list);
      setModelPresets(pRes.presets || []);
      setKernelDefault(mRes.kernel_default || pRes.kernel_default || null);
      setActiveModelKey((cur) => {
        if (cur === "__kernel__" || list.some((m) => m.config_id === cur)) return cur;
        const def = list.find((m) => m.is_default);
        return def ? def.config_id : "__kernel__";
      });
    } catch {}
  }, []);

  const loadTree = useCallback(async (relPath = "") => {
    try {
      const res = await api<{ rel_path: string; abs_path?: string; entries: TreeEntry[] }>(
        `/api/workspace/tree?rel_path=${encodeURIComponent(relPath)}`
      );
      setTreeRelPath(res.rel_path || "");
      setTreeAbsPath(res.abs_path || "");
      setTreeEntries(res.entries || []);
    } catch {}
  }, []);

  const applyWorkspacesState = useCallback(
    (nextList: WorkspaceRecord[], nextActive?: WorkspaceRecord | null) => {
      workspacesRef.current = nextList;
      setWorkspaces(nextList);
      if (nextActive !== undefined) {
        activeWorkspaceRef.current = nextActive;
        setActiveWorkspace(nextActive);
      }
    },
    []
  );

  const loadChats = useCallback(async () => {
    const res = await api<{ chats: ChatSummary[] }>("/api/chats");
    const list = res.chats || [];
    chatsRef.current = list;
    setChats(list);
    return list;
  }, []);

  const isChatBlank = useCallback((chatId: string | null | undefined): boolean => {
    if (!chatId) return false;
    const summary = chatsRef.current.find((c) => c.chat_id === chatId);
    if (!summary) return false;
    if (summary.has_messages || summary.is_running) return false;
    const rt = chatStatesRef.current[chatId];
    if (rt && (rt.streaming || rt.entries.length > 0 || rt.queuedMessages.length > 0)) {
      return false;
    }
    return true;
  }, []);

  const syncBlankChatToWorkspace = useCallback(
    async (chatId: string, wsId: string) => {
      if (!chatId || !wsId || !isChatBlank(chatId)) return;
      const cur = chatsRef.current.find((c) => c.chat_id === chatId);
      if (cur && cur.workspace_id === wsId) return;
      try {
        const res = await api<{ chat: ChatSummary }>(`/api/chats/${chatId}/workspace`, {
          method: "PUT",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ workspace_id: wsId }),
        });
        if (res?.chat) {
          setChats((prev) => {
            const next = prev.map((c) => (c.chat_id === chatId ? { ...c, ...res.chat } : c));
            chatsRef.current = next;
            return next;
          });
        }
      } catch {
        // 若后端检测到会话已产生消息（409），以服务端真实归属为准刷新列表
        await loadChats().catch(() => {});
      }
    },
    [isChatBlank, loadChats]
  );

  const loadWorkspaces = useCallback(
    async (expectedSeq?: number) => {
      try {
        const res = await api<{
          active: WorkspaceRecord;
          workspaces: WorkspaceRecord[];
          default_permission_mode?: PermissionMode;
        }>("/api/workspace/list");
        if (expectedSeq !== undefined && wsSwitchSeqRef.current !== expectedSeq) {
          return null;
        }
        const nextList = res.workspaces || [];
        const nextActive = res.active || null;
        applyWorkspacesState(nextList, nextActive);
        if (res.default_permission_mode) {
          setDefaultPermissionMode(res.default_permission_mode);
        }
        await loadTree("");
        return { active: nextActive, workspaces: nextList };
      } catch {
        return null;
      }
    },
    [applyWorkspacesState, loadTree]
  );

  const handleSelectWorkspacePermission = useCallback(
    async (mode: PermissionMode) => {
      const curWs = activeWorkspaceRef.current;
      if (!curWs) return;
      try {
        const res = await api<{
          workspace: WorkspaceRecord;
          workspaces: WorkspaceRecord[];
          default_permission_mode: PermissionMode;
        }>(`/api/workspace/${curWs.workspace_id}/permission`, {
          method: "PUT",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ permission_mode: mode }),
        });
        applyWorkspacesState(res.workspaces || [], res.workspace);
        if (res.default_permission_mode) setDefaultPermissionMode(res.default_permission_mode);
        const labelMap: Record<PermissionMode, string> = {
          request_review: "逐条审批",
          default: "默认保护",
          auto: "智能放行",
          turbo: "极速无阻",
        };
        showToast(`当前项目「${res.workspace.name}」权限已切换为「${labelMap[mode]}」`);
      } catch (err: any) {
        showToast(err?.message || "更新项目权限失败");
      }
    },
    [applyWorkspacesState, showToast]
  );

  const handleSetGlobalDefaultPermission = useCallback(
    async (mode: PermissionMode) => {
      try {
        const res = await api<{
          default_permission_mode: PermissionMode;
          active: WorkspaceRecord;
          workspaces: WorkspaceRecord[];
        }>("/api/workspace/permissions/default", {
          method: "PUT",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ permission_mode: mode }),
        });
        setDefaultPermissionMode(res.default_permission_mode);
        applyWorkspacesState(res.workspaces || [], res.active);
        // 同时清除当前项目的独立覆盖，使当前项目干净回归全局默认继承状态
        if (res.active && res.active.permission_source === "workspace") {
          const cleared = await api<{
            workspace: WorkspaceRecord;
            workspaces: WorkspaceRecord[];
          }>(`/api/workspace/${res.active.workspace_id}/permission`, {
            method: "PUT",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ permission_mode: null }),
          });
          applyWorkspacesState(cleared.workspaces || [], cleared.workspace);
        }
        const labelMap: Record<PermissionMode, string> = {
          request_review: "逐条审批",
          default: "默认保护",
          auto: "智能放行",
          turbo: "极速无阻",
        };
        showToast(`已将「${labelMap[mode]}」设为所有项目的全局默认权限`);
      } catch (err: any) {
        showToast(err?.message || "更新全局默认权限失败");
      }
    },
    [applyWorkspacesState, showToast]
  );

  const handleResetWorkspacePermission = useCallback(async () => {
    const curWs = activeWorkspaceRef.current;
    if (!curWs) return;
    try {
      const res = await api<{
        workspace: WorkspaceRecord;
        workspaces: WorkspaceRecord[];
        default_permission_mode: PermissionMode;
      }>(`/api/workspace/${curWs.workspace_id}/permission`, {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ permission_mode: null }),
      });
      applyWorkspacesState(res.workspaces || [], res.workspace);
      if (res.default_permission_mode) setDefaultPermissionMode(res.default_permission_mode);
      showToast(`项目「${res.workspace.name}」已恢复继承全局默认权限`);
    } catch (err: any) {
      showToast(err?.message || "恢复全局默认权限失败");
    }
  }, [applyWorkspacesState, showToast]);

  const loadTerminal = useCallback(async () => {
    try {
      const res = await api<{ cwd: string }>("/api/terminal/state");
      setTermCwd(res.cwd || "");
    } catch {}
  }, []);

  const loadPlugins = useCallback(async () => {
    try {
      const res = await api<{ plugins: ExternalPluginItem[] }>("/api/plugins");
      setPlugins(res.plugins || []);
    } catch {}
  }, []);

  const loadDashboard = useCallback(async () => {
    try {
      const data = await api<any>("/api/dashboard/overview");
      setDashboard(data || {});
    } catch {}
  }, []);

  const handleSwitchWorkspace = useCallback(
    async (wsId: string, opts?: { rebindBlankActiveChat?: boolean }) => {
      const seq = ++wsSwitchSeqRef.current;
      try {
        await api(`/api/workspace/${wsId}/activate`, { method: "POST" });
        if (wsSwitchSeqRef.current !== seq) return;
        const loaded = await loadWorkspaces(seq);
        if (wsSwitchSeqRef.current !== seq) return;
        const resolvedWsId = loaded?.active?.workspace_id || wsId;
        if (opts?.rebindBlankActiveChat && activeChatIdRef.current && isChatBlank(activeChatIdRef.current)) {
          await syncBlankChatToWorkspace(activeChatIdRef.current, resolvedWsId);
        }
        if (wsSwitchSeqRef.current !== seq) return;
        await loadTerminal();
      } catch (err: any) {
        showToast(err?.message || "切换项目目录失败");
      }
    },
    [isChatBlank, loadTerminal, loadWorkspaces, showToast, syncBlankChatToWorkspace]
  );

  const selectChat = useCallback(
    async (chatId: string, opts?: { syncWorkspace?: boolean }) => {
      const seq = ++selectSeqRef.current;
      const wsSeqAtStart = wsSwitchSeqRef.current;
      activeChatIdRef.current = chatId;
      setActiveChatId(chatId);

      const summary = chatsRef.current.find((x) => x.chat_id === chatId);
      if (summary) {
        setActiveChatTitle(summary.title || "科研会话");
        setRunMode(summary.mode === "solve" ? "solve" : "chat");
      }

      let syncedWsId: string | null = null;
      if (
        opts?.syncWorkspace !== false &&
        summary?.workspace_id &&
        summary.workspace_id !== activeWorkspaceRef.current?.workspace_id &&
        workspacesRef.current.some((w) => w.workspace_id === summary.workspace_id)
      ) {
        syncedWsId = summary.workspace_id;
        void handleSwitchWorkspace(summary.workspace_id, { rebindBlankActiveChat: false });
      }

      // 若该会话当前正在前端活跃流式运行，直接无缝展示其独立实时流，绝不用未落库的旧快照覆盖
      if (chatStatesRef.current[chatId]?.streaming) {
        return;
      }

      try {
        const res = await api<{ chat: any }>(`/api/chats/${chatId}`);
        if (selectSeqRef.current !== seq || activeChatIdRef.current !== chatId) {
          return;
        }
        if (chatStatesRef.current[chatId]?.streaming) {
          return;
        }
        const c = res.chat;
        const hasMessages = Boolean(c.has_messages ?? (Array.isArray(c.items) && c.items.length > 0));
        setChats((prev) => {
          const next = prev.map((x) =>
            x.chat_id === chatId
              ? {
                  ...x,
                  title: c.title || x.title,
                  mode: c.mode || x.mode,
                  workspace_id: c.workspace_id ?? null,
                  workspace_root: c.workspace_root ?? x.workspace_root ?? null,
                  has_messages: hasMessages,
                }
              : x
          );
          chatsRef.current = next;
          return next;
        });

        if (
          opts?.syncWorkspace !== false &&
          !syncedWsId &&
          wsSwitchSeqRef.current === wsSeqAtStart &&
          c.workspace_id &&
          c.workspace_id !== activeWorkspaceRef.current?.workspace_id &&
          workspacesRef.current.some((w) => w.workspace_id === c.workspace_id)
        ) {
          void handleSwitchWorkspace(c.workspace_id, { rebindBlankActiveChat: false });
        }

        setActiveChatTitle(c.title || "科研会话");
        setRunMode(c.mode === "solve" ? "solve" : "chat");
        const savedSteps = c.run_state?.task_steps;
        const normalizedSteps: TaskStepItem[] = Array.isArray(savedSteps)
          ? savedSteps.map((s: TaskStepItem) =>
              !c.is_running && s.status === "in_progress" ? { ...s, status: "done" as const } : s
            )
          : [];
        updateChatRuntime(chatId, (prev) => ({
          ...prev,
          streaming: false,
          entries: storedToUiEntries(c.items || []),
          taskSteps: normalizedSteps,
          pendingApproval: null,
        }));
      } catch {}
    },
    [handleSwitchWorkspace, updateChatRuntime]
  );

  const handleCancelBackgroundJob = useCallback(
    async (jobId: string) => {
      try {
        const res = await api<{ job: BackgroundJobItem }>(
          `/api/jobs/${encodeURIComponent(jobId)}/cancel`,
          { method: "POST" }
        );
        const targetChatId = res.job?.chat_id || activeChatIdRef.current;
        if (targetChatId && res.job) {
          updateChatRuntime(targetChatId, (prev) => ({
            ...prev,
            backgroundJobs: prev.backgroundJobs.map((j) => (j.job_id === jobId ? res.job : j)),
          }));
        }
        showToast("已终止后台任务并释放进程树资源");
      } catch (err: any) {
        showToast(err?.message || "终止后台任务失败");
      }
    },
    [showToast, updateChatRuntime]
  );

  const handleDismissBackgroundJob = useCallback(
    (jobId: string) => {
      dismissedJobsRef.current.add(jobId);
      const cid = activeChatIdRef.current;
      if (!cid) return;
      updateChatRuntime(cid, (prev) => ({
        ...prev,
        backgroundJobs: prev.backgroundJobs.filter((j) => j.job_id !== jobId),
      }));
    },
    [updateChatRuntime]
  );

  // 会话级常驻 SSE 通道：实时接收后台训练状态更新与任务完成后自动唤醒的 Agent 续写回复
  useEffect(() => {
    if (!user || !activeChatId) return;
    const targetChatId = activeChatId;
    let es: EventSource | null = null;
    let liveAutoAssistantId: string | null = null;
    let liveAutoText = "";
    let closed = false;

    const upsertJob = (job: BackgroundJobItem) => {
      if (job.status === "running") {
        dismissedJobsRef.current.delete(job.job_id);
      }
      updateChatRuntime(targetChatId, (prev) => {
        const filtered = prev.backgroundJobs.filter((j) => j.job_id !== job.job_id);
        const nextList = [job, ...filtered].filter(
          (j) => j.status === "running" || !dismissedJobsRef.current.has(j.job_id)
        );
        return { ...prev, backgroundJobs: nextList.slice(0, 8) };
      });
    };

    try {
      es = new EventSource(`/api/chats/${encodeURIComponent(targetChatId)}/events`, {
        withCredentials: true,
      });
      es.onmessage = (msgEv) => {
        if (closed || !msgEv.data) return;
        let ev: any = null;
        try {
          ev = JSON.parse(msgEv.data);
        } catch {
          return;
        }
        if (!ev || typeof ev !== "object") return;
        const evType = String(ev.event_type || "");

        if (evType === "jobs_snapshot") {
          const list: BackgroundJobItem[] = Array.isArray(ev.metadata?.jobs) ? ev.metadata.jobs : [];
          updateChatRuntime(targetChatId, (prev) => ({
            ...prev,
            backgroundJobs: list.filter(
              (j) => j.status === "running" || !dismissedJobsRef.current.has(j.job_id)
            ),
          }));
          return;
        }

        if (evType === "background_job_update") {
          const job: BackgroundJobItem | undefined = ev.metadata?.job;
          if (job && job.job_id) {
            upsertJob(job);
            if (ev.metadata?.event === "job_finished") {
              if (job.status === "completed") {
                showToast(
                  job.auto_resume
                    ? `后台任务「${job.label}」已完成，正在自动读取结果继续回答`
                    : `后台任务「${job.label}」已完成`
                );
              } else if (job.status === "failed" || job.status === "timed_out") {
                showToast(`后台任务「${job.label}」异常结束，正在分析日志`);
              }
              void loadTree(treeRelPathRef.current);
              void loadDashboard();
            }
          }
          return;
        }

        if (evType === "background_job_notice") {
          updateChatRuntime(targetChatId, (prev) => ({
            ...prev,
            entries: [
              ...prev.entries,
              {
                id: `bg_notice_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`,
                kind: "process",
                eventType: evType,
                agentName: ev.agent_name || "JobScheduler",
                stage: ev.stage || "后台任务通知",
                content: ev.content || "",
                meta: ev.metadata || {},
              },
            ],
          }));
          return;
        }

        if (evType === "auto_resume_started") {
          liveAutoText = "";
          liveAutoAssistantId = `auto_asst_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`;
          const wakeEntryId = `auto_wake_${Date.now()}`;
          const curAsstId = liveAutoAssistantId;
          updateChatRuntime(targetChatId, (prev) => ({
            ...prev,
            streaming: true,
            entries: [
              ...prev.entries,
              {
                id: wakeEntryId,
                kind: "process",
                eventType: "background_job_wakeup",
                agentName: ev.agent_name || "JobScheduler",
                stage: ev.stage || "后台任务完成 · 自动续跑",
                content: ev.content || "",
                meta: ev.metadata || {},
              },
              {
                id: curAsstId,
                kind: "assistant",
                roleLabel: "Coordinator",
                content: "",
                streaming: true,
              },
            ],
          }));
          return;
        }

        // 仅在处于后台自动唤醒流时消费实时推送的增量帧，避免干扰用户主动发送的 POST /stream 流
        if (!liveAutoAssistantId) return;
        const asstId = liveAutoAssistantId;

        if (evType === "text_delta") {
          liveAutoText += String(ev.content || "");
          const snap = liveAutoText;
          const ag = ev.agent_name || "Coordinator";
          updateChatRuntime(targetChatId, (prev) => ({
            ...prev,
            entries: prev.entries.map((it) =>
              it.id === asstId ? { ...it, roleLabel: ag, content: snap, streaming: true } : it
            ),
          }));
        } else if (evType === "thinking") {
          const delta = String(ev.content || "");
          if (!delta) return;
          updateChatRuntime(targetChatId, (prev) => {
            const arr = [...prev.entries];
            const asstIdx = arr.findIndex((x) => x.id === asstId);
            const insertAt = asstIdx >= 0 ? asstIdx : arr.length;
            const before = insertAt > 0 ? arr[insertAt - 1] : null;
            if (before && before.kind === "process" && before.eventType === "thinking") {
              arr[insertAt - 1] = { ...before, content: (before.content || "") + delta };
            } else {
              arr.splice(insertAt, 0, {
                id: `auto_think_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`,
                kind: "process",
                eventType: "thinking",
                agentName: ev.agent_name || "Coordinator",
                stage: ev.stage || "思考过程",
                content: delta,
                meta: ev.metadata || {},
              });
            }
            return { ...prev, entries: arr };
          });
        } else if (evType === "task_list") {
          const steps = Array.isArray(ev.metadata?.steps) ? ev.metadata.steps : [];
          updateChatRuntime(targetChatId, (prev) => ({ ...prev, taskSteps: steps }));
        } else if (evType === "approval_required" && ev.metadata?.approval_id) {
          updateChatRuntime(targetChatId, (prev) => ({
            ...prev,
            pendingApproval: {
              approval_id: String(ev.metadata.approval_id),
              tool_name: String(ev.metadata.tool_name || ""),
              risk_level: ev.metadata.risk_level === "high" ? "high" : "medium",
              reason: String(ev.content || ""),
              arguments_preview: String(ev.metadata.arguments_preview || ""),
            },
          }));
        } else if (evType === "user_options_required" && ev.metadata?.question_id) {
          const meta = ev.metadata;
          updateChatRuntime(targetChatId, (prev) => {
            const arr = [...prev.entries];
            const asstIdx = arr.findIndex((x) => x.id === asstId);
            const insertAt = asstIdx >= 0 ? asstIdx : arr.length;
            arr.splice(insertAt, 0, {
              id: `auto_opts_${meta.question_id}`,
              kind: "options",
              eventType: "user_options_required",
              optionsData: {
                question_id: String(meta.question_id),
                title: String(meta.title || ev.content || "请确认你的选择"),
                questions: Array.isArray(meta.questions) ? meta.questions : [],
                status: "pending",
              },
            });
            return { ...prev, entries: arr };
          });
        } else if (
          evType === "tool_call" ||
          evType === "tool_result" ||
          evType === "stage_change" ||
          evType === "agent_handoff" ||
          evType === "guardrail"
        ) {
          updateChatRuntime(targetChatId, (prev) => {
            const arr = [...prev.entries];
            const asstIdx = arr.findIndex((x) => x.id === asstId);
            const insertAt = asstIdx >= 0 ? asstIdx : arr.length;
            arr.splice(insertAt, 0, {
              id: `auto_ev_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`,
              kind: PROCESS_EVENT_TYPES.has(evType) ? "process" : "critical",
              eventType: evType,
              agentName: ev.agent_name || "",
              stage: ev.stage || "",
              content: ev.content || "",
              meta: ev.metadata || {},
            });
            return { ...prev, entries: arr };
          });
        } else if (evType === "done" || evType === "error" || evType === "cancelled") {
          const finalText = liveAutoText || String(ev.content || "");
          liveAutoAssistantId = null;
          liveAutoText = "";
          updateChatRuntime(targetChatId, (prev) => ({
            ...prev,
            streaming: false,
            pendingApproval: null,
            entries: prev.entries.map((it) =>
              it.id === asstId
                ? {
                    ...it,
                    content: finalText || it.content,
                    streaming: false,
                    runStateSummary: ev.metadata?.run_state_summary,
                  }
                : it
            ),
          }));
          void loadChats();
          void loadTree(treeRelPathRef.current);
          void loadDashboard();
        }
      };
    } catch {
      // ignore EventSource init failure in non-browser environments
    }

    return () => {
      closed = true;
      if (es) {
        es.close();
      }
    };
  }, [activeChatId, loadChats, loadDashboard, loadTree, showToast, updateChatRuntime, user]);

  const handleTogglePinWorkspace = useCallback(
    async (wsId: string, pinned: boolean) => {
      try {
        const res = await api<{ workspace: WorkspaceRecord; workspaces: WorkspaceRecord[] }>(
          `/api/workspace/${wsId}/pin`,
          {
            method: "PUT",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ pinned }),
          }
        );
        const nextActive =
          activeWorkspaceRef.current &&
          activeWorkspaceRef.current.workspace_id === res.workspace.workspace_id
            ? res.workspace
            : activeWorkspaceRef.current;
        applyWorkspacesState(res.workspaces || [], nextActive);
        showToast(
          pinned ? `已置顶项目目录「${res.workspace.name}」` : `已取消置顶「${res.workspace.name}」`
        );
      } catch (err: any) {
        showToast(err?.message || "更新项目置顶状态失败");
      }
    },
    [applyWorkspacesState, showToast]
  );

  const handleDetachWorkspace = useCallback(
    async (wsId: string) => {
      try {
        await api(`/api/workspace/${wsId}`, { method: "DELETE" });
        await Promise.all([loadWorkspaces(), loadChats(), loadTerminal()]);
        showToast("已从项目列表移除挂载（本地文件夹未被删除）");
      } catch (err: any) {
        showToast(err?.message || "移除项目挂载失败");
      }
    },
    [loadChats, loadTerminal, loadWorkspaces, showToast]
  );

  const handleRevealWorkspace = useCallback(
    async (wsId: string) => {
      try {
        await api(`/api/workspace/${wsId}/reveal`, { method: "POST" });
        showToast("已在系统文件夹中打开");
      } catch (err: any) {
        showToast(err?.message || "打开系统文件夹失败");
      }
    },
    [showToast]
  );

  const createNewChat = useCallback(
    async (targetWorkspaceId?: string | null) => {
      const wsId =
        targetWorkspaceId !== undefined
          ? targetWorkspaceId
          : activeWorkspaceRef.current?.workspace_id || null;
      if (wsId && wsId !== activeWorkspaceRef.current?.workspace_id) {
        await handleSwitchWorkspace(wsId, { rebindBlankActiveChat: false });
      }
      const res = await api<{ chat: ChatSummary }>("/api/chats", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ title: "新科研会话", mode: runMode, workspace_id: wsId }),
      });
      await loadChats();
      await selectChat(res.chat.chat_id, { syncWorkspace: false });
      setActiveTab("workbench");
    },
    [handleSwitchWorkspace, loadChats, runMode, selectChat]
  );

  const handleTogglePinChat = useCallback(
    async (chatId: string, pinned: boolean) => {
      try {
        await api(`/api/chats/${chatId}/pin`, {
          method: "PUT",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ pinned }),
        });
        await loadChats();
        showToast(pinned ? "已置顶该会话" : "已取消置顶会话");
      } catch (err: any) {
        showToast(err?.message || "更新会话置顶状态失败");
      }
    },
    [loadChats, showToast]
  );

  const handleAssignChatWorkspace = useCallback(
    async (chatId: string, workspaceId: string | null) => {
      try {
        await api(`/api/chats/${chatId}/workspace`, {
          method: "PUT",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ workspace_id: workspaceId }),
        });
        await loadChats();
        showToast(workspaceId ? "已将对话归入当前项目目录" : "已将对话移出项目分组");
      } catch (err: any) {
        showToast(err?.message || "更新对话所属项目失败");
      }
    },
    [loadChats, showToast]
  );

  const handleDeleteChat = useCallback(
    async (chatId: string) => {
      const prevChats = chatsRef.current;
      const ctrlState = chatControlsRef.current[chatId];
      if (ctrlState?.abortCtrl) {
        ctrlState.manualCancel = true;
        ctrlState.abortCtrl.abort();
        ctrlState.abortCtrl = null;
      }
      delete chatControlsRef.current[chatId];
      const nextStates = { ...chatStatesRef.current };
      delete nextStates[chatId];
      chatStatesRef.current = nextStates;
      setChatStates(nextStates);
      setChats((cur) => {
        const filtered = cur.filter((x) => x.chat_id !== chatId);
        chatsRef.current = filtered;
        return filtered;
      });
      try {
        await api(`/api/chats/${chatId}`, { method: "DELETE" });
        const remain = await loadChats();
        if (activeChatIdRef.current === chatId) {
          const activeWsId = activeWorkspaceRef.current?.workspace_id || null;
          if (remain.length) {
            const sameWsNext = activeWsId
              ? remain.find((c) => c.workspace_id === activeWsId)
              : null;
            await selectChat((sameWsNext || remain[0]).chat_id, { syncWorkspace: true });
          } else {
            await createNewChat(activeWsId);
          }
        }
      } catch {
        chatsRef.current = prevChats;
        setChats(prevChats);
      }
    },
    [createNewChat, loadChats, selectChat]
  );

  const bootstrapUser = useCallback(
    async (u: UserInfo) => {
      setUser(u);
      const [list, wsRes] = await Promise.all([loadChats(), loadWorkspaces()]);
      const activeWsId = wsRes?.active?.workspace_id || activeWorkspaceRef.current?.workspace_id || null;
      if (list.length === 0) {
        await createNewChat(activeWsId);
      } else {
        const preferred =
          (activeWsId && list.find((c) => c.workspace_id === activeWsId)) || list[0];
        await selectChat(preferred.chat_id, { syncWorkspace: true });
      }
      await Promise.allSettled([
        loadSlashCommands(),
        loadModels(),
        loadTerminal(),
        loadPlugins(),
        loadDashboard(),
      ]);
    },
    [createNewChat, loadChats, loadDashboard, loadModels, loadPlugins, loadSlashCommands, loadTerminal, loadWorkspaces, selectChat]
  );

  useEffect(() => {
    api<{ user: UserInfo; auth_enabled?: boolean }>("/api/auth/me")
      .then((res) => {
        setAuthEnabled(Boolean(res.auth_enabled));
        return bootstrapUser(res.user);
      })
      .catch(() => {
        setAuthEnabled(true);
      })
      .finally(() => setAuthChecked(true));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  /* ===================== Model Picker Derived Entries ===================== */
  const modelEntries = useMemo<ModelPickerEntry[]>(() => {
    const list: ModelPickerEntry[] = [];
    if (kernelDefault) {
      list.push({
        key: "__kernel__",
        configId: null,
        isKernel: true,
        displayName: kernelDefault.model,
        model: kernelDefault.model,
        protocol: "chat_completions",
        protocolWarning: null,
        defaultEffort: kernelDefault.reasoning_effort || kernelDefault.capabilities.default_effort || "",
        defaultContext: kernelDefault.context_window || 1_000_000,
        capabilities: kernelDefault.capabilities,
      });
    }
    for (const m of models) {
      list.push({
        key: m.config_id,
        configId: m.config_id,
        isKernel: false,
        displayName: m.name,
        model: m.model,
        protocol: m.protocol,
        protocolWarning: m.protocol_warning || null,
        defaultEffort: m.reasoning_effort || m.capabilities.default_effort || "",
        defaultContext: m.context_window || 128_000,
        capabilities: m.capabilities,
      });
    }
    return list;
  }, [kernelDefault, models]);

  const persistPrefs = (nextKey: string, nextPrefs: Record<string, any>) => {
    try {
      localStorage.setItem("dynopt_active_model_key", nextKey);
      localStorage.setItem("dynopt_model_prefs", JSON.stringify(nextPrefs));
    } catch {}
  };

  /* ===================== Chat SSE Send & Slash Handling ===================== */
  const handleUploadImages = async (files: FileList | File[]) => {
    for (const f of Array.from(files)) {
      const fd = new FormData();
      fd.append("file", f, f.name || "clipboard.png");
      try {
        const res = await api<{ image: PendingImage }>("/api/uploads/image", {
          method: "POST",
          body: fd,
        });
        setPendingImages((prev) => [...prev, res.image]);
      } catch (e: any) {
        showToast(`图片上传失败：${e.message}`);
      }
    }
  };

  const handleUploadFiles = async (files: FileList | File[]) => {
    const arr = Array.from(files);
    if (arr.length === 0) return;
    const imgExts = new Set([".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"]);
    const imagesToUpload: File[] = [];
    const docsToUpload: File[] = [];
    for (const f of arr) {
      const nameLow = (f.name || "").toLowerCase();
      const dotIdx = nameLow.lastIndexOf(".");
      const ext = dotIdx >= 0 ? nameLow.slice(dotIdx) : "";
      if ((f.type && f.type.startsWith("image/")) || imgExts.has(ext)) {
        imagesToUpload.push(f);
      } else {
        docsToUpload.push(f);
      }
    }
    if (imagesToUpload.length > 0) {
      await handleUploadImages(imagesToUpload);
    }
    if (docsToUpload.length === 0) return;
    setUploadingFiles(true);
    try {
      for (const f of docsToUpload) {
        const fd = new FormData();
        fd.append("file", f, f.name || "document.txt");
        try {
          const res = await api<{ file: PendingFile }>("/api/uploads/file", {
            method: "POST",
            body: fd,
          });
          setPendingFiles((prev) => [...prev, res.file]);
        } catch (e: any) {
          showToast(`文件「${f.name}」上传失败：${e.message}`);
        }
      }
    } finally {
      setUploadingFiles(false);
    }
  };

  const openSettingsSection = useCallback(
    (sec: SettingsSectionId) => {
      setSettingsSection(sec);
      setActiveTab("settings");
      if (sec === "models") loadModels();
      if (sec === "plugins") loadPlugins();
      if (sec === "system") loadDashboard();
    },
    [loadDashboard, loadModels, loadPlugins]
  );

  const navigateToTab = useCallback(
    (tab: TabId) => {
      const mappedSettings = SETTINGS_TAB_MAP[tab];
      if (mappedSettings) {
        openSettingsSection(mappedSettings);
        return;
      }
      if (tab === "settings") {
        setActiveTab("settings");
        if (settingsSection === "models") loadModels();
        if (settingsSection === "plugins") loadPlugins();
        if (settingsSection === "system") loadDashboard();
        return;
      }
      setActiveTab(tab);
      if (tab === "terminal") loadTerminal();
      if (tab === "runs" || tab === "papers") loadDashboard();
    },
    [loadDashboard, loadModels, loadPlugins, loadTerminal, openSettingsSection, settingsSection]
  );

  const handleQuickSlashAction = (item: SlashCommandItem) => {
    if (item.action?.startsWith("tab:")) {
      setPromptText("");
      navigateToTab(item.action.slice(4) as TabId);
      return;
    }
    if (item.action === "new_chat") {
      setPromptText("");
      createNewChat();
      return;
    }
    if (item.action === "help") {
      setPromptText("");
      const helpLines = allCommands
        .filter((c) => c.kind === "builtin")
        .map((c) => `- \`${c.usage}\`：${c.description}`)
        .join("\n");
      const targetChatId = activeChatIdRef.current;
      if (targetChatId) {
        updateChatRuntime(targetChatId, (prev) => ({
          ...prev,
          entries: [
            ...prev.entries,
            {
              id: `help_${Date.now()}`,
              kind: "assistant",
              roleLabel: "命令速查",
              content: helpLines,
            },
          ],
        }));
      }
      return;
    }
    if (item.action === "solve") {
      setRunMode("solve");
      setPromptText("/solve ");
      return;
    }
    setPromptText(`/${item.name} `);
  };

  const updateQueueForChat = useCallback(
    (chatId: string, updater: (prev: QueuedMessageItem[]) => QueuedMessageItem[]) => {
      updateChatRuntime(chatId, (prev) => ({
        ...prev,
        queuedMessages: updater(prev.queuedMessages),
      }));
    },
    [updateChatRuntime]
  );

  const requestCancelRun = useCallback(
    async (
      reason: "user_cancel" | "steer_interrupt" = "user_cancel",
      explicitChatId?: string
    ) => {
      const targetChatId = explicitChatId || activeChatIdRef.current;
      if (!targetChatId) return;
      const ctrlState = getChatControl(targetChatId);
      if (reason === "user_cancel") {
        ctrlState.manualCancel = true;
      }
      api(`/api/chats/${targetChatId}/cancel`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ reason }),
      }).catch(() => {});
      if (ctrlState.abortCtrl) {
        ctrlState.abortCtrl.abort();
        ctrlState.abortCtrl = null;
      }
      updateChatRuntime(targetChatId, (prev) => ({
        ...prev,
        pendingApproval: null,
      }));
      if (reason === "user_cancel") {
        showToast("已发送 Cancel 打断指令，正在取消当前会话任务");
      }
    },
    [getChatControl, showToast, updateChatRuntime]
  );

  const handleQueueMessage = useCallback(() => {
    const targetChatId = activeChatIdRef.current;
    if (!targetChatId) return;
    const text = promptText.trim();
    const imgs = [...pendingImages];
    const docs = [...pendingFiles];
    if (!text && imgs.length === 0 && docs.length === 0) return;
    const item: QueuedMessageItem = {
      id: `q_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`,
      text,
      images: imgs,
      files: docs,
      createdAt: Date.now(),
    };
    updateQueueForChat(targetChatId, (prev) => [...prev, item]);
    setPromptText("");
    setPendingImages([]);
    setPendingFiles([]);
    showToast("已加入「待本轮后发送」队列（不打断原问题），可点「立即插入」无损并入当前轮、编辑或取消");
  }, [pendingFiles, pendingImages, promptText, showToast, updateQueueForChat]);

  const handleEditQueued = useCallback(
    (id: string, nextText: string) => {
      const targetChatId = activeChatIdRef.current;
      if (!targetChatId) return;
      updateQueueForChat(targetChatId, (prev) =>
        prev.map((it) => (it.id === id ? { ...it, text: nextText } : it))
      );
      showToast("已更新排队消息");
    },
    [showToast, updateQueueForChat]
  );

  const handleCancelQueued = useCallback(
    (id: string) => {
      const targetChatId = activeChatIdRef.current;
      if (!targetChatId) return;
      updateQueueForChat(targetChatId, (prev) => prev.filter((it) => it.id !== id));
      showToast("已取消该排队消息");
    },
    [showToast, updateQueueForChat]
  );

  const handleSend = async (
    overrideText?: string,
    overrideImages?: PendingImage[],
    explicitChatId?: string,
    overrideFiles?: PendingFile[]
  ) => {
    const targetChatId = explicitChatId || activeChatIdRef.current;
    if (!targetChatId) return;
    if (chatStatesRef.current[targetChatId]?.streaming) return;
    let msg = (overrideText !== undefined ? overrideText : promptText).trim();
    const attached = overrideImages !== undefined ? [...overrideImages] : [...pendingImages];
    const attachedFiles = overrideFiles !== undefined ? [...overrideFiles] : [...pendingFiles];
    if (!msg && attached.length === 0 && attachedFiles.length === 0) return;

    const appendEntry = (entry: UiChatEntry) => {
      updateChatRuntime(targetChatId, (prev) => ({
        ...prev,
        entries: [...prev.entries, entry],
      }));
    };
    const mapEntries = (fn: (prev: UiChatEntry[]) => UiChatEntry[]) => {
      updateChatRuntime(targetChatId, (prev) => ({
        ...prev,
        entries: fn(prev.entries),
      }));
    };
    const updateSteps = (fn: (prev: TaskStepItem[]) => TaskStepItem[]) => {
      updateChatRuntime(targetChatId, (prev) => ({
        ...prev,
        taskSteps: fn(prev.taskSteps),
      }));
    };

    // Quick /browser & /plugin handlers
    if (msg.startsWith("/browser ")) {
      const u = msg.slice(9).trim();
      if (overrideText === undefined) setPromptText("");
      setBrowserQuickUrl(u);
      setActiveTab("browser");
      return;
    }
    if (msg.startsWith("/plugin ")) {
      const rest = msg.slice(8).trim();
      const sp = rest.indexOf(" ");
      if (sp > 0) {
        const pid = rest.slice(0, sp).trim();
        const task = rest.slice(sp + 1).trim();
        if (overrideText === undefined) setPromptText("");
        mapEntries((prev) => [
          ...prev,
          { id: `u_${Date.now()}`, kind: "user", content: `/plugin ${pid} ${task}` },
          {
            id: `p_${Date.now()}`,
            kind: "process",
            eventType: "stage_change",
            agentName: `Plugin:${pid}`,
            stage: "外接执行",
            content: `正在调用外接插件 ${pid}...`,
          },
        ]);
        try {
          const res = await api<{ result: any }>(`/api/plugins/${encodeURIComponent(pid)}/invoke`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ prompt: task }),
          });
          const r = res.result || {};
          appendEntry({
            id: `a_${Date.now()}`,
            kind: "assistant",
            roleLabel: `外接插件 ${pid}`,
            content: r.ok ? r.output || "(无输出)" : `调用失败：${r.error}\n${r.stderr || ""}`,
          });
        } catch (e: any) {
          appendEntry({
            id: `e_${Date.now()}`,
            kind: "critical",
            eventType: "error",
            agentName: pid,
            content: e.message,
          });
        }
        return;
      }
    }

    const chatMeta = chatsRef.current.find((c) => c.chat_id === targetChatId);
    const chatIsBlank = isChatBlank(targetChatId);
    const targetWorkspaceIdToSend = chatIsBlank
      ? activeWorkspaceRef.current?.workspace_id || chatMeta?.workspace_id || null
      : chatMeta?.workspace_id || null;
    const boundWs = targetWorkspaceIdToSend
      ? workspacesRef.current.find((w) => w.workspace_id === targetWorkspaceIdToSend) || null
      : activeWorkspaceRef.current;

    // 已有历史消息的对话若在用户浏览其他项目时续发，同步把 UI 工作区切回该对话真实锁定目录
    if (
      !chatIsBlank &&
      targetChatId === activeChatIdRef.current &&
      chatMeta?.workspace_id &&
      chatMeta.workspace_id !== activeWorkspaceRef.current?.workspace_id &&
      workspacesRef.current.some((w) => w.workspace_id === chatMeta.workspace_id)
    ) {
      void handleSwitchWorkspace(chatMeta.workspace_id, { rebindBlankActiveChat: false });
    }

    let mode: "chat" | "solve" =
      targetChatId === activeChatIdRef.current
        ? runMode
        : chatMeta?.mode === "solve"
          ? "solve"
          : "chat";
    if (msg.startsWith("/solve ")) {
      mode = "solve";
      if (targetChatId === activeChatIdRef.current) setRunMode("solve");
      msg = msg.slice(7).trim();
    }

    if (overrideText === undefined) setPromptText("");
    if (overrideImages === undefined) setPendingImages([]);
    if (overrideFiles === undefined) setPendingFiles([]);

    const defaultAttachmentMsg =
      attachedFiles.length > 0 && attached.length > 0
        ? "请阅读我上传的图片和文件内容并进行分析。"
        : attachedFiles.length > 0
          ? `请阅读我上传的文件（${attachedFiles
              .slice(0, 3)
              .map((f) => f.filename)
              .join("、")}${attachedFiles.length > 3 ? "等" : ""}）并进行分析。`
          : "请阅读我上传的图片内容并进行分析。";

    const ctrlState = getChatControl(targetChatId);
    ctrlState.manualCancel = false;
    setChats((cur) => {
      const next = cur.map((x) =>
        x.chat_id === targetChatId
          ? {
              ...x,
              is_running: true,
              has_messages: true,
              ...(chatIsBlank && targetWorkspaceIdToSend
                ? {
                    workspace_id: targetWorkspaceIdToSend,
                    workspace_root: boundWs?.root_path ?? x.workspace_root ?? null,
                  }
                : {}),
            }
          : x
      );
      chatsRef.current = next;
      return next;
    });
    updateChatRuntime(targetChatId, (prev) => ({
      ...prev,
      streaming: true,
      taskSteps: [],
      pendingApproval: null,
      entries: [
        ...prev.entries,
        {
          id: `u_${Date.now()}`,
          kind: "user",
          content: msg || defaultAttachmentMsg,
          images: attached.map((i) => i.url),
          files: attachedFiles,
        },
      ],
    }));

    // Resolve active model, effort & context window overrides
    const picked = modelEntries.find((m) => m.key === activeModelKey) || modelEntries[0] || null;
    const pref = picked ? modelPrefs[picked.key] || {} : {};
    const effortToSend = (() => {
      if (!picked || !picked.capabilities.supports_effort) return null;
      const allowed = new Set((picked.capabilities.effort_options || []).map((o) => o.value));
      const rawEff = pref.effort !== undefined ? pref.effort : picked.defaultEffort;
      if (rawEff && allowed.size > 0 && !allowed.has(rawEff)) {
        return (picked.capabilities.default_effort || picked.capabilities.effort_options[0]?.value || "") || null;
      }
      return rawEff || null;
    })();
    const ctxToSend = picked ? pref.context_window || picked.defaultContext : null;

    let liveAssistantId: string | null = null;
    let lastAssistantId: string | null = null;
    let liveThinkId: string | null = null;
    const ctrl = new AbortController();
    ctrlState.abortCtrl = ctrl;

    try {
      const resp = await fetch(`/api/chats/${targetChatId}/stream`, {
        method: "POST",
        credentials: "same-origin",
        signal: ctrl.signal,
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          message: msg,
          mode,
          images: attached.map((i) => i.image_id),
          files: attachedFiles.map((f) => f.file_id),
          model_config_id: picked ? (picked.configId ?? "__kernel__") : null,
          reasoning_effort: effortToSend,
          context_window: ctxToSend,
          permission_mode: boundWs?.effective_permission_mode || defaultPermissionMode,
          workspace_id: targetWorkspaceIdToSend,
          enabled_mcps: enabledMcps,
          execution_mode: executionMode,
          target_agent: targetAgent,
        }),
      });
      if (!resp.ok) {
        let errDetail = `流式请求失败: HTTP ${resp.status}`;
        try {
          const ct = resp.headers.get("content-type") || "";
          if (ct.includes("application/json")) {
            const errBody = await resp.json();
            errDetail = formatApiErrorDetail(errBody?.detail, errDetail);
          }
        } catch {}
        throw new Error(errDetail);
      }

      const reader = resp.body!.getReader();
      const decoder = new TextDecoder("utf-8");
      let buffer = "";

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const frames = buffer.split("\n\n");
        buffer = frames.pop() || "";

        for (const frame of frames) {
          const line = frame.split("\n").find((l) => l.startsWith("data: "));
          if (!line) continue;
          const ev = JSON.parse(line.slice(6));

          if (ev.event_type === "text_delta") {
            liveThinkId = null;
            const delta = ev.content || "";
            if (!liveAssistantId) {
              const nid = `a_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`;
              liveAssistantId = nid;
              lastAssistantId = nid;
              appendEntry({
                id: nid,
                kind: "assistant",
                roleLabel: ev.agent_name || "DynOpt-Master",
                content: delta,
              });
            } else {
              const targetId = liveAssistantId;
              mapEntries((prev) =>
                prev.map((it) => (it.id === targetId ? { ...it, content: (it.content || "") + delta } : it))
              );
            }
          } else if (ev.event_type === "thinking") {
            liveAssistantId = null;
            const delta = ev.content || "";
            if (!liveThinkId) {
              const tid = `th_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`;
              liveThinkId = tid;
              appendEntry({
                id: tid,
                kind: "process",
                eventType: "thinking",
                agentName: ev.agent_name || "Model",
                stage: ev.stage || "思考过程",
                content: delta,
              });
            } else {
              const targetTid = liveThinkId;
              mapEntries((prev) =>
                prev.map((it) => (it.id === targetTid ? { ...it, content: (it.content || "") + delta } : it))
              );
            }
          } else if (ev.event_type === "approval_required") {
            liveAssistantId = null;
            liveThinkId = null;
            updateChatRuntime(targetChatId, (prev) => ({
              ...prev,
              entries: [
                ...prev.entries,
                {
                  id: `ap_${Date.now()}_${Math.random()}`,
                  kind: "critical",
                  eventType: "approval_required",
                  agentName: ev.agent_name,
                  stage: ev.stage,
                  content: ev.content,
                  meta: ev.metadata,
                },
              ],
              pendingApproval: {
                approval_id: ev.metadata?.approval_id,
                chat_id: targetChatId,
                tool_name: ev.metadata?.tool_name || "unknown",
                risk_level: ev.metadata?.risk_level || "high",
                reason: ev.content || "需要人工审批",
                arguments_preview: ev.metadata?.arguments_preview,
                arguments: ev.metadata?.arguments,
              },
            }));
          } else if (ev.event_type === "user_options_required") {
            liveAssistantId = null;
            liveThinkId = null;
            const qid = String(ev.metadata?.question_id || `qopt_${Date.now()}`);
            appendEntry({
              id: `opt_${qid}`,
              kind: "options",
              eventType: "user_options_required",
              optionsData: {
                question_id: qid,
                title: String(ev.metadata?.title || ev.content || "请确认你的偏好选项"),
                questions: Array.isArray(ev.metadata?.questions) ? ev.metadata.questions : [],
                status: "pending",
              },
            });
          } else if (ev.event_type === "user_options_resolved") {
            const qid = String(ev.metadata?.question_id || "");
            const cancelled = Boolean(ev.metadata?.cancelled);
            const answers = Array.isArray(ev.metadata?.answers) ? ev.metadata.answers : [];
            const summary = String(ev.metadata?.summary || ev.content || "");
            if (qid) {
              mapEntries((prev) =>
                prev.map((it) =>
                  it.kind === "options" && it.optionsData?.question_id === qid
                    ? {
                        ...it,
                        optionsData: {
                          ...it.optionsData,
                          status: cancelled ? "cancelled" : "answered",
                          answers,
                          summary,
                        },
                      }
                    : it
                )
              );
            }
          } else if (ev.event_type === "user_injected") {
            liveAssistantId = null;
            liveThinkId = null;
            appendEntry({
              id: `u_inj_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`,
              kind: "user",
              content: ev.content || "请阅读我上传的附件。",
              images: Array.isArray(ev.metadata?.images) ? ev.metadata.images : [],
              files: Array.isArray(ev.metadata?.files) ? ev.metadata.files : [],
              injected: true,
            });
          } else if (ev.event_type === "task_list") {
            const steps = ev.metadata?.steps;
            if (Array.isArray(steps)) {
              updateSteps(() => steps);
            }
          } else if (ev.event_type === "cancelled") {
            liveAssistantId = null;
            liveThinkId = null;
            updateChatRuntime(targetChatId, (prev) => ({
              ...prev,
              taskSteps: prev.taskSteps.map((s) =>
                s.status === "in_progress" ? { ...s, status: "cancelled" as const } : s
              ),
              entries: [
                ...prev.entries.map((it) =>
                  it.kind === "options" && it.optionsData?.status === "pending"
                    ? { ...it, optionsData: { ...it.optionsData, status: "cancelled" as const, summary: "任务已取消" } }
                    : it
                ),
                {
                  id: `cancel_${Date.now()}_${Math.random()}`,
                  kind: "process",
                  eventType: "stage_change",
                  agentName: ev.agent_name || "WebShell",
                  stage: "已取消",
                  content: ev.content || "任务已由用户打断取消。",
                },
              ],
            }));
          } else if (ev.event_type === "done") {
            liveThinkId = null;
            const summary = ev.metadata?.run_state_summary;
            if (Array.isArray(summary?.task_steps) && summary.task_steps.length > 0) {
              updateSteps(() =>
                summary.task_steps.map((s: TaskStepItem) =>
                  s.status === "in_progress" ? { ...s, status: "done" as const } : s
                )
              );
            } else {
              updateSteps((prev) =>
                prev.map((s) => (s.status === "in_progress" ? { ...s, status: "done" as const } : s))
              );
            }
            if (!lastAssistantId && ev.content) {
              const nid = `a_done_${Date.now()}`;
              lastAssistantId = nid;
              appendEntry({
                id: nid,
                kind: "assistant",
                roleLabel: ev.agent_name || "DynOpt-Master",
                content: ev.content,
                runStateSummary: summary,
              });
            } else if (lastAssistantId && summary) {
              const targetId = lastAssistantId;
              mapEntries((prev) =>
                prev.map((it) => (it.id === targetId ? { ...it, runStateSummary: summary } : it))
              );
            }
          } else {
            liveAssistantId = null;
            liveThinkId = null;
            const isProc = PROCESS_EVENT_TYPES.has(ev.event_type);
            appendEntry({
              id: `ev_${Date.now()}_${Math.random()}`,
              kind: isProc ? "process" : "critical",
              eventType: ev.event_type,
              agentName: ev.agent_name,
              stage: ev.stage,
              content: ev.content,
              meta: ev.metadata,
            });
          }
        }
      }
    } catch (e: any) {
      if (e?.name === "AbortError") {
        const isSteer = Boolean(ctrlState.pendingInsert);
        updateChatRuntime(targetChatId, (prev) => ({
          ...prev,
          taskSteps: prev.taskSteps.map((s) =>
            s.status === "in_progress" ? { ...s, status: "cancelled" as const } : s
          ),
          entries: [
            ...prev.entries,
            {
              id: `stop_${Date.now()}`,
              kind: "process",
              eventType: "stage_change",
              agentName: "WebShell",
              stage: isSteer ? "立即插入" : "已取消",
              content: isSteer ? "已打断上一轮任务，正在立即执行插入指令。" : "用户已通过 Cancel 打断本轮推理。",
            },
          ],
        }));
      } else {
        updateChatRuntime(targetChatId, (prev) => ({
          ...prev,
          taskSteps: prev.taskSteps.map((s) =>
            s.status === "in_progress" ? { ...s, status: "failed" as const } : s
          ),
          entries: [
            ...prev.entries,
            { id: `err_${Date.now()}`, kind: "critical", eventType: "error", agentName: "WebShell", content: e.message },
          ],
        }));
      }
    } finally {
      if (ctrlState.abortCtrl === ctrl) {
        ctrlState.abortCtrl = null;
      }
      updateChatRuntime(targetChatId, (prev) => ({
        ...prev,
        streaming: false,
        pendingApproval: null,
        taskSteps: prev.taskSteps.map((s) =>
          s.status === "in_progress" ? { ...s, status: "done" as const } : s
        ),
      }));
      setChats((cur) => {
        const next = cur.map((x) => (x.chat_id === targetChatId ? { ...x, is_running: false } : x));
        chatsRef.current = next;
        return next;
      });
      loadChats().then((list) => {
        if (activeChatIdRef.current === targetChatId) {
          const updated = list.find((x) => x.chat_id === targetChatId);
          if (updated?.title) setActiveChatTitle(updated.title);
        }
      });
      loadDashboard();

      // 严格仅针对 targetChatId 自身续发「立即插入」或「待后发送」队列，绝不串扰到用户当前浏览的其他会话
      const inserted = ctrlState.pendingInsert;
      if (inserted) {
        ctrlState.pendingInsert = null;
        window.setTimeout(() => {
          handleSend(inserted.text, inserted.images, targetChatId, inserted.files || []);
        }, 50);
      } else {
        const curQueue = chatStatesRef.current[targetChatId]?.queuedMessages || [];
        if (!ctrlState.manualCancel && curQueue.length > 0) {
          const [nextItem, ...rest] = curQueue;
          updateQueueForChat(targetChatId, () => rest);
          window.setTimeout(() => {
            handleSend(nextItem.text, nextItem.images, targetChatId, nextItem.files || []);
          }, 60);
        }
      }
    }
  };

  const handleInsertQueuedNow = useCallback(
    async (id: string) => {
      const targetChatId = activeChatIdRef.current;
      if (!targetChatId) return;
      const curQueue = chatStatesRef.current[targetChatId]?.queuedMessages || [];
      const target = curQueue.find((it) => it.id === id);
      if (!target) return;
      updateQueueForChat(targetChatId, (prev) => prev.filter((it) => it.id !== id));

      if (chatStatesRef.current[targetChatId]?.streaming) {
        try {
          const res = await api<{ injected?: boolean; mode?: string }>(
            `/api/chats/${targetChatId}/inject`,
            {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({
                message: target.text,
                images: target.images.map((i) => i.image_id),
                files: (target.files || []).map((f) => f.file_id),
              }),
            }
          );
          if (res?.injected) {
            showToast("已无损并入当前执行，不打断原问题，新老问题将一并完成");
            return;
          }
        } catch {
          updateQueueForChat(targetChatId, (prev) => [target, ...prev]);
          showToast("并入当前任务失败，已保留在队首待本轮结束后自动发送");
          return;
        }
        // 若点击瞬间原任务恰好进入收尾阶段，绝不丢失：仍在流式收尾则回队首自动顺发，已结束则立即发送
        if (chatStatesRef.current[targetChatId]?.streaming) {
          updateQueueForChat(targetChatId, (prev) => [target, ...prev]);
        } else {
          handleSend(target.text, target.images, targetChatId, target.files || []);
        }
      } else {
        handleSend(target.text, target.images, targetChatId, target.files || []);
      }
    },
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [showToast, updateQueueForChat]
  );

  const handleSubmitUserOptions = useCallback(
    async (questionId: string, answers: UserOptionAnswer[], cancelled: boolean) => {
      const targetChatId = activeChatIdRef.current;
      try {
        await api(`/api/approvals/options/${encodeURIComponent(questionId)}/submit`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ answers, cancelled }),
        });
        if (targetChatId) {
          updateChatRuntime(targetChatId, (prev) => ({
            ...prev,
            entries: prev.entries.map((it) =>
              it.kind === "options" && it.optionsData?.question_id === questionId
                ? {
                    ...it,
                    optionsData: {
                      ...it.optionsData,
                      status: cancelled ? "cancelled" : "answered",
                      answers,
                    },
                  }
                : it
            ),
          }));
        }
      } catch (e: any) {
        showToast(`提交选择失败：${e?.message || e}`);
      }
    },
    [showToast, updateChatRuntime]
  );

  /* ===================== Sidebar File Preview & Editor Operations ===================== */
  const handleOpenFileLink = useCallback(
    async (req: FileLinkRequest) => {
      const target = (req.target || "").trim();
      if (!target) return;
      setRightHidden(false);
      setRightMode("preview");
      setPreviewLoading(true);
      setPreviewError(null);

      try {
        const qs = new URLSearchParams({ target });
        if (req.page) qs.set("page", String(req.page));
        if (req.lineStart) qs.set("line_start", String(req.lineStart));
        if (req.lineEnd) qs.set("line_end", String(req.lineEnd));
        const doc = await api<SidebarPreviewDoc>(`/api/files/preview?${qs.toString()}`);
        setPreviewTabs((prev) => {
          const idx = prev.findIndex((item) => item.path === doc.path);
          if (idx >= 0) {
            const copy = [...prev];
            copy[idx] = doc;
            return copy;
          }
          return [...prev.slice(-11), doc];
        });
        setActivePreviewPath(doc.path);
      } catch (e: any) {
        const msg = e?.message || "无法预览目标文件";
        showToast(msg);
        setPreviewError(msg);
      } finally {
        setPreviewLoading(false);
      }
    },
    [showToast]
  );

  const handleClosePreviewTab = useCallback((path: string) => {
    setPreviewTabs((prev) => {
      const next = prev.filter((t) => t.path !== path);
      setActivePreviewPath((cur) => {
        if (cur !== path) return cur;
        return next.length > 0 ? next[next.length - 1].path : null;
      });
      if (next.length === 0) {
        setRightMode("tree");
      }
      return next;
    });
  }, []);

  const handleChangePdfPage = useCallback((path: string, page: number) => {
    setPreviewTabs((prev) => prev.map((t) => (t.path === path ? { ...t, page } : t)));
  }, []);

  const openWorkspaceFile = async (relPath: string) => {
    try {
      const res = await api<{ rel_path: string; content: string; size: number }>(
        `/api/workspace/file?rel_path=${encodeURIComponent(relPath)}`
      );
      setOpenFileRelPath(res.rel_path);
      setEditorContent(res.content);
      setEditorSavedContent(res.content);
      setEditorStatus(`已加载 ${res.rel_path}（${res.size} 字节）`);
      setActiveTab("files");
    } catch (e: any) {
      setEditorStatus(e.message);
      setActiveTab("files");
    }
  };

  const handleTreeOpenFile = useCallback(
    (relPath: string) => {
      const lower = relPath.toLowerCase();
      const isBinaryLike = /\.(pdf|png|jpe?g|webp|gif|svg|docx|xlsx|pptx)$/i.test(lower);
      if (activeTab === "files" && !isBinaryLike) {
        openWorkspaceFile(relPath);
      } else {
        handleOpenFileLink({ target: relPath, label: relPath });
      }
    },
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [activeTab, handleOpenFileLink]
  );

  const saveOpenFile = async () => {
    if (!openFileRelPath) return;
    try {
      const res = await api<{ rel_path: string; size: number }>("/api/workspace/file", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ rel_path: openFileRelPath, content: editorContent, is_dir: false }),
      });
      setEditorSavedContent(editorContent);
      setEditorStatus(`已保存 ${res.rel_path}（${res.size} 字节）`);
      showToast(`已保存 ${res.rel_path}`);
      loadTree(treeRelPath);
    } catch (e: any) {
      showToast(`保存失败：${e.message}`);
    }
  };

  const promptNewFileOrDir = async (isDir: boolean) => {
    const name = window.prompt(isDir ? "输入新子文件夹名称：" : "输入新文件名（如 solver.py）：");
    if (!name || !name.trim()) return;
    const rel = treeRelPath ? `${treeRelPath}/${name.trim()}` : name.trim();
    try {
      await api("/api/workspace/file", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ rel_path: rel, content: "", is_dir: isDir }),
      });
      await loadTree(treeRelPath);
      if (!isDir) await openWorkspaceFile(rel);
      showToast(isDir ? `已新建目录 ${name}` : `已新建文件 ${name}`);
    } catch (e: any) {
      showToast(e.message);
    }
  };

  /* ===================== Command Palette Actions ===================== */
  const paletteActions = useMemo<PaletteAction[]>(
    () => [
      { id: "new_chat", label: "新建科研会话", hint: "开启空白对话", run: () => createNewChat() },
      {
        id: "toggle_process",
        label: hideProcess ? "显示思考与工具调用过程" : "隐藏思考与工具调用过程",
        run: () => setHideProcess((v) => !v),
      },
      {
        id: "toggle_theme",
        label: dark ? "切换到浅色主题" : "切换到深色主题",
        run: () => toggleDarkQuick(),
      },
      {
        id: "open_settings",
        label: "打开设置中心（外观、字体、模型、技能与系统）",
        shortcut: "Ctrl+,",
        run: () => navigateToTab("settings"),
      },
      {
        id: "toggle_left",
        label: leftHidden ? "展开左侧会话栏" : "收起左侧会话栏",
        shortcut: "Ctrl+B",
        run: () => setLeftHidden((v) => !v),
      },
      {
        id: "toggle_right",
        label: rightHidden ? "展开右侧项目工作区" : "收起右侧项目工作区",
        shortcut: "Ctrl+Shift+B",
        run: () => setRightHidden((v) => !v),
      },
      {
        id: "attach_ws",
        label: "插入已有本机项目目录",
        run: () => setWsModal({ open: true, mode: "attach" }),
      },
      {
        id: "create_ws",
        label: "新建本机项目目录",
        run: () => setWsModal({ open: true, mode: "create" }),
      },
      ...NAV_ITEMS.map((nav) => ({
        id: `tab_${nav.id}`,
        label: `前往：${nav.label}`,
        run: () => navigateToTab(nav.id),
      })),
      ...SETTINGS_NAV_GROUPS.flatMap((g) =>
        g.items.map((item) => ({
          id: `settings_${item.id}`,
          label: `设置 · ${g.groupLabel} · ${item.label}`,
          run: () => openSettingsSection(item.id),
        }))
      ),
    ],
    [createNewChat, dark, hideProcess, leftHidden, navigateToTab, openSettingsSection, rightHidden, toggleDarkQuick]
  );

  if (!authChecked) {
    return (
      <div className="workbench-canvas flex h-screen w-screen items-center justify-center text-[13px] text-[var(--ink-muted)]">
        <div className="surface-card inline-flex items-center gap-3 rounded-xl px-4 py-2.5 text-[13px] font-medium text-[var(--ink-secondary)]">
          <ProjectLogo size={24} />
          <span>加载 DynOpt-Master 工作台</span>
        </div>
      </div>
    );
  }

  if (!user) {
    return <AuthGate onSuccess={(u) => bootstrapUser(u)} />;
  }

  const runningChatIds: Record<string, boolean> = {};
  for (const c of chats) {
    if (chatStates[c.chat_id]?.streaming || c.is_running) {
      runningChatIds[c.chat_id] = true;
    }
  }

  return (
    <div
      id="appShell"
      className="workbench-canvas ready flex h-screen w-screen flex-row overflow-hidden"
    >
      {/* Far-Left Activity Dock (56px on 4px grid, crisp hairline divider) */}
      <nav className="surface-panel flex h-full w-14 shrink-0 flex-col items-center justify-between border-r border-[var(--border)] pb-3">
        <div className="flex min-h-0 w-full flex-1 flex-col items-center overflow-hidden">
          <div className="flex h-12 w-full shrink-0 items-center justify-center border-b border-[var(--border)]">
            <button
              type="button"
              title="DynOpt-Master 科研工作台"
              onClick={() => setActiveTab("workbench")}
              className="btn-press flex h-9 w-9 items-center justify-center rounded-lg p-0"
            >
              <ProjectLogo size={32} />
            </button>
          </div>

          <div className="quiet-scroll mt-2 flex min-h-0 flex-1 flex-col items-center gap-1 overflow-y-auto px-1">
            {NAV_ITEMS.filter((i) => i.group === "workspace").map((item) => {
              const Icon = item.icon;
              const active = activeTab === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  title={item.label}
                  onClick={() => navigateToTab(item.id)}
                  className={`btn-press relative flex h-9 w-9 shrink-0 items-center justify-center rounded-lg transition-colors ${
                    active
                      ? "bg-[var(--bg-canvas)] text-[var(--accent)] ring-1 ring-[var(--border-strong)]"
                      : "text-[var(--ink-muted)] hover:bg-[var(--bg-hover)] hover:text-[var(--ink)]"
                  }`}
                >
                  {active && (
                    <span className="absolute -left-2.5 h-4 w-0.5 rounded-r bg-[var(--accent)]" />
                  )}
                  <Icon className="h-4 w-4" />
                </button>
              );
            })}

            <span className="my-1.5 h-px w-6 shrink-0 bg-[var(--border-strong)]" />

            {NAV_ITEMS.filter((i) => i.group === "research").map((item) => {
              const Icon = item.icon;
              const active = activeTab === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  title={item.label}
                  onClick={() => navigateToTab(item.id)}
                  className={`btn-press relative flex h-9 w-9 shrink-0 items-center justify-center rounded-lg transition-colors ${
                    active
                      ? "bg-[var(--bg-canvas)] text-[var(--accent)] ring-1 ring-[var(--border-strong)]"
                      : "text-[var(--ink-muted)] hover:bg-[var(--bg-hover)] hover:text-[var(--ink)]"
                  }`}
                >
                  {active && (
                    <span className="absolute -left-2.5 h-4 w-0.5 rounded-r bg-[var(--accent)]" />
                  )}
                  <Icon className="h-4 w-4" />
                </button>
              );
            })}
          </div>
        </div>

        <div className="flex shrink-0 flex-col items-center gap-1 border-t border-[var(--border)] pt-2">
          <button
            type="button"
            title="命令面板 (Ctrl+K)"
            onClick={() => setPaletteOpen(true)}
            className="btn-press flex h-9 w-9 items-center justify-center rounded-lg text-[var(--ink-muted)] hover:bg-[var(--bg-hover)] hover:text-[var(--ink)]"
          >
            <Command strokeWidth={1.65} className="h-4 w-4" />
          </button>
          <button
            type="button"
            title={dark ? "切换浅色主题" : "切换深色主题"}
            onClick={toggleDarkQuick}
            className="btn-press flex h-9 w-9 items-center justify-center rounded-lg text-[var(--ink-muted)] hover:bg-[var(--bg-hover)] hover:text-[var(--ink)]"
          >
            {dark ? <Sun strokeWidth={1.65} className="h-4 w-4" /> : <Moon strokeWidth={1.65} className="h-4 w-4" />}
          </button>
          <button
            id="btnOpenSettings"
            type="button"
            title="设置中心 · 外观/字号/模型/技能/插件/记忆 (Ctrl+,)"
            onClick={() => navigateToTab("settings")}
            className={`btn-press relative flex h-9 w-9 items-center justify-center rounded-lg transition-colors ${
              activeTab === "settings"
                ? "bg-[var(--bg-canvas)] text-[var(--accent)] ring-1 ring-[var(--border-strong)]"
                : "text-[var(--ink-muted)] hover:bg-[var(--bg-hover)] hover:text-[var(--ink)]"
            }`}
          >
            {activeTab === "settings" && (
              <span className="absolute -left-2.5 h-4 w-0.5 rounded-r bg-[var(--accent)]" />
            )}
            <SettingsIcon strokeWidth={1.65} className="h-4 w-4" />
          </button>
        </div>
      </nav>

      {/* Collapsible Left Session & Projects Drawer */}
      <AnimatePresence initial={false}>
        {!leftHidden && (
          <LeftSessionDrawer
            user={user}
            authEnabled={authEnabled}
            workspaces={workspaces}
            activeWorkspace={activeWorkspace}
            chats={chats}
            activeChatId={activeChatId}
            runningChatIds={runningChatIds}
            chatSearch={chatSearch}
            onChatSearchChange={setChatSearch}
            onCreateChat={(wsId) => createNewChat(wsId)}
            onSelectChat={(chatId) => {
              void selectChat(chatId, { syncWorkspace: true });
              setActiveTab("workbench");
            }}
            onDeleteChat={handleDeleteChat}
            onTogglePinChat={handleTogglePinChat}
            onAssignChatWorkspace={handleAssignChatWorkspace}
            onSwitchWorkspace={(wsId) =>
              handleSwitchWorkspace(wsId, { rebindBlankActiveChat: true })
            }
            onTogglePinWorkspace={handleTogglePinWorkspace}
            onDetachWorkspace={handleDetachWorkspace}
            onRevealWorkspace={handleRevealWorkspace}
            onOpenWsModal={(mode) => setWsModal({ open: true, mode })}
            onCollapse={() => setLeftHidden(true)}
            onLogout={async () => {
              await api("/api/auth/logout", { method: "POST" });
              window.location.reload();
            }}
            onToast={showToast}
          />
        )}
      </AnimatePresence>

      {/* Center Main Stage (Always flex-1 min-w-0, crisp matte canvas) */}
      <main className="surface-stage flex h-full min-w-0 flex-1 flex-col overflow-hidden">
        {/* Aligned 48px Top Header Bar */}
        <header className="@container/header flex h-12 shrink-0 items-center justify-between gap-2.5 border-b border-[var(--border)] bg-[var(--bg-canvas)] px-3.5">
          <div className="flex min-w-0 flex-1 items-center gap-1.5 overflow-hidden @min-[560px]/header:gap-2">
            <button
              id="btnToggleLeftRail"
              type="button"
              title={leftHidden ? "展开左侧会话栏 (Ctrl+B)" : "收起左侧会话栏 (Ctrl+B)"}
              onClick={() => setLeftHidden((v) => !v)}
              className={`btn-press inline-flex h-8 shrink-0 items-center gap-1.5 whitespace-nowrap rounded-lg px-2 text-[12px] ${
                leftHidden
                  ? "bg-[var(--accent-soft)] font-medium text-[var(--accent)] ring-1 ring-[var(--accent-border)]"
                  : "text-[var(--ink-secondary)] hover:bg-[var(--bg-hover)] hover:text-[var(--ink)]"
              }`}
            >
              <PanelLeft strokeWidth={1.65} className="h-4 w-4 shrink-0" />
              {leftHidden && <span className="hidden @min-[540px]/header:inline">会话栏</span>}
            </button>

            <ProjectPickerPopover
              workspaces={workspaces}
              activeWorkspace={activeWorkspace}
              onSelectWorkspace={(wsId) =>
                handleSwitchWorkspace(wsId, { rebindBlankActiveChat: true })
              }
              onTogglePinWorkspace={handleTogglePinWorkspace}
              onDetachWorkspace={handleDetachWorkspace}
              onRevealWorkspace={handleRevealWorkspace}
              onCopyWorkspacePath={async (p) => {
                const ok = await copyTextToClipboard(p);
                showToast(ok ? "已复制项目根目录地址" : "复制失败");
              }}
              onOpenWsModal={(mode) => setWsModal({ open: true, mode })}
              variant="header"
              align="left"
              triggerId="headerProjectPickerTrigger"
              popoverId="headerProjectPickerPopover"
            />

            <span className="min-w-0 flex-1 truncate text-[14px] font-semibold text-[var(--ink)]">
              {activeTab === "workbench"
                ? activeChatTitle
                : activeTab === "settings"
                  ? `设置 · ${
                      SETTINGS_NAV_GROUPS.flatMap((g) => g.items).find((x) => x.id === settingsSection)?.label ||
                      "设置中心"
                    }`
                  : NAV_ITEMS.find((n) => n.id === activeTab)?.label}
            </span>
          </div>

          <div className="flex shrink-0 items-center gap-1.5 @min-[560px]/header:gap-2">
            {activeTab === "workbench" && (
              <>
                <div className="inline-flex h-8 shrink-0 items-center whitespace-nowrap rounded-lg border border-[var(--border)] bg-[var(--bg-rail)] p-0.5 text-[12px]">
                  <button
                    type="button"
                    title="自由对话模式"
                    onClick={() => setRunMode("chat")}
                    className={`shrink-0 whitespace-nowrap rounded-[6px] px-2 py-1 font-medium transition-colors @min-[560px]/header:px-2.5 ${
                      runMode === "chat"
                        ? "bg-[var(--bg-canvas)] text-[var(--ink)] shadow-xs ring-1 ring-[var(--border)]"
                        : "text-[var(--ink-muted)] hover:text-[var(--ink)]"
                    }`}
                  >
                    <span className="hidden @min-[420px]/header:inline">自由</span>对话
                  </button>
                  <button
                    type="button"
                    title="五阶段闭环求解 (/solve)"
                    onClick={() => setRunMode("solve")}
                    className={`shrink-0 whitespace-nowrap rounded-[6px] px-2 py-1 font-medium transition-colors @min-[560px]/header:px-2.5 ${
                      runMode === "solve"
                        ? "bg-[var(--bg-canvas)] text-[var(--ink)] shadow-xs ring-1 ring-[var(--border)]"
                        : "text-[var(--ink-muted)] hover:text-[var(--ink)]"
                    }`}
                  >
                    五阶段<span className="hidden @min-[680px]/header:inline"> (/solve)</span>
                  </button>
                </div>

                <button
                  id="btnToggleProcess"
                  type="button"
                  title={hideProcess ? "显示思考与工具调用过程" : "隐藏思考与工具调用过程"}
                  onClick={() => setHideProcess((v) => !v)}
                  className={`btn-press inline-flex h-8 shrink-0 items-center gap-1.5 whitespace-nowrap rounded-lg border px-2 text-[12px] font-medium @min-[560px]/header:px-2.5 ${
                    hideProcess
                      ? "border-[var(--accent-border)] bg-[var(--accent-soft)] text-[var(--accent)]"
                      : "border-[var(--border-strong)] bg-[var(--bg-canvas)] text-[var(--ink-secondary)] hover:bg-[var(--bg-subtle)] hover:text-[var(--ink)]"
                  }`}
                >
                  {hideProcess ? (
                    <Eye strokeWidth={1.65} className="h-3.5 w-3.5 shrink-0" />
                  ) : (
                    <EyeOff strokeWidth={1.65} className="h-3.5 w-3.5 shrink-0" />
                  )}
                  <span className="hidden @min-[560px]/header:inline">{hideProcess ? "显示过程" : "隐藏过程"}</span>
                </button>
              </>
            )}

            <button
              type="button"
              title="打开全局命令面板 (Ctrl+K)"
              onClick={() => setPaletteOpen(true)}
              className="btn-press hidden h-8 shrink-0 items-center gap-1.5 whitespace-nowrap rounded-lg border border-[var(--border-strong)] bg-[var(--bg-rail)] px-2 text-[12px] text-[var(--ink-muted)] hover:bg-[var(--bg-subtle)] hover:text-[var(--ink)] @min-[460px]/header:inline-flex"
            >
              <Search strokeWidth={1.65} className="h-3.5 w-3.5 shrink-0" />
              <span className="hidden items-center gap-0.5 @min-[640px]/header:flex">
                <kbd className="keycap">Ctrl</kbd>
                <kbd className="keycap">K</kbd>
              </span>
            </button>

            <button
              id="btnToggleRightRail"
              type="button"
              title={rightHidden ? "展开右侧项目工作区 (Ctrl+Shift+B)" : "收起右侧项目工作区"}
              onClick={() => setRightHidden((v) => !v)}
              className={`btn-press inline-flex h-8 shrink-0 items-center gap-1.5 whitespace-nowrap rounded-lg px-2 text-[12px] ${
                rightHidden
                  ? "bg-[var(--accent-soft)] font-medium text-[var(--accent)] ring-1 ring-[var(--accent-border)]"
                  : "text-[var(--ink-secondary)] hover:bg-[var(--bg-hover)] hover:text-[var(--ink)]"
              }`}
            >
              {rightHidden && (
                <span className="hidden max-w-[96px] truncate @min-[620px]/header:inline">
                  {activeWorkspace?.name || "工作区"}
                </span>
              )}
              <PanelRight strokeWidth={1.65} className="h-4 w-4 shrink-0" />
            </button>
          </div>
        </header>

        {/* Active Panel Body */}
        <div className="min-h-0 flex-1 overflow-hidden">
          {activeTab === "workbench" && (
            <ChatWorkbench
              chatId={activeChatId}
              entries={entries}
              runMode={runMode}
              streaming={streaming}
              hideProcess={hideProcess}
              promptText={promptText}
              onPromptTextChange={setPromptText}
              pendingImages={pendingImages}
              onUploadImages={handleUploadImages}
              onRemoveImage={(idx) => setPendingImages((prev) => prev.filter((_, i) => i !== idx))}
              pendingFiles={pendingFiles}
              uploadingFiles={uploadingFiles}
              onUploadFiles={handleUploadFiles}
              onRemoveFile={(idx) => setPendingFiles((prev) => prev.filter((_, i) => i !== idx))}
              allCommands={allCommands}
              onSend={handleSend}
              onCancel={() => requestCancelRun("user_cancel")}
              onQueueMessage={handleQueueMessage}
              queuedMessages={queuedMessages}
              onInsertQueuedNow={handleInsertQueuedNow}
              onEditQueued={handleEditQueued}
              onCancelQueued={handleCancelQueued}
              taskSteps={taskSteps}
              onDismissTaskSteps={() => {
                const targetChatId = activeChatIdRef.current;
                if (targetChatId) {
                  updateChatRuntime(targetChatId, (prev) => ({ ...prev, taskSteps: [] }));
                }
              }}
              backgroundJobs={backgroundJobs}
              onCancelBackgroundJob={handleCancelBackgroundJob}
              onDismissBackgroundJob={handleDismissBackgroundJob}
              onQuickSlashAction={handleQuickSlashAction}
              modelEntries={modelEntries}
              activeModelKey={activeModelKey}
              modelPrefs={modelPrefs}
              onSelectModel={(k) => {
                setActiveModelKey(k);
                setModelPrefs((prev) => {
                  persistPrefs(k, prev);
                  return prev;
                });
              }}
              onSelectEffort={(k, eff) => {
                setModelPrefs((prev) => {
                  const next = { ...prev, [k]: { ...(prev[k] || {}), effort: eff } };
                  persistPrefs(k, next);
                  return next;
                });
              }}
              onSelectContext={(k, tokens) => {
                setModelPrefs((prev) => {
                  const next = {
                    ...prev,
                    [k]: { ...(prev[k] || {}), context_window: tokens },
                  };
                  persistPrefs(k, next);
                  return next;
                });
              }}
              effectivePermissionMode={
                activeWorkspace?.effective_permission_mode || defaultPermissionMode
              }
              defaultPermissionMode={defaultPermissionMode}
              permissionSource={activeWorkspace?.permission_source || "settings"}
              activeWorkspaceName={activeWorkspace?.name}
              onSelectWorkspacePermission={handleSelectWorkspacePermission}
              onSetGlobalDefaultPermission={handleSetGlobalDefaultPermission}
              onResetWorkspacePermission={handleResetWorkspacePermission}
              enabledMcps={enabledMcps}
              onToggleMcp={handleToggleMcp}
              mcpStatuses={(dashboard?.mcp_servers as McpServerStatusItem[]) || []}
              executionMode={executionMode}
              onSelectExecutionMode={handleSelectExecutionMode}
              targetAgent={targetAgent}
              onSelectTargetAgent={handleSelectTargetAgent}
              onOpenWorkspaceModal={() => setWsModal({ open: true, mode: "attach" })}
              onSwitchTab={navigateToTab}
              onOpenFileLink={handleOpenFileLink}
              onSubmitUserOptions={handleSubmitUserOptions}
              onToast={showToast}
            />
          )}

          {activeTab === "files" && (
            <CodeEditorPanel
              relPath={openFileRelPath}
              content={editorContent}
              dirty={editorContent !== editorSavedContent}
              dark={dark}
              statusText={editorStatus}
              onChange={setEditorContent}
              onSave={saveOpenFile}
              onSendToChat={() => {
                if (!openFileRelPath) return;
                setActiveTab("workbench");
                setPromptText(
                  `请帮我分析项目文件 \`${openFileRelPath}\`：\n\`\`\`\n${editorContent.slice(0, 6000)}\n\`\`\`\n`
                );
              }}
            />
          )}

          {activeTab === "terminal" && <TerminalPanel cwd={termCwd} onCwdChange={setTermCwd} />}

          {activeTab === "browser" && (
            <BrowserPanel
              initialUrl={browserQuickUrl}
              onFeedAgent={(txt) => {
                setActiveTab("workbench");
                setPromptText(txt);
              }}
            />
          )}

          {activeTab === "runs" && <RunsPanel runs={dashboard.runs || []} onRefresh={loadDashboard} />}

          {activeTab === "papers" && (
            <PapersPanel
              diagrams={dashboard.diagrams || []}
              manuscripts={dashboard.manuscripts || []}
              onRefresh={loadDashboard}
              onStartPaperDraft={(venueId, label) => {
                setActiveTab("workbench");
                setPromptText(
                  `请交给 PaperWriter 按 ${label}（${venueId}）模板初始化论文工程并整理撰写与编译：`
                );
              }}
              onPreviewFile={(absPath) => handleOpenFileLink({ target: absPath })}
            />
          )}

          {activeTab === "rag" && (
            <RagPanel
              onUploaded={loadDashboard}
              onToast={showToast}
              onPreviewFile={handleOpenFileLink}
              activePreviewPath={rightMode === "preview" && !rightHidden ? activePreviewPath : null}
            />
          )}

          {activeTab === "settings" && (
            <SettingsCenter
              section={settingsSection}
              onSelectSection={openSettingsSection}
              appearance={appearance}
              isDarkResolved={dark}
              onChangeAppearance={handleUpdateAppearance}
              onResetAppearance={handleResetAppearance}
              defaultPermissionMode={defaultPermissionMode}
              onSetGlobalDefaultPermission={handleSetGlobalDefaultPermission}
              hideProcess={hideProcess}
              onToggleHideProcess={() => setHideProcess((v) => !v)}
              runMode={runMode}
              onChangeRunMode={setRunMode}
              executionMode={executionMode}
              onChangeExecutionMode={handleSelectExecutionMode}
              targetAgent={targetAgent}
              onChangeTargetAgent={handleSelectTargetAgent}
              models={models}
              modelPresets={modelPresets}
              kernelDefault={kernelDefault}
              onRefreshModels={loadModels}
              onSelectActiveModel={(cid) => {
                setActiveModelKey(cid);
                persistPrefs(cid, modelPrefs);
              }}
              plugins={plugins}
              onRefreshPlugins={() => {
                loadPlugins();
                loadSlashCommands();
              }}
              onUseSkill={(name) => {
                setActiveTab("workbench");
                setPromptText(`/skill ${name} `);
              }}
              onUsePlugin={(pid) => {
                setActiveTab("workbench");
                setPromptText(`/plugin ${pid} `);
              }}
              dashboard={dashboard}
              onRefreshDashboard={loadDashboard}
              onToast={showToast}
            />
          )}
        </div>
      </main>

      {/* Collapsible Right Project Workspace & Universal Document Preview Glass Island */}
      <AnimatePresence initial={false}>
        {!rightHidden && (
          <RightWorkspaceRail
            key="rightWorkspaceIsland"
            mode={rightMode}
            onModeChange={setRightMode}
            workspaces={workspaces}
            activeWorkspace={activeWorkspace}
            defaultPermissionMode={defaultPermissionMode}
            onSelectWorkspacePermission={handleSelectWorkspacePermission}
            onSetGlobalDefaultPermission={handleSetGlobalDefaultPermission}
            onResetWorkspacePermission={handleResetWorkspacePermission}
            treeRelPath={treeRelPath}
            treeAbsPath={treeAbsPath}
            entries={treeEntries}
            openFileRelPath={openFileRelPath}
            onSwitchWorkspace={(wsId) =>
              handleSwitchWorkspace(wsId, { rebindBlankActiveChat: true })
            }
            onTogglePinWorkspace={handleTogglePinWorkspace}
            onDetachWorkspace={handleDetachWorkspace}
            onRevealWorkspace={handleRevealWorkspace}
            onOpenWsModal={(mode) => setWsModal({ open: true, mode })}
            onRefreshTree={() => loadTree(treeRelPath)}
            onTreeGoUp={() => {
              if (!treeRelPath) return;
              const parts = treeRelPath.split("/");
              parts.pop();
              loadTree(parts.join("/"));
            }}
            onEnterDir={(rel) => loadTree(rel)}
            onOpenFile={handleTreeOpenFile}
            onPromptNew={promptNewFileOrDir}
            onCollapse={() => setRightHidden(true)}
            previewTabs={previewTabs}
            activePreviewPath={activePreviewPath}
            previewLoading={previewLoading}
            previewError={previewError}
            onSelectPreviewTab={(p) => setActivePreviewPath(p)}
            onClosePreviewTab={handleClosePreviewTab}
            onOpenInEditor={openWorkspaceFile}
            onOpenFileLink={handleOpenFileLink}
            onChangePdfPage={handleChangePdfPage}
            onInsertPathToPrompt={(pathText) => {
              setPromptText((prev) => (prev.trim() ? `${prev.trimEnd()} ${pathText} ` : `${pathText} `));
              setActiveTab("workbench");
              showToast("已将路径插入到对话框");
            }}
            onEntriesMutated={({ deleted, renamed }) => {
              if (deleted && deleted.length > 0) {
                const isDeletedPath = (p: string | null | undefined) =>
                  Boolean(
                    p &&
                      deleted.some(
                        (d) => p === d || p.startsWith(`${d}/`) || p.replace(/\\/g, "/").endsWith(`/${d}`)
                      )
                  );
                if (isDeletedPath(openFileRelPath)) {
                  setOpenFileRelPath(null);
                  setEditorContent("");
                  setEditorSavedContent("");
                  setEditorStatus("");
                }
                setPreviewTabs((prev) => {
                  const next = prev.filter((t) => !isDeletedPath(t.workspace_rel_path) && !isDeletedPath(t.path));
                  if (activePreviewPath && !next.some((t) => t.path === activePreviewPath)) {
                    setActivePreviewPath(next[0]?.path || null);
                  }
                  return next;
                });
              }
              if (renamed) {
                if (openFileRelPath === renamed.oldPath) {
                  setOpenFileRelPath(renamed.newPath);
                } else if (openFileRelPath && openFileRelPath.startsWith(`${renamed.oldPath}/`)) {
                  setOpenFileRelPath(renamed.newPath + openFileRelPath.slice(renamed.oldPath.length));
                }
                setPreviewTabs((prev) => {
                  const next = prev.filter(
                    (t) =>
                      t.workspace_rel_path !== renamed.oldPath &&
                      !(t.workspace_rel_path && t.workspace_rel_path.startsWith(`${renamed.oldPath}/`))
                  );
                  if (activePreviewPath && !next.some((t) => t.path === activePreviewPath)) {
                    setActivePreviewPath(next[0]?.path || null);
                  }
                  return next;
                });
              }
            }}
            onToast={showToast}
          />
        )}
      </AnimatePresence>

      {/* Global Modals & Command Palette & Toast */}
      <TextContextMenu
        onInsertToPrompt={(snippet) => {
          setPromptText((prev) => (prev.trim() ? `${prev.trimEnd()}\n${snippet}` : snippet));
          setActiveTab("workbench");
          showToast("已将选中内容引用到输入框");
        }}
        onReplacePrompt={(text) => {
          setPromptText(text);
          setActiveTab("workbench");
          showToast("已填入输入框，可直接修改发送");
        }}
        onToast={showToast}
      />
      <CommandPalette open={paletteOpen} onClose={() => setPaletteOpen(false)} actions={paletteActions} />

      <ApprovalModal
        approval={pendingApproval}
        onDecision={async (approved) => {
          const aid = pendingApproval?.approval_id;
          const targetChatId = pendingApproval?.chat_id || activeChatIdRef.current;
          if (targetChatId) {
            updateChatRuntime(targetChatId, (prev) => ({ ...prev, pendingApproval: null }));
          }
          if (!aid) return;
          await api(`/api/approvals/${aid}/decision`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ approved }),
          });
        }}
      />

      <WorkspaceModal
        open={wsModal.open}
        mode={wsModal.mode}
        initialPath={activeWorkspace?.root_path || ""}
        onClose={() => setWsModal((m) => ({ ...m, open: false }))}
        onCompleted={async (newWs) => {
          const seq = ++wsSwitchSeqRef.current;
          const loaded = await loadWorkspaces(seq);
          if (wsSwitchSeqRef.current !== seq) return;
          await loadChats();
          const targetWs = newWs || loaded?.active || activeWorkspaceRef.current;
          if (targetWs && activeChatIdRef.current && isChatBlank(activeChatIdRef.current)) {
            await syncBlankChatToWorkspace(activeChatIdRef.current, targetWs.workspace_id);
          }
          await loadTerminal();
          setRightHidden(false);
          setRightMode("tree");
          showToast(wsModal.mode === "attach" ? "已挂载本机项目目录" : "已创建并切换新项目");
        }}
      />

      <AnimatePresence>
        {toast && (
          <motion.div
            key="workbenchToast"
            initial={{ opacity: 0, y: -8 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: -6 }}
            transition={IOS_SPRING_SNAPPY}
            className="surface-popover pointer-events-none fixed left-1/2 top-4 z-50 -translate-x-1/2 rounded-lg px-4 py-2 text-[13px] font-medium text-[var(--ink)]"
          >
            {toast}
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  );
}
