import React, { useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { createPortal } from "react-dom";
import { motion } from "motion/react";
import {
  ChevronDown,
  ChevronRight,
  Copy,
  ExternalLink,
  Folder,
  FolderInput,
  FolderOpen,
  FolderPlus,
  Lock,
  LogOut,
  MessageSquare,
  PanelLeftClose,
  Pin,
  PinOff,
  Plus,
  Search,
  Trash2,
  X,
} from "lucide-react";
import { copyTextToClipboard } from "@/lib/clipboard";
import { IOS_SPRING_SNAPPY } from "@/lib/motion";
import type { ChatSummary, UserInfo, WorkspaceRecord } from "@/types";

interface LeftSessionDrawerProps {
  user: UserInfo;
  authEnabled: boolean;
  workspaces: WorkspaceRecord[];
  activeWorkspace: WorkspaceRecord | null;
  chats: ChatSummary[];
  activeChatId: string | null;
  runningChatIds: Record<string, boolean>;
  chatSearch: string;
  onChatSearchChange: (q: string) => void;
  onCreateChat: (workspaceId?: string | null) => void;
  onSelectChat: (chatId: string) => void;
  onDeleteChat: (chatId: string) => void;
  onTogglePinChat: (chatId: string, pinned: boolean) => void;
  onAssignChatWorkspace: (chatId: string, workspaceId: string | null) => void;
  onSwitchWorkspace: (wsId: string) => void;
  onTogglePinWorkspace: (wsId: string, pinned: boolean) => void;
  onDetachWorkspace: (wsId: string) => void;
  onRevealWorkspace: (wsId: string) => void;
  onOpenWsModal: (mode: "attach" | "create") => void;
  onCollapse: () => void;
  onLogout: () => void;
  onToast: (msg: string) => void;
}

function formatRelativeAge(iso?: string | null): string {
  if (!iso) return "";
  const ts = Date.parse(iso);
  if (!Number.isFinite(ts)) return "";
  const diffSec = Math.max(0, Math.floor((Date.now() - ts) / 1000));
  if (diffSec < 60) return "刚刚";
  const mins = Math.floor(diffSec / 60);
  if (mins < 60) return `${mins}m`;
  const hrs = Math.floor(mins / 60);
  if (hrs < 24) return `${hrs}h`;
  const days = Math.floor(hrs / 24);
  if (days < 30) return `${days}d`;
  const months = Math.floor(days / 30);
  if (months < 12) return `${months}月`;
  return `${Math.floor(months / 12)}年`;
}

interface DrawerCtxMenu {
  x: number;
  y: number;
  kind: "workspace" | "chat";
  workspace?: WorkspaceRecord;
  chat?: ChatSummary;
}

export const LeftSessionDrawer: React.FC<LeftSessionDrawerProps> = ({
  user,
  authEnabled,
  workspaces,
  activeWorkspace,
  chats,
  activeChatId,
  runningChatIds,
  chatSearch,
  onChatSearchChange,
  onCreateChat,
  onSelectChat,
  onDeleteChat,
  onTogglePinChat,
  onAssignChatWorkspace,
  onSwitchWorkspace,
  onTogglePinWorkspace,
  onDetachWorkspace,
  onRevealWorkspace,
  onOpenWsModal,
  onCollapse,
  onLogout,
  onToast,
}) => {
  const [expandedWs, setExpandedWs] = useState<Record<string, boolean>>({});
  const [pinnedCollapsed, setPinnedCollapsed] = useState(false);
  const [ctxMenu, setCtxMenu] = useState<DrawerCtxMenu | null>(null);
  const [menuPos, setMenuPos] = useState<{ left: number; top: number }>({ left: 0, top: 0 });
  const menuRef = useRef<HTMLDivElement | null>(null);
  const [drawerWidth, setDrawerWidth] = useState<number>(() => {
    try {
      const saved = parseInt(localStorage.getItem("dynopt_left_rail_width") || "264", 10);
      if (Number.isFinite(saved) && saved >= 200 && saved <= 480) return saved;
    } catch {}
    return 264;
  });
  const [resizingDrawer, setResizingDrawer] = useState(false);
  const drawerDragRef = useRef<{ x: number; w: number }>({ x: 0, w: 264 });

  useEffect(() => {
    if (!resizingDrawer) return;
    const onMove = (e: MouseEvent) => {
      const delta = e.clientX - drawerDragRef.current.x;
      const maxW = Math.max(260, Math.min(480, Math.floor(window.innerWidth * 0.42)));
      const next = Math.max(200, Math.min(maxW, Math.round(drawerDragRef.current.w + delta)));
      setDrawerWidth(next);
    };
    const onUp = () => setResizingDrawer(false);
    window.addEventListener("mousemove", onMove);
    window.addEventListener("mouseup", onUp);
    return () => {
      window.removeEventListener("mousemove", onMove);
      window.removeEventListener("mouseup", onUp);
    };
  }, [resizingDrawer]);

  useEffect(() => {
    try {
      localStorage.setItem("dynopt_left_rail_width", String(drawerWidth));
    } catch {}
  }, [drawerWidth]);

  // 自动展开当前激活的项目目录
  useEffect(() => {
    if (activeWorkspace?.workspace_id) {
      setExpandedWs((prev) =>
        prev[activeWorkspace.workspace_id] === undefined
          ? { ...prev, [activeWorkspace.workspace_id]: true }
          : prev
      );
    }
  }, [activeWorkspace?.workspace_id]);

  // 菜单关闭与视口防溢出
  useEffect(() => {
    if (!ctxMenu) return;
    const close = () => setCtxMenu(null);
    const onMouseDown = (e: MouseEvent) => {
      if (menuRef.current?.contains(e.target as Node)) return;
      close();
    };
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") close();
    };
    window.addEventListener("mousedown", onMouseDown, true);
    window.addEventListener("keydown", onKeyDown);
    window.addEventListener("resize", close);
    return () => {
      window.removeEventListener("mousedown", onMouseDown, true);
      window.removeEventListener("keydown", onKeyDown);
      window.removeEventListener("resize", close);
    };
  }, [ctxMenu]);

  useLayoutEffect(() => {
    if (!ctxMenu) return;
    const margin = 8;
    const el = menuRef.current;
    const rect = el ? el.getBoundingClientRect() : { width: 220, height: 220 };
    setMenuPos({
      left: Math.max(margin, Math.min(ctxMenu.x, window.innerWidth - rect.width - margin)),
      top: Math.max(margin, Math.min(ctxMenu.y, window.innerHeight - rect.height - margin)),
    });
  }, [ctxMenu]);

  const query = chatSearch.trim().toLowerCase();

  // 排序后的全部项目（置顶项目按置顶时间排在前面，其余严格按创建时间固定，切换激活项绝不跳动）
  const sortedWorkspaces = useMemo(() => {
    return [...workspaces].sort((a, b) => {
      const pa = a.is_pinned ? 1 : 0;
      const pb = b.is_pinned ? 1 : 0;
      if (pa !== pb) return pb - pa;
      if (pa && pb) {
        const ta = a.pinned_at || "";
        const tb = b.pinned_at || "";
        if (ta !== tb) return tb.localeCompare(ta);
      }
      const ca = a.created_at || "";
      const cb = b.created_at || "";
      if (ca !== cb) return ca.localeCompare(cb);
      return a.workspace_id.localeCompare(b.workspace_id);
    });
  }, [workspaces]);

  const workspaceIdsSet = useMemo(() => new Set(workspaces.map((w) => w.workspace_id)), [workspaces]);

  // 按项目分组的会话 + 未归属项目的历史会话
  const { chatsByWorkspace, ungroupedChats, pinnedWorkspaces, pinnedChats } = useMemo(() => {
    const byWs: Record<string, ChatSummary[]> = {};
    const ungrouped: ChatSummary[] = [];
    const matchedChats = query
      ? chats.filter((c) => c.title.toLowerCase().includes(query))
      : chats;

    for (const c of matchedChats) {
      if (c.workspace_id && workspaceIdsSet.has(c.workspace_id)) {
        (byWs[c.workspace_id] ||= []).push(c);
      } else {
        ungrouped.push(c);
      }
    }

    const pWs = sortedWorkspaces.filter(
      (w) =>
        Boolean(w.is_pinned) &&
        (!query || w.name.toLowerCase().includes(query) || w.root_path.toLowerCase().includes(query))
    );
    const pChats = matchedChats.filter((c) => Boolean(c.is_pinned));
    return {
      chatsByWorkspace: byWs,
      ungroupedChats: ungrouped,
      pinnedWorkspaces: pWs,
      pinnedChats: pChats,
    };
  }, [chats, query, sortedWorkspaces, workspaceIdsSet]);

  // 项目区搜索过滤：项目名匹配，或其下有匹配会话时都保留显示
  const visibleWorkspaces = useMemo(() => {
    if (!query) return sortedWorkspaces;
    return sortedWorkspaces.filter(
      (w) =>
        w.name.toLowerCase().includes(query) ||
        w.root_path.toLowerCase().includes(query) ||
        (chatsByWorkspace[w.workspace_id]?.length || 0) > 0
    );
  }, [sortedWorkspaces, query, chatsByWorkspace]);

  const hasPinnedSection = pinnedWorkspaces.length > 0 || pinnedChats.length > 0;

  const handleCopyPath = async (rootPath: string) => {
    const ok = await copyTextToClipboard(rootPath);
    onToast(ok ? "已复制项目根目录地址" : "复制失败");
  };

  const renderChatRow = (c: ChatSummary, opts?: { indented?: boolean; keyPrefix?: string }) => {
    const active = c.chat_id === activeChatId;
    const isRunning = Boolean(runningChatIds[c.chat_id] || c.is_running);
    const isPinned = Boolean(c.is_pinned);
    const age = formatRelativeAge(c.updated_at || c.created_at);

    return (
      <div
        key={`${opts?.keyPrefix || ""}${c.chat_id}`}
        data-chat-id={c.chat_id}
        data-chat-running={isRunning ? "true" : "false"}
        onClick={() => onSelectChat(c.chat_id)}
        onContextMenu={(e) => {
          e.preventDefault();
          setCtxMenu({ x: e.clientX, y: e.clientY, kind: "chat", chat: c });
        }}
        className={`btn-press group flex h-8 cursor-pointer items-center justify-between gap-1.5 rounded-lg pr-1.5 text-[12.5px] transition-colors ${
          opts?.indented ? "pl-7" : "pl-2.5"
        } ${
          active
            ? "bg-[var(--bg-canvas)] font-medium text-[var(--ink)] ring-1 ring-[var(--border-strong)]"
            : "text-[var(--ink-secondary)] hover:bg-[var(--bg-hover)] hover:text-[var(--ink)]"
        }`}
      >
        <span className="flex min-w-0 flex-1 items-center gap-1.5">
          {isRunning && (
            <span
              title="该会话正在运行"
              className="h-1.5 w-1.5 shrink-0 rounded-full bg-[var(--accent)]"
            />
          )}
          <span className="truncate">{c.title}</span>
        </span>

        <span className="flex shrink-0 items-center gap-0.5">
          {age && (
            <span className="font-mono-code text-[11px] text-[var(--ink-muted)] group-hover:hidden">
              {age}
            </span>
          )}
          <button
            type="button"
            title={isPinned ? "取消置顶会话" : "置顶该会话"}
            onClick={(e) => {
              e.stopPropagation();
              onTogglePinChat(c.chat_id, !isPinned);
            }}
            className={`hidden rounded p-1 hover:bg-[var(--bg-subtle)] group-hover:inline-flex ${
              isPinned ? "text-[var(--accent)]" : "text-[var(--ink-muted)] hover:text-[var(--ink)]"
            }`}
          >
            {isPinned ? (
              <PinOff strokeWidth={1.65} className="h-3 w-3" />
            ) : (
              <Pin strokeWidth={1.65} className="h-3 w-3" />
            )}
          </button>
          <button
            type="button"
            title="删除会话"
            onClick={(e) => {
              e.stopPropagation();
              onDeleteChat(c.chat_id);
            }}
            className="hidden rounded p-1 text-[var(--ink-muted)] hover:bg-[var(--danger-soft)] hover:text-[var(--danger)] group-hover:inline-flex"
          >
            <Trash2 strokeWidth={1.65} className="h-3 w-3" />
          </button>
        </span>
      </div>
    );
  };

  return (
    <motion.aside
      id="leftRail"
      key="leftSessionIsland"
      initial={{ opacity: 0, x: -12 }}
      animate={{ opacity: 1, x: 0 }}
      exit={{ opacity: 0, x: -12 }}
      transition={IOS_SPRING_SNAPPY}
      style={{ width: `${drawerWidth}px` }}
      className="surface-panel relative flex h-full shrink-0 flex-col overflow-hidden border-r border-[var(--border)]"
    >
      {/* Right draggable resize handle for left drawer width */}
      <div
        id="leftRailResizeHandle"
        title="左右拖动调整左侧栏宽度（双击恢复默认）"
        onMouseDown={(e) => {
          e.preventDefault();
          drawerDragRef.current = { x: e.clientX, w: drawerWidth };
          setResizingDrawer(true);
        }}
        onDoubleClick={() => setDrawerWidth(264)}
        className={`absolute bottom-0 right-0 top-0 z-30 w-1.5 cursor-col-resize transition-colors ${
          resizingDrawer ? "bg-[var(--accent)]/60" : "hover:bg-[var(--accent)]/40"
        }`}
      />
      {resizingDrawer && <div className="fixed inset-0 z-50 cursor-col-resize" />}
      {/* Top Action Bar: + 新建对话 + 收起侧栏 */}
      <div className="flex h-12 shrink-0 items-center gap-1.5 border-b border-[var(--border)] px-3">
        <button
          type="button"
          title="在当前项目下新建科研会话"
          onClick={() => onCreateChat()}
          className="btn-press flex h-8 flex-1 items-center gap-2 rounded-lg border border-[var(--border-strong)] bg-[var(--bg-canvas)] px-2.5 text-[13px] font-medium text-[var(--ink)] hover:bg-[var(--bg-subtle)]"
        >
          <Plus strokeWidth={1.75} className="h-4 w-4 text-[var(--ink-secondary)]" />
          <span className="truncate">新建对话</span>
        </button>
        <button
          type="button"
          title="收起左侧抽屉"
          onClick={onCollapse}
          className="btn-press flex h-8 w-8 shrink-0 items-center justify-center rounded-lg text-[var(--ink-muted)] hover:bg-[var(--bg-hover)] hover:text-[var(--ink)]"
        >
          <PanelLeftClose strokeWidth={1.65} className="h-4 w-4" />
        </button>
      </div>

      {/* Search Projects & Chats */}
      <div className="px-3 pb-2 pt-2.5">
        <div className="flex h-8 items-center gap-2 rounded-lg border border-[var(--border-strong)] bg-[var(--bg-canvas)] px-2.5 transition-colors focus-within:border-[var(--accent)]">
          <Search strokeWidth={1.65} className="h-3.5 w-3.5 shrink-0 text-[var(--ink-muted)]" />
          <input
            value={chatSearch}
            onChange={(e) => onChatSearchChange(e.target.value)}
            placeholder="搜索项目或会话..."
            className="w-full border-none bg-transparent text-[12.5px] text-[var(--ink)] outline-none placeholder:text-[var(--ink-muted)]"
          />
          {chatSearch && (
            <button
              type="button"
              onClick={() => onChatSearchChange("")}
              className="rounded p-0.5 text-[var(--ink-muted)] hover:text-[var(--ink)]"
            >
              <X className="h-3 w-3" />
            </button>
          )}
        </div>
      </div>

      {/* Scrollable Body: Pinned + Projects Tree + Ungrouped Chats */}
      <div className="quiet-scroll flex-1 space-y-3 px-2 pb-3 pt-1">
        {/* Section 1: 已置顶 (置顶项目 + 置顶会话) */}
        {hasPinnedSection && (
          <section id="leftPinnedSection" className="space-y-0.5">
            <button
              type="button"
              onClick={() => setPinnedCollapsed((v) => !v)}
              className="flex w-full items-center justify-between rounded-md px-2 py-1 text-[11.5px] font-medium text-[var(--ink-muted)] hover:text-[var(--ink-secondary)]"
            >
              <span className="flex items-center gap-1">
                <Pin strokeWidth={1.75} className="h-3 w-3 text-[var(--accent)]" />
                <span>已置顶</span>
                <span className="font-mono-code text-[10.5px] opacity-75">
                  ({pinnedWorkspaces.length + pinnedChats.length})
                </span>
              </span>
              {pinnedCollapsed ? (
                <ChevronRight className="h-3 w-3" />
              ) : (
                <ChevronDown className="h-3 w-3" />
              )}
            </button>

            {!pinnedCollapsed && (
              <div className="space-y-0.5">
                {pinnedWorkspaces.map((w) => {
                  const isActive = w.workspace_id === activeWorkspace?.workspace_id;
                  return (
                    <div
                      key={`pin_ws_${w.workspace_id}`}
                      title={`置顶项目：${w.root_path}`}
                      onClick={() => {
                        onSwitchWorkspace(w.workspace_id);
                        setExpandedWs((prev) => ({ ...prev, [w.workspace_id]: true }));
                      }}
                      onContextMenu={(e) => {
                        e.preventDefault();
                        setCtxMenu({ x: e.clientX, y: e.clientY, kind: "workspace", workspace: w });
                      }}
                      className={`btn-press group flex h-8 cursor-pointer items-center justify-between gap-1.5 rounded-lg px-2.5 text-[12.5px] transition-colors ${
                        isActive
                          ? "bg-[var(--accent-soft)] font-medium text-[var(--accent)]"
                          : "text-[var(--ink)] hover:bg-[var(--bg-hover)]"
                      }`}
                    >
                      <span className="flex min-w-0 flex-1 items-center gap-2">
                        {isActive ? (
                          <FolderOpen strokeWidth={1.65} className="h-3.5 w-3.5 shrink-0 text-[var(--accent)]" />
                        ) : (
                          <Folder strokeWidth={1.65} className="h-3.5 w-3.5 shrink-0 text-[var(--ink-secondary)]" />
                        )}
                        <span className="truncate">{w.name}</span>
                      </span>
                      <span className="flex shrink-0 items-center gap-0.5">
                        <button
                          type="button"
                          title="在该项目下新建对话"
                          onClick={(e) => {
                            e.stopPropagation();
                            onCreateChat(w.workspace_id);
                          }}
                          className="hidden rounded p-1 text-[var(--ink-muted)] hover:bg-[var(--bg-subtle)] hover:text-[var(--ink)] group-hover:inline-flex"
                        >
                          <Plus strokeWidth={1.75} className="h-3 w-3" />
                        </button>
                        <button
                          type="button"
                          title="取消置顶该项目"
                          onClick={(e) => {
                            e.stopPropagation();
                            onTogglePinWorkspace(w.workspace_id, false);
                          }}
                          className="rounded p-1 text-[var(--accent)] hover:bg-[var(--bg-subtle)]"
                        >
                          <PinOff strokeWidth={1.65} className="h-3 w-3" />
                        </button>
                      </span>
                    </div>
                  );
                })}

                {pinnedChats.map((c) => renderChatRow(c, { keyPrefix: "pin_chat_" }))}
              </div>
            )}
          </section>
        )}

        {/* Section 2: 项目目录 (Projects) */}
        <section id="leftProjectsSection" className="space-y-0.5">
          <div className="flex items-center justify-between px-2 py-1">
            <span className="text-[11.5px] font-medium text-[var(--ink-muted)]">
              项目目录
            </span>
            <div className="flex items-center gap-0.5">
              <button
                type="button"
                title="插入已有项目目录"
                onClick={() => onOpenWsModal("attach")}
                className="rounded p-1 text-[var(--ink-muted)] hover:bg-[var(--bg-hover)] hover:text-[var(--ink)]"
              >
                <Plus strokeWidth={1.75} className="h-3.5 w-3.5" />
              </button>
              <button
                type="button"
                title="新建项目目录"
                onClick={() => onOpenWsModal("create")}
                className="rounded p-1 text-[var(--ink-muted)] hover:bg-[var(--bg-hover)] hover:text-[var(--ink)]"
              >
                <FolderPlus strokeWidth={1.65} className="h-3.5 w-3.5" />
              </button>
            </div>
          </div>

          {visibleWorkspaces.length === 0 ? (
            <div className="px-2.5 py-2 text-[12px] text-[var(--ink-muted)]">
              暂无匹配的项目目录
            </div>
          ) : (
            <div className="space-y-0.5">
              {visibleWorkspaces.map((w) => {
                const isActive = w.workspace_id === activeWorkspace?.workspace_id;
                const isPinned = Boolean(w.is_pinned);
                const wsChats = chatsByWorkspace[w.workspace_id] || [];
                const isExpanded = Boolean(query) || Boolean(expandedWs[w.workspace_id]);

                return (
                  <div key={w.workspace_id} data-left-project-id={w.workspace_id}>
                    <div
                      title={w.root_path}
                      onClick={() => {
                        if (!isActive) {
                          onSwitchWorkspace(w.workspace_id);
                          setExpandedWs((prev) => ({ ...prev, [w.workspace_id]: true }));
                        } else {
                          setExpandedWs((prev) => ({ ...prev, [w.workspace_id]: !prev[w.workspace_id] }));
                        }
                      }}
                      onContextMenu={(e) => {
                        e.preventDefault();
                        setCtxMenu({ x: e.clientX, y: e.clientY, kind: "workspace", workspace: w });
                      }}
                      className={`btn-press group flex h-8 cursor-pointer items-center justify-between gap-1.5 rounded-lg px-2 text-[13px] transition-colors ${
                        isActive
                          ? "bg-[var(--bg-canvas)] font-medium text-[var(--ink)] ring-1 ring-[var(--border-strong)]"
                          : "text-[var(--ink-secondary)] hover:bg-[var(--bg-hover)] hover:text-[var(--ink)]"
                      }`}
                    >
                      <span className="flex min-w-0 flex-1 items-center gap-2">
                        {isExpanded ? (
                          <FolderOpen
                            strokeWidth={1.65}
                            className={`h-4 w-4 shrink-0 ${
                              isActive ? "text-[var(--accent)]" : "text-[var(--ink-secondary)]"
                            }`}
                          />
                        ) : (
                          <Folder
                            strokeWidth={1.65}
                            className={`h-4 w-4 shrink-0 ${
                              isActive ? "text-[var(--accent)]" : "text-[var(--ink-secondary)]"
                            }`}
                          />
                        )}
                        <span className="truncate">{w.name}</span>
                      </span>

                      <span className="flex shrink-0 items-center gap-0.5">
                        {wsChats.length > 0 && !isExpanded && (
                          <span className="mr-0.5 font-mono-code text-[10.5px] text-[var(--ink-muted)] group-hover:hidden">
                            {wsChats.length}
                          </span>
                        )}
                        <button
                          type="button"
                          title={isPinned ? "取消置顶该项目目录" : "置顶该项目目录"}
                          onClick={(e) => {
                            e.stopPropagation();
                            onTogglePinWorkspace(w.workspace_id, !isPinned);
                          }}
                          className={`rounded p-1 transition-opacity hover:bg-[var(--bg-subtle)] ${
                            isPinned
                              ? "text-[var(--accent)] opacity-100"
                              : "hidden text-[var(--ink-muted)] hover:text-[var(--ink)] group-hover:inline-flex"
                          }`}
                        >
                          {isPinned ? (
                            <PinOff strokeWidth={1.65} className="h-3 w-3" />
                          ) : (
                            <Pin strokeWidth={1.65} className="h-3 w-3" />
                          )}
                        </button>
                        <button
                          type="button"
                          title="在该项目下新建对话"
                          onClick={(e) => {
                            e.stopPropagation();
                            setExpandedWs((prev) => ({ ...prev, [w.workspace_id]: true }));
                            onCreateChat(w.workspace_id);
                          }}
                          className="hidden rounded p-1 text-[var(--ink-muted)] hover:bg-[var(--bg-subtle)] hover:text-[var(--ink)] group-hover:inline-flex"
                        >
                          <Plus strokeWidth={1.75} className="h-3.5 w-3.5" />
                        </button>
                      </span>
                    </div>

                    {isExpanded && wsChats.length > 0 && (
                      <div className="mt-0.5 space-y-0.5">
                        {wsChats.map((c) => renderChatRow(c, { indented: true }))}
                      </div>
                    )}
                  </div>
                );
              })}
            </div>
          )}
        </section>

        {/* Section 3: 未归属项目的历史会话 */}
        {ungroupedChats.length > 0 && (
          <section className="space-y-0.5">
            <div className="flex items-center justify-between px-2 py-1 text-[11.5px] font-medium text-[var(--ink-muted)]">
              <span>其他会话</span>
              <span className="font-mono-code text-[10.5px] opacity-75">{ungroupedChats.length}</span>
            </div>
            <div className="space-y-0.5">
              {ungroupedChats.map((c) => renderChatRow(c))}
            </div>
          </section>
        )}
      </div>

      {/* Bottom User Footer */}
      <div className="flex h-11 shrink-0 items-center justify-between border-t border-[var(--border)] px-3 text-[12px]">
        <span className="truncate font-medium text-[var(--ink-secondary)]">{user.username}</span>
        {authEnabled ? (
          <button
            type="button"
            title="退出登录"
            onClick={onLogout}
            className="btn-press inline-flex h-7 items-center gap-1 rounded-md px-2 text-[12px] text-[var(--ink-muted)] hover:bg-[var(--bg-hover)] hover:text-[var(--ink)]"
          >
            <LogOut strokeWidth={1.65} className="h-3.5 w-3.5" />
            <span>退出</span>
          </button>
        ) : (
          <span className="text-[11px] text-[var(--ink-muted)]">本机免密</span>
        )}
      </div>

      {/* Portal Right-Click Context Menu for Left Drawer Projects / Chats */}
      {ctxMenu &&
        createPortal(
          <div
            id="leftDrawerContextMenu"
            ref={menuRef}
            style={{ left: menuPos.left, top: menuPos.top }}
            onContextMenu={(e) => e.preventDefault()}
            className="surface-popover fixed z-[92] w-[220px] rounded-xl p-1.5 shadow-xl"
          >
            {ctxMenu.kind === "workspace" && ctxMenu.workspace ? (
              <>
                <button
                  type="button"
                  onClick={() => {
                    const w = ctxMenu.workspace!;
                    setCtxMenu(null);
                    onSwitchWorkspace(w.workspace_id);
                    setExpandedWs((prev) => ({ ...prev, [w.workspace_id]: true }));
                  }}
                  className="flex w-full items-center gap-2 rounded-lg px-2.5 py-1.5 text-left text-[12.5px] text-[var(--ink)] hover:bg-[var(--bg-hover)]"
                >
                  <FolderOpen className="h-3.5 w-3.5 text-[var(--ink-secondary)]" />
                  <span>切换为当前项目</span>
                </button>
                <button
                  type="button"
                  onClick={() => {
                    const w = ctxMenu.workspace!;
                    setCtxMenu(null);
                    setExpandedWs((prev) => ({ ...prev, [w.workspace_id]: true }));
                    onCreateChat(w.workspace_id);
                  }}
                  className="flex w-full items-center gap-2 rounded-lg px-2.5 py-1.5 text-left text-[12.5px] text-[var(--ink)] hover:bg-[var(--bg-hover)]"
                >
                  <MessageSquare className="h-3.5 w-3.5 text-[var(--ink-secondary)]" />
                  <span>在此项目下新建对话</span>
                </button>
                <button
                  type="button"
                  onClick={() => {
                    const w = ctxMenu.workspace!;
                    setCtxMenu(null);
                    onTogglePinWorkspace(w.workspace_id, !w.is_pinned);
                  }}
                  className="flex w-full items-center gap-2 rounded-lg px-2.5 py-1.5 text-left text-[12.5px] text-[var(--ink)] hover:bg-[var(--bg-hover)]"
                >
                  {ctxMenu.workspace.is_pinned ? (
                    <PinOff className="h-3.5 w-3.5 text-[var(--accent)]" />
                  ) : (
                    <Pin className="h-3.5 w-3.5 text-[var(--ink-secondary)]" />
                  )}
                  <span>{ctxMenu.workspace.is_pinned ? "取消置顶该项目" : "置顶该项目目录"}</span>
                </button>
                <div className="my-1 h-px bg-[var(--border)]" />
                <button
                  type="button"
                  onClick={() => {
                    const p = ctxMenu.workspace!.root_path;
                    setCtxMenu(null);
                    handleCopyPath(p);
                  }}
                  className="flex w-full items-center gap-2 rounded-lg px-2.5 py-1.5 text-left text-[12.5px] text-[var(--ink)] hover:bg-[var(--bg-hover)]"
                >
                  <Copy className="h-3.5 w-3.5 text-[var(--ink-secondary)]" />
                  <span>复制项目根目录地址</span>
                </button>
                <button
                  type="button"
                  onClick={() => {
                    const id = ctxMenu.workspace!.workspace_id;
                    setCtxMenu(null);
                    onRevealWorkspace(id);
                  }}
                  className="flex w-full items-center gap-2 rounded-lg px-2.5 py-1.5 text-left text-[12.5px] text-[var(--ink)] hover:bg-[var(--bg-hover)]"
                >
                  <ExternalLink className="h-3.5 w-3.5 text-[var(--ink-secondary)]" />
                  <span>在系统文件夹中打开</span>
                </button>
                {workspaces.length > 1 && (
                  <>
                    <div className="my-1 h-px bg-[var(--border)]" />
                    <button
                      type="button"
                      onClick={() => {
                        const id = ctxMenu.workspace!.workspace_id;
                        setCtxMenu(null);
                        onDetachWorkspace(id);
                      }}
                      className="flex w-full items-center gap-2 rounded-lg px-2.5 py-1.5 text-left text-[12.5px] text-red-600 hover:bg-red-500/10 dark:text-red-400"
                    >
                      <X className="h-3.5 w-3.5 text-red-500" />
                      <span>从列表移除挂载</span>
                    </button>
                  </>
                )}
              </>
            ) : ctxMenu.kind === "chat" && ctxMenu.chat ? (
              <>
                <button
                  type="button"
                  onClick={() => {
                    const c = ctxMenu.chat!;
                    setCtxMenu(null);
                    onTogglePinChat(c.chat_id, !c.is_pinned);
                  }}
                  className="flex w-full items-center gap-2 rounded-lg px-2.5 py-1.5 text-left text-[12.5px] text-[var(--ink)] hover:bg-[var(--bg-hover)]"
                >
                  {ctxMenu.chat.is_pinned ? (
                    <PinOff className="h-3.5 w-3.5 text-[var(--accent)]" />
                  ) : (
                    <Pin className="h-3.5 w-3.5 text-[var(--ink-secondary)]" />
                  )}
                  <span>{ctxMenu.chat.is_pinned ? "取消置顶该会话" : "置顶该会话"}</span>
                </button>
                {!ctxMenu.chat.has_messages && activeWorkspace && ctxMenu.chat.workspace_id !== activeWorkspace.workspace_id && (
                  <button
                    type="button"
                    onClick={() => {
                      const c = ctxMenu.chat!;
                      setCtxMenu(null);
                      onAssignChatWorkspace(c.chat_id, activeWorkspace.workspace_id);
                    }}
                    className="flex w-full items-center gap-2 rounded-lg px-2.5 py-1.5 text-left text-[12.5px] text-[var(--ink)] hover:bg-[var(--bg-hover)]"
                  >
                    <FolderInput className="h-3.5 w-3.5 text-[var(--ink-secondary)]" />
                    <span className="truncate">归入当前项目（{activeWorkspace.name}）</span>
                  </button>
                )}
                {!ctxMenu.chat.has_messages && ctxMenu.chat.workspace_id && (
                  <button
                    type="button"
                    onClick={() => {
                      const c = ctxMenu.chat!;
                      setCtxMenu(null);
                      onAssignChatWorkspace(c.chat_id, null);
                    }}
                    className="flex w-full items-center gap-2 rounded-lg px-2.5 py-1.5 text-left text-[12.5px] text-[var(--ink)] hover:bg-[var(--bg-hover)]"
                  >
                    <X className="h-3.5 w-3.5 text-[var(--ink-secondary)]" />
                    <span>移出项目分组</span>
                  </button>
                )}
                {ctxMenu.chat.has_messages && (
                  <div
                    title={ctxMenu.chat.workspace_root || "已有消息记录，原项目目录已锁定"}
                    className="flex items-center gap-2 rounded-lg px-2.5 py-1.5 text-[11.5px] text-[var(--ink-muted)]"
                  >
                    <Lock className="h-3.5 w-3.5 shrink-0" />
                    <span className="truncate">已有消息，归属目录已锁定</span>
                  </div>
                )}
                <div className="my-1 h-px bg-[var(--border)]" />
                <button
                  type="button"
                  onClick={() => {
                    const id = ctxMenu.chat!.chat_id;
                    setCtxMenu(null);
                    onDeleteChat(id);
                  }}
                  className="flex w-full items-center gap-2 rounded-lg px-2.5 py-1.5 text-left text-[12.5px] text-red-600 hover:bg-red-500/10 dark:text-red-400"
                >
                  <Trash2 className="h-3.5 w-3.5 text-red-500" />
                  <span>删除会话</span>
                </button>
              </>
            ) : null}
          </div>,
          document.body
        )}
    </motion.aside>
  );
};
