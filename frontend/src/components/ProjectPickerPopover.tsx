import React, { useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { createPortal } from "react-dom";
import {
  Check,
  ChevronDown,
  Copy,
  ExternalLink,
  Folder,
  FolderOpen,
  FolderPlus,
  Pin,
  PinOff,
  Plus,
  Search,
  X,
} from "lucide-react";
import type { WorkspaceRecord } from "@/types";

interface ProjectPickerPopoverProps {
  workspaces: WorkspaceRecord[];
  activeWorkspace: WorkspaceRecord | null;
  onSelectWorkspace: (wsId: string) => void;
  onTogglePinWorkspace: (wsId: string, pinned: boolean) => void;
  onDetachWorkspace?: (wsId: string) => void;
  onRevealWorkspace?: (wsId: string) => void;
  onCopyWorkspacePath?: (rootPath: string) => void;
  onOpenWsModal: (mode: "attach" | "create") => void;
  variant?: "rail" | "header";
  align?: "left" | "right";
  triggerId?: string;
  popoverId?: string;
}

export const ProjectPickerPopover: React.FC<ProjectPickerPopoverProps> = ({
  workspaces,
  activeWorkspace,
  onSelectWorkspace,
  onTogglePinWorkspace,
  onDetachWorkspace,
  onRevealWorkspace,
  onCopyWorkspacePath,
  onOpenWsModal,
  variant = "rail",
  align = "left",
  triggerId,
  popoverId = "projectPickerPopover",
}) => {
  const [open, setOpen] = useState(false);
  const [query, setQuery] = useState("");
  const [activeIdx, setActiveIdx] = useState(0);
  const triggerRef = useRef<HTMLButtonElement | null>(null);
  const popoverRef = useRef<HTMLDivElement | null>(null);
  const searchInputRef = useRef<HTMLInputElement | null>(null);
  const [pos, setPos] = useState<{ left: number; top: number; width: number }>({
    left: 0,
    top: 0,
    width: 280,
  });

  const sortedWorkspaces = useMemo(() => {
    const q = query.trim().toLowerCase();
    const list = q
      ? workspaces.filter(
          (w) =>
            w.name.toLowerCase().includes(q) ||
            w.root_path.toLowerCase().includes(q)
        )
      : workspaces;
    return [...list].sort((a, b) => {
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
  }, [workspaces, query]);

  useEffect(() => {
    setActiveIdx(0);
  }, [query, open]);

  useEffect(() => {
    if (!open) return;
    const t = window.setTimeout(() => searchInputRef.current?.focus(), 16);
    const onMouseDown = (e: MouseEvent) => {
      const target = e.target as Node;
      if (popoverRef.current?.contains(target)) return;
      if (triggerRef.current?.contains(target)) return;
      setOpen(false);
    };
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") setOpen(false);
    };
    const onResize = () => setOpen(false);
    window.addEventListener("mousedown", onMouseDown, true);
    window.addEventListener("keydown", onKeyDown);
    window.addEventListener("resize", onResize);
    return () => {
      window.clearTimeout(t);
      window.removeEventListener("mousedown", onMouseDown, true);
      window.removeEventListener("keydown", onKeyDown);
      window.removeEventListener("resize", onResize);
    };
  }, [open]);

  useLayoutEffect(() => {
    if (!open || !triggerRef.current) return;
    const rect = triggerRef.current.getBoundingClientRect();
    const popWidth = Math.max(276, Math.min(320, rect.width + 64));
    const margin = 8;
    const estHeight = Math.min(440, 128 + Math.max(1, sortedWorkspaces.length) * 38);
    let left = align === "right" ? rect.right - popWidth : rect.left;
    left = Math.max(margin, Math.min(left, window.innerWidth - popWidth - margin));
    let top = rect.bottom + 6;
    if (top + estHeight > window.innerHeight - margin && rect.top - estHeight - 6 > margin) {
      top = rect.top - estHeight - 6;
    }
    setPos({ left, top, width: popWidth });
  }, [open, align, sortedWorkspaces.length]);

  const handleSelect = (wsId: string) => {
    setOpen(false);
    setQuery("");
    if (wsId !== activeWorkspace?.workspace_id) {
      onSelectWorkspace(wsId);
    }
  };

  const handleSearchKeyDown = (e: React.KeyboardEvent<HTMLInputElement>) => {
    if (e.key === "ArrowDown") {
      e.preventDefault();
      setActiveIdx((i) => (sortedWorkspaces.length ? (i + 1) % sortedWorkspaces.length : 0));
    } else if (e.key === "ArrowUp") {
      e.preventDefault();
      setActiveIdx((i) =>
        sortedWorkspaces.length ? (i - 1 + sortedWorkspaces.length) % sortedWorkspaces.length : 0
      );
    } else if (e.key === "Enter" && sortedWorkspaces[activeIdx]) {
      e.preventDefault();
      handleSelect(sortedWorkspaces[activeIdx].workspace_id);
    }
  };

  const isHeader = variant === "header";

  return (
    <>
      <button
        id={triggerId}
        ref={triggerRef}
        type="button"
        title={activeWorkspace ? `${activeWorkspace.name}\n${activeWorkspace.root_path}` : "选择项目目录"}
        onClick={() => setOpen((v) => !v)}
        className={
          isHeader
            ? `btn-press inline-flex h-8 min-w-0 max-w-[130px] shrink items-center gap-1.5 whitespace-nowrap rounded-lg border px-2 text-[12.5px] font-medium transition-colors @min-[560px]/header:max-w-[180px] @min-[560px]/header:px-2.5 @min-[760px]/header:max-w-[220px] ${
                open
                  ? "border-[var(--accent)] bg-[var(--accent-soft)] text-[var(--accent)]"
                  : "border-[var(--border-strong)] bg-[var(--bg-rail)] text-[var(--ink)] hover:bg-[var(--bg-subtle)]"
              }`
            : `btn-press flex h-8 min-w-0 flex-1 items-center justify-between gap-2 rounded-lg border px-2.5 text-left text-[13px] transition-colors ${
                open
                  ? "border-[var(--accent)] bg-[var(--bg-canvas)] text-[var(--ink)] ring-1 ring-[var(--accent-border)]"
                  : "border-[var(--border-strong)] bg-[var(--bg-canvas)] text-[var(--ink)] hover:bg-[var(--bg-subtle)]"
              }`
        }
      >
        <span className="flex min-w-0 items-center gap-1.5 truncate">
          <Folder strokeWidth={1.65} className="h-3.5 w-3.5 shrink-0 text-[var(--ink-secondary)]" />
          <span className="truncate">{activeWorkspace?.name || "选择项目目录"}</span>
          {activeWorkspace?.is_pinned && (
            <Pin strokeWidth={1.75} className="h-3 w-3 shrink-0 text-[var(--accent)]" />
          )}
        </span>
        <ChevronDown
          strokeWidth={1.65}
          className={`h-3.5 w-3.5 shrink-0 text-[var(--ink-muted)] transition-transform ${
            open ? "rotate-180" : ""
          }`}
        />
      </button>

      {open &&
        createPortal(
          <div
            id={popoverId}
            ref={popoverRef}
            style={{ left: pos.left, top: pos.top, width: pos.width }}
            className="surface-popover fixed z-[88] overflow-hidden rounded-2xl shadow-xl"
          >
            {/* Top Search Projects Input */}
            <div className="flex items-center gap-2 border-b border-[var(--border)] px-3 py-2.5">
              <Search strokeWidth={1.65} className="h-3.5 w-3.5 shrink-0 text-[var(--ink-muted)]" />
              <input
                ref={searchInputRef}
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                onKeyDown={handleSearchKeyDown}
                placeholder="搜索项目目录..."
                className="w-full border-none bg-transparent text-[13px] text-[var(--ink)] outline-none placeholder:text-[var(--ink-muted)]"
              />
              {query && (
                <button
                  type="button"
                  onClick={() => setQuery("")}
                  className="rounded p-0.5 text-[var(--ink-muted)] hover:bg-[var(--bg-hover)] hover:text-[var(--ink)]"
                >
                  <X className="h-3 w-3" />
                </button>
              )}
            </div>

            {/* Project Rows */}
            <div className="quiet-scroll max-h-[296px] p-1.5">
              {sortedWorkspaces.length === 0 ? (
                <div className="px-3 py-6 text-center text-[12px] text-[var(--ink-muted)]">
                  未找到匹配的项目目录
                </div>
              ) : (
                sortedWorkspaces.map((w, idx) => {
                  const isActive = w.workspace_id === activeWorkspace?.workspace_id;
                  const isPinned = Boolean(w.is_pinned);
                  const isFocused = idx === activeIdx;
                  return (
                    <div
                      key={w.workspace_id}
                      data-project-picker-item={w.workspace_id}
                      title={w.root_path}
                      onMouseEnter={() => setActiveIdx(idx)}
                      onClick={() => handleSelect(w.workspace_id)}
                      className={`group flex cursor-pointer items-center justify-between gap-2 rounded-lg px-2.5 py-2 text-[13px] transition-colors ${
                        isFocused
                          ? "bg-[var(--bg-hover)] text-[var(--ink)]"
                          : "text-[var(--ink)] hover:bg-[var(--bg-hover)]"
                      }`}
                    >
                      <span className="flex min-w-0 flex-1 items-center gap-2">
                        {isActive ? (
                          <FolderOpen
                            strokeWidth={1.65}
                            className="h-4 w-4 shrink-0 text-[var(--accent)]"
                          />
                        ) : (
                          <Folder
                            strokeWidth={1.65}
                            className="h-4 w-4 shrink-0 text-[var(--ink-secondary)]"
                          />
                        )}
                        <span className={`truncate ${isActive ? "font-medium" : ""}`}>
                          {w.name}
                        </span>
                      </span>

                      <span className="flex shrink-0 items-center gap-0.5">
                        <button
                          type="button"
                          title={isPinned ? "取消置顶该项目" : "置顶该项目目录"}
                          onClick={(e) => {
                            e.stopPropagation();
                            onTogglePinWorkspace(w.workspace_id, !isPinned);
                          }}
                          className={`rounded p-1 transition-opacity hover:bg-[var(--bg-subtle)] ${
                            isPinned
                              ? "text-[var(--accent)] opacity-100"
                              : "text-[var(--ink-muted)] opacity-0 hover:text-[var(--ink)] group-hover:opacity-100"
                          }`}
                        >
                          {isPinned ? (
                            <PinOff strokeWidth={1.65} className="h-3.5 w-3.5" />
                          ) : (
                            <Pin strokeWidth={1.65} className="h-3.5 w-3.5" />
                          )}
                        </button>

                        {onCopyWorkspacePath && (
                          <button
                            type="button"
                            title="复制项目根目录地址"
                            onClick={(e) => {
                              e.stopPropagation();
                              onCopyWorkspacePath(w.root_path);
                            }}
                            className="rounded p-1 text-[var(--ink-muted)] opacity-0 transition-opacity hover:bg-[var(--bg-subtle)] hover:text-[var(--ink)] group-hover:opacity-100"
                          >
                            <Copy strokeWidth={1.65} className="h-3.5 w-3.5" />
                          </button>
                        )}

                        {onRevealWorkspace && (
                          <button
                            type="button"
                            title="在系统文件夹中打开"
                            onClick={(e) => {
                              e.stopPropagation();
                              onRevealWorkspace(w.workspace_id);
                            }}
                            className="rounded p-1 text-[var(--ink-muted)] opacity-0 transition-opacity hover:bg-[var(--bg-subtle)] hover:text-[var(--ink)] group-hover:opacity-100"
                          >
                            <ExternalLink strokeWidth={1.65} className="h-3.5 w-3.5" />
                          </button>
                        )}

                        {onDetachWorkspace && workspaces.length > 1 && (
                          <button
                            type="button"
                            title="从项目列表移除（不删除磁盘文件）"
                            onClick={(e) => {
                              e.stopPropagation();
                              onDetachWorkspace(w.workspace_id);
                            }}
                            className="rounded p-1 text-[var(--ink-muted)] opacity-0 transition-opacity hover:bg-[var(--danger-soft)] hover:text-[var(--danger)] group-hover:opacity-100"
                          >
                            <X strokeWidth={1.65} className="h-3.5 w-3.5" />
                          </button>
                        )}

                        {isActive && (
                          <Check strokeWidth={1.85} className="ml-0.5 h-4 w-4 text-[var(--accent)]" />
                        )}
                      </span>
                    </div>
                  );
                })
              )}
            </div>

            {/* Bottom Actions Footer */}
            <div className="border-t border-[var(--border)] p-1.5">
              <button
                type="button"
                onClick={() => {
                  setOpen(false);
                  setQuery("");
                  onOpenWsModal("create");
                }}
                className="flex w-full items-center gap-2 rounded-lg px-2.5 py-2 text-left text-[13px] text-[var(--ink)] transition-colors hover:bg-[var(--bg-hover)]"
              >
                <FolderPlus strokeWidth={1.65} className="h-4 w-4 text-[var(--ink-secondary)]" />
                <span>新建项目目录</span>
              </button>
              <button
                type="button"
                onClick={() => {
                  setOpen(false);
                  setQuery("");
                  onOpenWsModal("attach");
                }}
                className="flex w-full items-center gap-2 rounded-lg px-2.5 py-2 text-left text-[13px] text-[var(--ink)] transition-colors hover:bg-[var(--bg-hover)]"
              >
                <Plus strokeWidth={1.65} className="h-4 w-4 text-[var(--ink-secondary)]" />
                <span>插入已有目录</span>
              </button>
            </div>
          </div>,
          document.body
        )}
    </>
  );
};
