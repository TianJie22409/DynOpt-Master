import React, { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { createPortal } from "react-dom";
import { motion } from "motion/react";
import {
  AlertTriangle,
  BookOpen,
  ClipboardPaste,
  Copy,
  CopyPlus,
  Database,
  Download,
  ExternalLink,
  Eye,
  File,
  FileArchive,
  FileCode2,
  FileJson,
  FilePlus2,
  FileSpreadsheet,
  FileText,
  Folder,
  FolderOpen,
  FolderPlus,
  FolderTree,
  FolderUp,
  Image as ImageIcon,
  Link2,
  MessageSquarePlus,
  PanelRightClose,
  Pencil,
  Plus,
  Presentation,
  RefreshCw,
  Scissors,
  Trash2,
  Type,
  X,
} from "lucide-react";
import { LocalPermissionsPicker } from "@/components/LocalPermissionsPicker";
import { ProjectPickerPopover } from "@/components/ProjectPickerPopover";
import { SidebarFileViewer } from "@/components/SidebarFileViewer";
import { api } from "@/lib/api";
import { IOS_SPRING_SNAPPY } from "@/lib/motion";
import type { FileLinkRequest, PermissionMode, SidebarPreviewDoc, TreeEntry, WorkspaceRecord } from "@/types";

interface ClipboardState {
  mode: "copy" | "cut";
  workspaceId: string;
  items: Array<{ rel_path: string; name: string; is_dir: boolean }>;
}

interface ContextMenuState {
  x: number;
  y: number;
  kind: "entries" | "background";
  targetEntry: TreeEntry | null;
  selectedEntries: TreeEntry[];
}

interface RightWorkspaceRailProps {
  mode: "tree" | "preview";
  onModeChange: (m: "tree" | "preview") => void;
  workspaces: WorkspaceRecord[];
  activeWorkspace: WorkspaceRecord | null;
  defaultPermissionMode: PermissionMode;
  onSelectWorkspacePermission: (mode: PermissionMode) => Promise<void> | void;
  onSetGlobalDefaultPermission: (mode: PermissionMode) => Promise<void> | void;
  onResetWorkspacePermission: () => Promise<void> | void;
  treeRelPath: string;
  treeAbsPath?: string;
  entries: TreeEntry[];
  openFileRelPath: string | null;
  onSwitchWorkspace: (wsId: string) => void;
  onTogglePinWorkspace: (wsId: string, pinned: boolean) => void;
  onDetachWorkspace?: (wsId: string) => void;
  onRevealWorkspace?: (wsId: string) => void;
  onOpenWsModal: (mode: "attach" | "create") => void;
  onRefreshTree: () => void;
  onTreeGoUp: () => void;
  onEnterDir: (relPath: string) => void;
  onOpenFile: (relPath: string) => void;
  onPromptNew: (isDir: boolean) => void;
  onCollapse: () => void;
  // Sidebar preview viewer props
  previewTabs: SidebarPreviewDoc[];
  activePreviewPath: string | null;
  previewLoading: boolean;
  previewError: string | null;
  onSelectPreviewTab: (path: string) => void;
  onClosePreviewTab: (path: string) => void;
  onOpenInEditor: (relPath: string) => void;
  onOpenFileLink: (req: FileLinkRequest) => void;
  onChangePdfPage: (path: string, page: number) => void;
  onInsertPathToPrompt?: (text: string) => void;
  onEntriesMutated?: (info: { deleted?: string[]; renamed?: { oldPath: string; newPath: string } }) => void;
  onToast: (msg: string) => void;
}

const BINARY_NON_EDITABLE_RE = /\.(pdf|png|jpe?g|webp|gif|bmp|ico|docx|doc|xlsx|xls|pptx|ppt|zip|tar|gz|tgz|7z|rar|npz|npy|mat|h5|hdf5|pt|pth|sqlite|sqlite3|db|exe|dll|so|dylib)$/i;

function isLikelyTextEditable(name: string): boolean {
  return !BINARY_NON_EDITABLE_RE.test(name);
}

function joinHostPath(rootPath: string | undefined, relPath: string): string {
  const root = (rootPath || "").replace(/[\\/]+$/, "");
  if (!root) return relPath;
  const cleanRel = (relPath || "").replace(/^[/\\]+/, "");
  if (!cleanRel) return root;
  const sep = root.includes("\\") ? "\\" : "/";
  return `${root}${sep}${cleanRel.split("/").join(sep)}`;
}

async function copyTextReliable(text: string): Promise<boolean> {
  if (!text) return false;
  try {
    if (navigator.clipboard && typeof navigator.clipboard.writeText === "function") {
      await navigator.clipboard.writeText(text);
      return true;
    }
  } catch {
    // fallback below
  }
  try {
    const ta = document.createElement("textarea");
    ta.value = text;
    ta.style.position = "fixed";
    ta.style.left = "-9999px";
    ta.style.top = "-9999px";
    document.body.appendChild(ta);
    ta.focus();
    ta.select();
    const ok = document.execCommand("copy");
    document.body.removeChild(ta);
    return ok;
  } catch {
    return false;
  }
}

function fileIcon(name: string, isDir: boolean) {
  if (isDir) return <Folder strokeWidth={1.65} className="h-4 w-4 shrink-0 text-amber-600 dark:text-amber-400" />;
  const lower = name.toLowerCase();
  if (lower.endsWith(".pdf")) {
    return <FileText strokeWidth={1.65} className="h-4 w-4 shrink-0 text-red-600 dark:text-red-400" />;
  }
  if (lower.endsWith(".tex") || lower.endsWith(".sty") || lower.endsWith(".cls") || lower.endsWith(".bst")) {
    return <FileCode2 strokeWidth={1.65} className="h-4 w-4 shrink-0 text-teal-600 dark:text-teal-400" />;
  }
  if (lower.endsWith(".bib") || lower.endsWith(".bbl") || lower.endsWith(".ris")) {
    return <BookOpen strokeWidth={1.65} className="h-4 w-4 shrink-0 text-indigo-600 dark:text-indigo-400" />;
  }
  if (lower.endsWith(".md") || lower.endsWith(".markdown") || lower.endsWith(".docx") || lower.endsWith(".doc")) {
    return <FileText strokeWidth={1.65} className="h-4 w-4 shrink-0 text-sky-600 dark:text-sky-400" />;
  }
  if (lower.endsWith(".pptx") || lower.endsWith(".ppt")) {
    return <Presentation strokeWidth={1.65} className="h-4 w-4 shrink-0 text-orange-600 dark:text-orange-400" />;
  }
  if (
    lower.endsWith(".py") ||
    lower.endsWith(".ipynb") ||
    lower.endsWith(".m") ||
    lower.endsWith(".ts") ||
    lower.endsWith(".tsx") ||
    lower.endsWith(".js") ||
    lower.endsWith(".jsx") ||
    lower.endsWith(".cpp") ||
    lower.endsWith(".c") ||
    lower.endsWith(".h") ||
    lower.endsWith(".sh") ||
    lower.endsWith(".bat") ||
    lower.endsWith(".ps1")
  ) {
    return <FileCode2 strokeWidth={1.65} className="h-4 w-4 shrink-0 text-[var(--accent)]" />;
  }
  if (lower.endsWith(".json") || lower.endsWith(".yaml") || lower.endsWith(".yml") || lower.endsWith(".toml")) {
    return <FileJson strokeWidth={1.65} className="h-4 w-4 shrink-0 text-amber-600 dark:text-amber-400" />;
  }
  if (lower.endsWith(".csv") || lower.endsWith(".tsv") || lower.endsWith(".xlsx") || lower.endsWith(".xls")) {
    return <FileSpreadsheet strokeWidth={1.65} className="h-4 w-4 shrink-0 text-emerald-600 dark:text-emerald-400" />;
  }
  if (
    lower.endsWith(".npz") ||
    lower.endsWith(".npy") ||
    lower.endsWith(".mat") ||
    lower.endsWith(".h5") ||
    lower.endsWith(".hdf5") ||
    lower.endsWith(".pt") ||
    lower.endsWith(".pth") ||
    lower.endsWith(".sqlite") ||
    lower.endsWith(".db")
  ) {
    return <Database strokeWidth={1.65} className="h-4 w-4 shrink-0 text-violet-600 dark:text-violet-400" />;
  }
  if (
    lower.endsWith(".png") ||
    lower.endsWith(".jpg") ||
    lower.endsWith(".jpeg") ||
    lower.endsWith(".svg") ||
    lower.endsWith(".webp") ||
    lower.endsWith(".eps") ||
    lower.endsWith(".gif")
  ) {
    return <ImageIcon strokeWidth={1.65} className="h-4 w-4 shrink-0 text-cyan-600 dark:text-cyan-400" />;
  }
  if (
    lower.endsWith(".aux") ||
    lower.endsWith(".blg") ||
    lower.endsWith(".log") ||
    lower.endsWith(".out") ||
    lower.endsWith(".fls") ||
    lower.endsWith(".fdb_latexmk") ||
    lower.endsWith(".spl") ||
    lower.endsWith(".toc") ||
    lower.endsWith(".synctex.gz") ||
    lower.includes(".tmp.")
  ) {
    return <File strokeWidth={1.5} className="h-4 w-4 shrink-0 text-[var(--ink-muted)] opacity-60" />;
  }
  if (
    lower.endsWith(".zip") ||
    lower.endsWith(".tar") ||
    lower.endsWith(".gz") ||
    lower.endsWith(".tgz") ||
    lower.endsWith(".7z") ||
    lower.endsWith(".rar")
  ) {
    return <FileArchive strokeWidth={1.65} className="h-4 w-4 shrink-0 text-amber-700 dark:text-amber-500" />;
  }
  return <FileText strokeWidth={1.65} className="h-4 w-4 shrink-0 text-[var(--ink-muted)]" />;
}

interface MenuItemBtnProps {
  icon: React.ReactNode;
  label: string;
  shortcut?: string;
  danger?: boolean;
  disabled?: boolean;
  onClick: () => void;
}

const MenuItemBtn: React.FC<MenuItemBtnProps> = ({ icon, label, shortcut, danger, disabled, onClick }) => (
  <button
    type="button"
    disabled={disabled}
    onClick={onClick}
    className={`flex w-full items-center justify-between gap-3 rounded-lg px-2.5 py-1.5 text-left text-[12.5px] transition-colors disabled:cursor-not-allowed disabled:opacity-40 ${
      danger
        ? "text-red-600 hover:bg-red-500/10 dark:text-red-400"
        : "text-[var(--ink)] hover:bg-[var(--bg-hover)]"
    }`}
  >
    <span className="flex min-w-0 items-center gap-2 truncate">
      <span className={danger ? "text-red-500" : "text-[var(--ink-secondary)]"}>{icon}</span>
      <span className="truncate">{label}</span>
    </span>
    {shortcut && (
      <span className="shrink-0 font-mono-code text-[10.5px] text-[var(--ink-muted)]">{shortcut}</span>
    )}
  </button>
);

const MenuDivider: React.FC = () => <div className="my-1 h-px bg-[var(--border)]" />;

export const RightWorkspaceRail: React.FC<RightWorkspaceRailProps> = ({
  mode,
  onModeChange,
  workspaces,
  activeWorkspace,
  defaultPermissionMode,
  onSelectWorkspacePermission,
  onSetGlobalDefaultPermission,
  onResetWorkspacePermission,
  treeRelPath,
  treeAbsPath,
  entries,
  openFileRelPath,
  onSwitchWorkspace,
  onTogglePinWorkspace,
  onDetachWorkspace,
  onRevealWorkspace,
  onOpenWsModal,
  onRefreshTree,
  onTreeGoUp,
  onEnterDir,
  onOpenFile,
  onCollapse,
  previewTabs,
  activePreviewPath,
  previewLoading,
  previewError,
  onSelectPreviewTab,
  onClosePreviewTab,
  onOpenInEditor,
  onOpenFileLink,
  onChangePdfPage,
  onInsertPathToPrompt,
  onEntriesMutated,
  onToast,
}) => {
  const [treeWidth, setTreeWidth] = useState<number>(() => {
    try {
      const saved = parseInt(localStorage.getItem("dynopt_right_tree_width") || "280", 10);
      if (Number.isFinite(saved) && saved >= 220 && saved <= 560) return saved;
    } catch {}
    return 280;
  });
  const [previewWidth, setPreviewWidth] = useState<number>(() => {
    try {
      const saved = parseInt(localStorage.getItem("dynopt_preview_width") || "520", 10);
      if (Number.isFinite(saved) && saved >= 340 && saved <= 920) return saved;
    } catch {}
    return 520;
  });
  const [resizing, setResizing] = useState(false);
  const dragStartRef = useRef<{ x: number; w: number; mode: "tree" | "preview" }>({
    x: 0,
    w: 280,
    mode: "tree",
  });

  // Selection, clipboard, context menu, inline rename, create modal, delete confirm modal
  const [selectedPaths, setSelectedPaths] = useState<string[]>([]);
  const [lastSelectedPath, setLastSelectedPath] = useState<string | null>(null);
  const [clipboard, setClipboard] = useState<ClipboardState | null>(null);
  const [ctxMenu, setCtxMenu] = useState<ContextMenuState | null>(null);
  const [menuPos, setMenuPos] = useState<{ left: number; top: number }>({ left: 0, top: 0 });
  const menuRef = useRef<HTMLDivElement | null>(null);

  const [renamingRelPath, setRenamingRelPath] = useState<string | null>(null);
  const [renameValue, setRenameValue] = useState("");
  const renameInputRef = useRef<HTMLInputElement | null>(null);
  const renameSubmittingRef = useRef(false);

  const [createDialog, setCreateDialog] = useState<{
    open: boolean;
    isDir: boolean;
    parentRel: string;
    value: string;
  }>({ open: false, isDir: false, parentRel: "", value: "" });
  const createInputRef = useRef<HTMLInputElement | null>(null);

  const [deleteConfirm, setDeleteConfirm] = useState<{
    open: boolean;
    items: TreeEntry[];
    busy: boolean;
  }>({ open: false, items: [], busy: false });

  // Clear selection when changing directory or workspace; clear clipboard if workspace changes
  useEffect(() => {
    setSelectedPaths([]);
    setLastSelectedPath(null);
    setRenamingRelPath(null);
    setCtxMenu(null);
  }, [treeRelPath, activeWorkspace?.workspace_id]);

  useEffect(() => {
    if (clipboard && activeWorkspace && clipboard.workspaceId !== activeWorkspace.workspace_id) {
      setClipboard(null);
    }
  }, [activeWorkspace, clipboard]);

  // Clamp context menu within viewport after render
  useLayoutEffect(() => {
    if (!ctxMenu) return;
    const margin = 8;
    const el = menuRef.current;
    const rect = el ? el.getBoundingClientRect() : { width: 236, height: 380 };
    const maxLeft = Math.max(margin, window.innerWidth - rect.width - margin);
    const maxTop = Math.max(margin, window.innerHeight - rect.height - margin);
    setMenuPos({
      left: Math.min(Math.max(margin, ctxMenu.x), maxLeft),
      top: Math.min(Math.max(margin, ctxMenu.y), maxTop),
    });
  }, [ctxMenu]);

  // Close context menu on outside mousedown / Escape / resize
  useEffect(() => {
    if (!ctxMenu) return;
    const onDown = (e: MouseEvent) => {
      if (menuRef.current && menuRef.current.contains(e.target as Node)) return;
      setCtxMenu(null);
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") setCtxMenu(null);
    };
    const onResize = () => setCtxMenu(null);
    window.addEventListener("mousedown", onDown, true);
    window.addEventListener("keydown", onKey);
    window.addEventListener("resize", onResize);
    return () => {
      window.removeEventListener("mousedown", onDown, true);
      window.removeEventListener("keydown", onKey);
      window.removeEventListener("resize", onResize);
    };
  }, [ctxMenu]);

  // Auto-focus & select stem on inline rename
  useEffect(() => {
    if (!renamingRelPath) return;
    const timer = window.setTimeout(() => {
      const inp = renameInputRef.current;
      if (!inp) return;
      inp.focus();
      const val = inp.value;
      const dotIdx = val.lastIndexOf(".");
      if (dotIdx > 0) {
        inp.setSelectionRange(0, dotIdx);
      } else {
        inp.select();
      }
    }, 10);
    return () => window.clearTimeout(timer);
  }, [renamingRelPath]);

  // Auto-focus create modal input
  useEffect(() => {
    if (!createDialog.open) return;
    const timer = window.setTimeout(() => createInputRef.current?.focus(), 20);
    return () => window.clearTimeout(timer);
  }, [createDialog.open]);

  // Resize right rail (both workspace tree mode and document preview mode)
  useEffect(() => {
    if (!resizing) return;
    const onMove = (e: MouseEvent) => {
      const delta = dragStartRef.current.x - e.clientX;
      if (dragStartRef.current.mode === "preview") {
        const maxAllowed = Math.max(340, Math.min(920, window.innerWidth - 420));
        const next = Math.max(340, Math.min(maxAllowed, Math.round(dragStartRef.current.w + delta)));
        setPreviewWidth(next);
      } else {
        const maxAllowed = Math.max(240, Math.min(560, Math.min(Math.floor(window.innerWidth * 0.42), window.innerWidth - 420)));
        const next = Math.max(220, Math.min(maxAllowed, Math.round(dragStartRef.current.w + delta)));
        setTreeWidth(next);
      }
    };
    const onUp = () => setResizing(false);
    window.addEventListener("mousemove", onMove);
    window.addEventListener("mouseup", onUp);
    return () => {
      window.removeEventListener("mousemove", onMove);
      window.removeEventListener("mouseup", onUp);
    };
  }, [resizing]);

  useEffect(() => {
    try {
      localStorage.setItem("dynopt_right_tree_width", String(treeWidth));
    } catch {}
  }, [treeWidth]);

  useEffect(() => {
    try {
      localStorage.setItem("dynopt_preview_width", String(previewWidth));
    } catch {}
  }, [previewWidth]);

  const entryByRel = useMemo(() => {
    const map = new Map<string, TreeEntry>();
    for (const it of entries) map.set(it.rel_path, it);
    return map;
  }, [entries]);

  const selectedEntries = useMemo(
    () => selectedPaths.map((p) => entryByRel.get(p)).filter((x): x is TreeEntry => Boolean(x)),
    [selectedPaths, entryByRel]
  );

  const cutPathSet = useMemo(() => {
    if (!clipboard || clipboard.mode !== "cut") return new Set<string>();
    return new Set(clipboard.items.map((x) => x.rel_path));
  }, [clipboard]);

  const getEntryAbsPath = useCallback(
    (entry: TreeEntry) => entry.abs_path || joinHostPath(activeWorkspace?.root_path, entry.rel_path),
    [activeWorkspace?.root_path]
  );

  const currentDirAbsPath = useMemo(
    () => treeAbsPath || joinHostPath(activeWorkspace?.root_path, treeRelPath),
    [treeAbsPath, activeWorkspace?.root_path, treeRelPath]
  );

  const activeClipboardValid = Boolean(
    clipboard &&
      clipboard.items.length > 0 &&
      activeWorkspace &&
      clipboard.workspaceId === activeWorkspace.workspace_id
  );

  /* ===================== File Operation Handlers ===================== */

  const handleCopyText = useCallback(
    async (text: string, label: string) => {
      const ok = await copyTextReliable(text);
      onToast(ok ? `已复制${label}` : `复制${label}失败，请检查浏览器剪贴板权限`);
    },
    [onToast]
  );

  const handleSetClipboard = useCallback(
    (items: TreeEntry[], clipMode: "copy" | "cut") => {
      if (!activeWorkspace || items.length === 0) return;
      setClipboard({
        mode: clipMode,
        workspaceId: activeWorkspace.workspace_id,
        items: items.map((x) => ({ rel_path: x.rel_path, name: x.name, is_dir: x.is_dir })),
      });
      const verb = clipMode === "cut" ? "剪切" : "复制";
      onToast(
        items.length === 1
          ? `已${verb} ${items[0].name}，可切换到目标目录按 Ctrl+V 或右键粘贴`
          : `已${verb} ${items.length} 个项目，可按 Ctrl+V 或右键粘贴`
      );
    },
    [activeWorkspace, onToast]
  );

  const handlePaste = useCallback(
    async (destDirRel: string) => {
      if (!clipboard || !activeWorkspace || clipboard.workspaceId !== activeWorkspace.workspace_id) {
        onToast("剪贴板为空，请先复制或剪切文件/文件夹");
        return;
      }
      try {
        const res = await api<{ mode: "copy" | "cut"; items: Array<{ dest_rel_path: string; name: string }> }>(
          "/api/workspace/entry/copy",
          {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              src_paths: clipboard.items.map((x) => x.rel_path),
              dest_dir: destDirRel,
              mode: clipboard.mode,
            }),
          }
        );
        if (clipboard.mode === "cut") {
          setClipboard(null);
        }
        await onRefreshTree();
        const count = res.items?.length || clipboard.items.length;
        const targetLabel = destDirRel ? `/${destDirRel}` : "项目根目录";
        onToast(
          clipboard.mode === "cut"
            ? `已移动 ${count} 项到 ${targetLabel}`
            : `已粘贴 ${count} 项到 ${targetLabel}`
        );
      } catch (e: any) {
        onToast(e.message || "粘贴失败");
      }
    },
    [clipboard, activeWorkspace, onRefreshTree, onToast]
  );

  const handleDuplicate = useCallback(
    async (items: TreeEntry[]) => {
      if (items.length === 0) return;
      try {
        const res = await api<{ items: Array<{ name: string }> }>("/api/workspace/entry/copy", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            src_paths: items.map((x) => x.rel_path),
            dest_dir: treeRelPath,
            mode: "copy",
          }),
        });
        await onRefreshTree();
        if (res.items?.length === 1) {
          onToast(`已创建副本 ${res.items[0].name}`);
        } else {
          onToast(`已批量创建 ${res.items?.length || items.length} 个副本`);
        }
      } catch (e: any) {
        onToast(e.message || "创建副本失败");
      }
    },
    [treeRelPath, onRefreshTree, onToast]
  );

  const startInlineRename = useCallback((entry: TreeEntry) => {
    setCtxMenu(null);
    setSelectedPaths([entry.rel_path]);
    setLastSelectedPath(entry.rel_path);
    setRenameValue(entry.name);
    setRenamingRelPath(entry.rel_path);
  }, []);

  const commitInlineRename = useCallback(async () => {
    if (!renamingRelPath || renameSubmittingRef.current) return;
    const origEntry = entryByRel.get(renamingRelPath);
    const trimmed = renameValue.trim();
    if (!origEntry || !trimmed || trimmed === origEntry.name) {
      setRenamingRelPath(null);
      return;
    }
    renameSubmittingRef.current = true;
    try {
      const res = await api<{ old_rel_path: string; new_rel_path: string; name: string }>(
        "/api/workspace/entry/rename",
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ rel_path: renamingRelPath, new_name: trimmed }),
        }
      );
      setRenamingRelPath(null);
      onEntriesMutated?.({ renamed: { oldPath: res.old_rel_path, newPath: res.new_rel_path } });
      await onRefreshTree();
      setSelectedPaths([res.new_rel_path]);
      setLastSelectedPath(res.new_rel_path);
      onToast(`已重命名为 ${res.name}`);
    } catch (e: any) {
      onToast(e.message || "重命名失败");
    } finally {
      renameSubmittingRef.current = false;
    }
  }, [renamingRelPath, renameValue, entryByRel, onEntriesMutated, onRefreshTree, onToast]);

  const requestDeleteEntries = useCallback((items: TreeEntry[]) => {
    if (items.length === 0) return;
    setCtxMenu(null);
    setDeleteConfirm({ open: true, items, busy: false });
  }, []);

  const confirmDeleteEntries = useCallback(async () => {
    if (deleteConfirm.busy || deleteConfirm.items.length === 0) return;
    setDeleteConfirm((prev) => ({ ...prev, busy: true }));
    try {
      const res = await api<{ deleted: string[] }>("/api/workspace/entry/delete", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ rel_paths: deleteConfirm.items.map((x) => x.rel_path) }),
      });
      const deletedList = res.deleted || [];
      setDeleteConfirm({ open: false, items: [], busy: false });
      setSelectedPaths([]);
      setLastSelectedPath(null);
      if (clipboard) {
        const delSet = new Set(deletedList);
        const remaining = clipboard.items.filter((x) => !delSet.has(x.rel_path));
        setClipboard(remaining.length > 0 ? { ...clipboard, items: remaining } : null);
      }
      onEntriesMutated?.({ deleted: deletedList });
      await onRefreshTree();
      onToast(
        deletedList.length === 1
          ? `已删除 ${deletedList[0]}`
          : `已删除 ${deletedList.length} 个项目`
      );
    } catch (e: any) {
      setDeleteConfirm((prev) => ({ ...prev, busy: false }));
      onToast(e.message || "删除失败");
    }
  }, [deleteConfirm, clipboard, onEntriesMutated, onRefreshTree, onToast]);

  const handleRevealInExplorer = useCallback(
    async (relPath: string) => {
      try {
        await api("/api/workspace/entry/reveal", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ rel_path: relPath }),
        });
        onToast("已在系统文件夹中打开并定位");
      } catch (e: any) {
        onToast(e.message || "打开系统文件夹失败");
      }
    },
    [onToast]
  );

  const handleDownloadFile = useCallback(
    (entry: TreeEntry) => {
      if (entry.is_dir) return;
      const url = `/api/workspace/entry/download?rel_path=${encodeURIComponent(entry.rel_path)}`;
      const a = document.createElement("a");
      a.href = url;
      a.download = entry.name;
      document.body.appendChild(a);
      a.click();
      document.body.removeChild(a);
      onToast(`正在下载 ${entry.name}`);
    },
    [onToast]
  );

  const openCreateModal = useCallback((isDir: boolean, parentRel: string) => {
    setCtxMenu(null);
    setCreateDialog({ open: true, isDir, parentRel, value: "" });
  }, []);

  const submitCreateDialog = useCallback(async () => {
    const cleanName = createDialog.value.trim();
    if (!cleanName) return;
    const rel = createDialog.parentRel ? `${createDialog.parentRel}/${cleanName}` : cleanName;
    try {
      await api("/api/workspace/file", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ rel_path: rel, content: "", is_dir: createDialog.isDir }),
      });
      const wasDir = createDialog.isDir;
      setCreateDialog({ open: false, isDir: false, parentRel: "", value: "" });
      await onRefreshTree();
      if (!wasDir) {
        onOpenInEditor(rel);
      }
      onToast(wasDir ? `已新建文件夹 ${cleanName}` : `已新建文件 ${cleanName}`);
    } catch (e: any) {
      onToast(e.message || "创建失败");
    }
  }, [createDialog, onRefreshTree, onOpenInEditor, onToast]);

  /* ===================== Click, ContextMenu & Keyboard ===================== */

  const handleEntryClick = (e: React.MouseEvent, entry: TreeEntry) => {
    if (renamingRelPath === entry.rel_path) return;
    if (e.ctrlKey || e.metaKey) {
      e.preventDefault();
      setSelectedPaths((prev) =>
        prev.includes(entry.rel_path)
          ? prev.filter((p) => p !== entry.rel_path)
          : [...prev, entry.rel_path]
      );
      setLastSelectedPath(entry.rel_path);
      return;
    }
    if (e.shiftKey && lastSelectedPath) {
      e.preventDefault();
      const idxA = entries.findIndex((x) => x.rel_path === lastSelectedPath);
      const idxB = entries.findIndex((x) => x.rel_path === entry.rel_path);
      if (idxA !== -1 && idxB !== -1) {
        const [start, end] = idxA < idxB ? [idxA, idxB] : [idxB, idxA];
        setSelectedPaths(entries.slice(start, end + 1).map((x) => x.rel_path));
        return;
      }
    }
    setSelectedPaths([entry.rel_path]);
    setLastSelectedPath(entry.rel_path);
    if (entry.is_dir) {
      onEnterDir(entry.rel_path);
    } else {
      onOpenFile(entry.rel_path);
    }
  };

  const handleEntryContextMenu = (e: React.MouseEvent, entry: TreeEntry) => {
    e.preventDefault();
    e.stopPropagation();
    let effectiveSelected: TreeEntry[];
    if (selectedPaths.includes(entry.rel_path) && selectedEntries.length > 0) {
      effectiveSelected = selectedEntries;
    } else {
      setSelectedPaths([entry.rel_path]);
      setLastSelectedPath(entry.rel_path);
      effectiveSelected = [entry];
    }
    setCtxMenu({
      x: e.clientX,
      y: e.clientY,
      kind: "entries",
      targetEntry: entry,
      selectedEntries: effectiveSelected,
    });
  };

  const handleBackgroundContextMenu = (e: React.MouseEvent) => {
    e.preventDefault();
    e.stopPropagation();
    setCtxMenu({
      x: e.clientX,
      y: e.clientY,
      kind: "background",
      targetEntry: null,
      selectedEntries: [],
    });
  };

  const handleTreeKeyDown = (e: React.KeyboardEvent) => {
    if (renamingRelPath || createDialog.open || deleteConfirm.open) return;
    const mod = e.ctrlKey || e.metaKey;
    if (mod && e.key.toLowerCase() === "c" && selectedEntries.length > 0) {
      e.preventDefault();
      handleSetClipboard(selectedEntries, "copy");
    } else if (mod && e.key.toLowerCase() === "x" && selectedEntries.length > 0) {
      e.preventDefault();
      handleSetClipboard(selectedEntries, "cut");
    } else if (mod && e.key.toLowerCase() === "v" && activeClipboardValid) {
      e.preventDefault();
      const singleDir =
        selectedEntries.length === 1 && selectedEntries[0].is_dir ? selectedEntries[0].rel_path : treeRelPath;
      handlePaste(singleDir);
    } else if (e.key === "F2" && selectedEntries.length === 1) {
      e.preventDefault();
      startInlineRename(selectedEntries[0]);
    } else if (e.key === "Delete" && selectedEntries.length > 0) {
      e.preventDefault();
      requestDeleteEntries(selectedEntries);
    } else if (e.key === "Escape") {
      if (ctxMenu) setCtxMenu(null);
      else if (clipboard?.mode === "cut") setClipboard(null);
      else if (selectedPaths.length > 0) setSelectedPaths([]);
    }
  };

  const widthStyle =
    mode === "preview"
      ? { width: `min(${previewWidth}px, 46vw)` }
      : { width: `min(${treeWidth}px, 34vw)` };

  const renderContextMenu = () => {
    if (!ctxMenu) return null;
    const close = () => setCtxMenu(null);
    const items = ctxMenu.selectedEntries;
    const isMulti = ctxMenu.kind === "entries" && items.length > 1;
    const single = ctxMenu.kind === "entries" && items.length === 1 ? items[0] : null;
    const pasteTargetDir = single?.is_dir ? single.rel_path : treeRelPath;
    const pasteLabel = activeClipboardValid
      ? single?.is_dir
        ? `粘贴到此文件夹（${clipboard!.items.length} 项）`
        : `粘贴到当前目录（${clipboard!.items.length} 项）`
      : single?.is_dir
        ? "粘贴到此文件夹"
        : "粘贴到当前目录";

    return createPortal(
      <div
        ref={menuRef}
        id="workspaceContextMenu"
        role="menu"
        style={{ left: `${menuPos.left}px`, top: `${menuPos.top}px` }}
        onContextMenu={(e) => e.preventDefault()}
        className="fixed z-[120] min-w-[228px] max-w-[270px] rounded-xl border border-[var(--border-strong)] bg-[var(--bg-canvas)] p-1.5 shadow-xl backdrop-blur-md"
      >
        {isMulti ? (
          <>
            <div className="px-2.5 py-1 text-[11px] font-medium text-[var(--ink-muted)]">
              已选中 {items.length} 个项目
            </div>
            {onInsertPathToPrompt && (
              <MenuItemBtn
                icon={<MessageSquarePlus className="h-3.5 w-3.5" />}
                label={`引用全部路径到对话框`}
                onClick={() => {
                  const text = items.map((x) => `"${getEntryAbsPath(x)}"`).join(" ");
                  onInsertPathToPrompt(text);
                  close();
                }}
              />
            )}
            <MenuDivider />
            <MenuItemBtn
              icon={<Scissors className="h-3.5 w-3.5" />}
              label={`剪切 ${items.length} 项`}
              shortcut="Ctrl+X"
              onClick={() => {
                handleSetClipboard(items, "cut");
                close();
              }}
            />
            <MenuItemBtn
              icon={<Copy className="h-3.5 w-3.5" />}
              label={`复制 ${items.length} 项`}
              shortcut="Ctrl+C"
              onClick={() => {
                handleSetClipboard(items, "copy");
                close();
              }}
            />
            <MenuItemBtn
              icon={<ClipboardPaste className="h-3.5 w-3.5" />}
              label={pasteLabel}
              shortcut="Ctrl+V"
              disabled={!activeClipboardValid}
              onClick={() => {
                close();
                handlePaste(treeRelPath);
              }}
            />
            <MenuItemBtn
              icon={<CopyPlus className="h-3.5 w-3.5" />}
              label="批量创建副本"
              onClick={() => {
                close();
                handleDuplicate(items);
              }}
            />
            <MenuDivider />
            <MenuItemBtn
              icon={<Copy className="h-3.5 w-3.5" />}
              label="复制全部绝对路径"
              onClick={() => {
                handleCopyText(items.map(getEntryAbsPath).join("\n"), `${items.length} 条绝对路径`);
                close();
              }}
            />
            <MenuItemBtn
              icon={<Link2 className="h-3.5 w-3.5" />}
              label="复制全部相对路径"
              onClick={() => {
                handleCopyText(items.map((x) => x.rel_path).join("\n"), `${items.length} 条相对路径`);
                close();
              }}
            />
            {activeWorkspace?.root_path && (
              <MenuItemBtn
                icon={<Folder className="h-3.5 w-3.5" />}
                label="复制项目根目录地址"
                onClick={() => {
                  handleCopyText(activeWorkspace.root_path, "项目根目录地址");
                  close();
                }}
              />
            )}
            <MenuDivider />
            <MenuItemBtn
              icon={<Trash2 className="h-3.5 w-3.5" />}
              label={`批量删除 ${items.length} 项`}
              shortcut="Del"
              danger
              onClick={() => requestDeleteEntries(items)}
            />
          </>
        ) : single ? (
          <>
            {single.is_dir ? (
              <>
                <MenuItemBtn
                  icon={<FolderOpen className="h-3.5 w-3.5" />}
                  label="打开文件夹"
                  onClick={() => {
                    close();
                    onEnterDir(single.rel_path);
                  }}
                />
                <MenuItemBtn
                  icon={<FilePlus2 className="h-3.5 w-3.5" />}
                  label="在此处新建文件"
                  onClick={() => openCreateModal(false, single.rel_path)}
                />
                <MenuItemBtn
                  icon={<FolderPlus className="h-3.5 w-3.5" />}
                  label="在此处新建子文件夹"
                  onClick={() => openCreateModal(true, single.rel_path)}
                />
              </>
            ) : (
              <>
                <MenuItemBtn
                  icon={<Eye className="h-3.5 w-3.5" />}
                  label="在侧边栏预览"
                  onClick={() => {
                    close();
                    onOpenFileLink({ target: single.rel_path, label: single.name });
                  }}
                />
                {isLikelyTextEditable(single.name) && (
                  <MenuItemBtn
                    icon={<FileCode2 className="h-3.5 w-3.5" />}
                    label="在代码编辑器中打开"
                    onClick={() => {
                      close();
                      onOpenInEditor(single.rel_path);
                    }}
                  />
                )}
                <MenuItemBtn
                  icon={<Download className="h-3.5 w-3.5" />}
                  label="下载文件"
                  onClick={() => {
                    close();
                    handleDownloadFile(single);
                  }}
                />
              </>
            )}
            {onInsertPathToPrompt && (
              <MenuItemBtn
                icon={<MessageSquarePlus className="h-3.5 w-3.5" />}
                label="引用路径到对话框"
                onClick={() => {
                  onInsertPathToPrompt(`"${getEntryAbsPath(single)}"`);
                  close();
                }}
              />
            )}
            <MenuDivider />
            <MenuItemBtn
              icon={<Scissors className="h-3.5 w-3.5" />}
              label="剪切"
              shortcut="Ctrl+X"
              onClick={() => {
                handleSetClipboard([single], "cut");
                close();
              }}
            />
            <MenuItemBtn
              icon={<Copy className="h-3.5 w-3.5" />}
              label="复制"
              shortcut="Ctrl+C"
              onClick={() => {
                handleSetClipboard([single], "copy");
                close();
              }}
            />
            <MenuItemBtn
              icon={<ClipboardPaste className="h-3.5 w-3.5" />}
              label={pasteLabel}
              shortcut="Ctrl+V"
              disabled={!activeClipboardValid}
              onClick={() => {
                close();
                handlePaste(pasteTargetDir);
              }}
            />
            <MenuItemBtn
              icon={<CopyPlus className="h-3.5 w-3.5" />}
              label="创建副本"
              onClick={() => {
                close();
                handleDuplicate([single]);
              }}
            />
            <MenuItemBtn
              icon={<Pencil className="h-3.5 w-3.5" />}
              label="重命名"
              shortcut="F2"
              onClick={() => startInlineRename(single)}
            />
            <MenuDivider />
            <MenuItemBtn
              icon={<Copy className="h-3.5 w-3.5" />}
              label="复制绝对路径"
              onClick={() => {
                handleCopyText(getEntryAbsPath(single), "绝对路径");
                close();
              }}
            />
            <MenuItemBtn
              icon={<Link2 className="h-3.5 w-3.5" />}
              label="复制相对路径"
              onClick={() => {
                handleCopyText(single.rel_path, "相对路径");
                close();
              }}
            />
            {activeWorkspace?.root_path && (
              <MenuItemBtn
                icon={<Folder className="h-3.5 w-3.5" />}
                label="复制项目根目录地址"
                onClick={() => {
                  handleCopyText(activeWorkspace.root_path, "项目根目录地址");
                  close();
                }}
              />
            )}
            <MenuItemBtn
              icon={<Type className="h-3.5 w-3.5" />}
              label={single.is_dir ? "复制文件夹名" : "复制文件名"}
              onClick={() => {
                handleCopyText(single.name, single.is_dir ? "文件夹名" : "文件名");
                close();
              }}
            />
            <MenuItemBtn
              icon={<ExternalLink className="h-3.5 w-3.5" />}
              label="在系统文件夹中显示"
              onClick={() => {
                close();
                handleRevealInExplorer(single.rel_path);
              }}
            />
            <MenuDivider />
            <MenuItemBtn
              icon={<Trash2 className="h-3.5 w-3.5" />}
              label={single.is_dir ? "删除文件夹" : "删除"}
              shortcut="Del"
              danger
              onClick={() => requestDeleteEntries([single])}
            />
          </>
        ) : (
          <>
            <MenuItemBtn
              icon={<FilePlus2 className="h-3.5 w-3.5" />}
              label="新建文件"
              onClick={() => openCreateModal(false, treeRelPath)}
            />
            <MenuItemBtn
              icon={<FolderPlus className="h-3.5 w-3.5" />}
              label="新建子文件夹"
              onClick={() => openCreateModal(true, treeRelPath)}
            />
            <MenuItemBtn
              icon={<ClipboardPaste className="h-3.5 w-3.5" />}
              label={pasteLabel}
              shortcut="Ctrl+V"
              disabled={!activeClipboardValid}
              onClick={() => {
                close();
                handlePaste(treeRelPath);
              }}
            />
            <MenuDivider />
            <MenuItemBtn
              icon={<Copy className="h-3.5 w-3.5" />}
              label="复制当前目录绝对路径"
              onClick={() => {
                handleCopyText(currentDirAbsPath, "当前目录路径");
                close();
              }}
            />
            {activeWorkspace?.root_path && (
              <MenuItemBtn
                icon={<Folder className="h-3.5 w-3.5" />}
                label="复制项目根目录地址"
                onClick={() => {
                  handleCopyText(activeWorkspace.root_path, "项目根目录地址");
                  close();
                }}
              />
            )}
            {onInsertPathToPrompt && currentDirAbsPath && (
              <MenuItemBtn
                icon={<MessageSquarePlus className="h-3.5 w-3.5" />}
                label="引用当前目录到对话框"
                onClick={() => {
                  onInsertPathToPrompt(`"${currentDirAbsPath}"`);
                  close();
                }}
              />
            )}
            <MenuItemBtn
              icon={<ExternalLink className="h-3.5 w-3.5" />}
              label="在系统文件夹中打开"
              onClick={() => {
                close();
                handleRevealInExplorer(treeRelPath);
              }}
            />
            <MenuDivider />
            <MenuItemBtn
              icon={<RefreshCw className="h-3.5 w-3.5" />}
              label="刷新文件列表"
              onClick={() => {
                close();
                onRefreshTree();
              }}
            />
          </>
        )}
      </div>,
      document.body
    );
  };

  const renderCreateModal = () => {
    if (!createDialog.open) return null;
    return createPortal(
      <div
        className="fixed inset-0 z-[130] flex items-center justify-center bg-black/35 p-4 backdrop-blur-[2px]"
        onMouseDown={(e) => {
          if (e.target === e.currentTarget) {
            setCreateDialog({ open: false, isDir: false, parentRel: "", value: "" });
          }
        }}
      >
        <div className="w-full max-w-[380px] rounded-2xl border border-[var(--border-strong)] bg-[var(--bg-canvas)] p-4 shadow-2xl">
          <div className="mb-2 flex items-center justify-between">
            <h3 className="m-0 text-[14px] font-semibold text-[var(--ink)]">
              {createDialog.isDir ? "新建子文件夹" : "新建文件"}
            </h3>
            <button
              type="button"
              onClick={() => setCreateDialog({ open: false, isDir: false, parentRel: "", value: "" })}
              className="rounded-md p-1 text-[var(--ink-muted)] hover:bg-[var(--bg-hover)] hover:text-[var(--ink)]"
            >
              <X className="h-4 w-4" />
            </button>
          </div>
          <div className="mb-2 truncate font-mono-code text-[11.5px] text-[var(--ink-muted)]">
            位置：/{createDialog.parentRel}
          </div>
          <input
            ref={createInputRef}
            type="text"
            value={createDialog.value}
            onChange={(e) => setCreateDialog((prev) => ({ ...prev, value: e.target.value }))}
            onKeyDown={(e) => {
              if (e.key === "Enter") {
                e.preventDefault();
                submitCreateDialog();
              } else if (e.key === "Escape") {
                setCreateDialog({ open: false, isDir: false, parentRel: "", value: "" });
              }
            }}
            placeholder={createDialog.isDir ? "例如 code 或 figures" : "例如 solver.py 或 notes.md"}
            className="mb-3 h-9 w-full rounded-lg border border-[var(--border-strong)] bg-[var(--bg-subtle)] px-3 text-[13px] text-[var(--ink)] outline-none focus:border-[var(--accent)]"
          />
          <div className="flex justify-end gap-2">
            <button
              type="button"
              onClick={() => setCreateDialog({ open: false, isDir: false, parentRel: "", value: "" })}
              className="h-8 rounded-lg border border-[var(--border-strong)] px-3 text-[12.5px] text-[var(--ink-secondary)] hover:bg-[var(--bg-hover)]"
            >
              取消
            </button>
            <button
              type="button"
              disabled={!createDialog.value.trim()}
              onClick={submitCreateDialog}
              className="h-8 rounded-lg bg-[var(--accent)] px-3.5 text-[12.5px] font-medium text-white hover:opacity-90 disabled:opacity-40"
            >
              创建
            </button>
          </div>
        </div>
      </div>,
      document.body
    );
  };

  const renderDeleteModal = () => {
    if (!deleteConfirm.open) return null;
    const hasDir = deleteConfirm.items.some((x) => x.is_dir);
    return createPortal(
      <div
        className="fixed inset-0 z-[130] flex items-center justify-center bg-black/40 p-4 backdrop-blur-[2px]"
        onMouseDown={(e) => {
          if (e.target === e.currentTarget && !deleteConfirm.busy) {
            setDeleteConfirm({ open: false, items: [], busy: false });
          }
        }}
      >
        <div
          className="w-full max-w-[400px] rounded-2xl border border-[var(--border-strong)] bg-[var(--bg-canvas)] p-4 shadow-2xl"
          onKeyDown={(e) => {
            if (e.key === "Escape" && !deleteConfirm.busy) {
              setDeleteConfirm({ open: false, items: [], busy: false });
            } else if (e.key === "Enter" && !deleteConfirm.busy) {
              e.preventDefault();
              confirmDeleteEntries();
            }
          }}
        >
          <div className="mb-2 flex items-center gap-2 text-red-600 dark:text-red-400">
            <AlertTriangle className="h-4 w-4 shrink-0" />
            <h3 className="m-0 text-[14px] font-semibold">
              确认删除{deleteConfirm.items.length > 1 ? ` ${deleteConfirm.items.length} 个项目` : ""}
            </h3>
          </div>
          <p className="mb-2.5 text-[12.5px] leading-relaxed text-[var(--ink-secondary)]">
            {hasDir
              ? "将从磁盘永久删除以下项目（包含文件夹内的全部子文件），操作不可撤销："
              : "将从磁盘永久删除以下文件，操作不可撤销："}
          </p>
          <div className="mb-3 max-h-[150px] space-y-1 overflow-y-auto rounded-lg border border-[var(--border)] bg-[var(--bg-subtle)] p-2">
            {deleteConfirm.items.slice(0, 8).map((it) => (
              <div key={it.rel_path} className="flex items-center gap-1.5 truncate text-[12px] text-[var(--ink)]">
                {fileIcon(it.name, it.is_dir)}
                <span className="truncate font-mono-code">{it.rel_path}</span>
              </div>
            ))}
            {deleteConfirm.items.length > 8 && (
              <div className="pl-1 text-[11.5px] text-[var(--ink-muted)]">
                等共 {deleteConfirm.items.length} 个项目
              </div>
            )}
          </div>
          <div className="flex justify-end gap-2">
            <button
              type="button"
              disabled={deleteConfirm.busy}
              onClick={() => setDeleteConfirm({ open: false, items: [], busy: false })}
              className="h-8 rounded-lg border border-[var(--border-strong)] px-3 text-[12.5px] text-[var(--ink-secondary)] hover:bg-[var(--bg-hover)] disabled:opacity-40"
            >
              取消
            </button>
            <button
              type="button"
              autoFocus
              disabled={deleteConfirm.busy}
              onClick={confirmDeleteEntries}
              className="h-8 rounded-lg bg-red-600 px-3.5 text-[12.5px] font-medium text-white hover:bg-red-700 disabled:opacity-40"
            >
              {deleteConfirm.busy ? "删除中..." : "确认删除"}
            </button>
          </div>
        </div>
      </div>,
      document.body
    );
  };

  return (
    <motion.aside
      id="fileRail"
      initial={{ opacity: 0, x: 12 }}
      animate={{ opacity: 1, x: 0 }}
      exit={{ opacity: 0, x: 12 }}
      transition={IOS_SPRING_SNAPPY}
      style={widthStyle}
      className="surface-panel relative flex h-full shrink-0 flex-col overflow-hidden border-l border-[var(--border)]"
    >
      {/* Left draggable resize handle (works in both workspace tree and preview mode) */}
      <div
        id="rightRailResizeHandle"
        title="左右拖动调整右侧栏宽度（双击恢复默认）"
        onMouseDown={(e) => {
          e.preventDefault();
          dragStartRef.current = {
            x: e.clientX,
            w: mode === "preview" ? previewWidth : treeWidth,
            mode,
          };
          setResizing(true);
        }}
        onDoubleClick={() => {
          if (mode === "preview") setPreviewWidth(520);
          else setTreeWidth(280);
        }}
        className={`absolute bottom-0 left-0 top-0 z-30 w-1.5 cursor-col-resize transition-colors ${
          resizing ? "bg-[var(--accent)]/60" : "hover:bg-[var(--accent)]/40"
        }`}
      />

      {/* Transparent overlay while dragging so embedded PDF iframe never steals mousemove */}
      {resizing && <div className="fixed inset-0 z-50 cursor-col-resize" />}

      {/* Aligned 48px Mode Switcher Header */}
      <div className="flex h-12 shrink-0 items-center justify-between gap-2 border-b border-[var(--border)] px-3">
        <div className="inline-flex h-8 shrink-0 items-center whitespace-nowrap rounded-lg border border-[var(--border)] bg-[var(--bg-subtle)] p-0.5 text-[12px]">
          <button
            id="btnRightTabTree"
            type="button"
            onClick={() => onModeChange("tree")}
            className={`inline-flex shrink-0 items-center gap-1 whitespace-nowrap rounded-[6px] px-2 py-1 font-medium transition-colors ${
              mode === "tree"
                ? "bg-[var(--bg-canvas)] text-[var(--ink)] shadow-xs ring-1 ring-[var(--border)]"
                : "text-[var(--ink-muted)] hover:text-[var(--ink)]"
            }`}
          >
            <FolderTree strokeWidth={1.65} className="h-3.5 w-3.5 shrink-0" />
            <span>工作区</span>
          </button>
          <button
            id="btnRightTabPreview"
            type="button"
            onClick={() => onModeChange("preview")}
            className={`inline-flex shrink-0 items-center gap-1 whitespace-nowrap rounded-[6px] px-2 py-1 font-medium transition-colors ${
              mode === "preview"
                ? "bg-[var(--bg-canvas)] text-[var(--ink)] shadow-xs ring-1 ring-[var(--border)]"
                : "text-[var(--ink-muted)] hover:text-[var(--ink)]"
            }`}
          >
            <Eye strokeWidth={1.65} className="h-3.5 w-3.5 shrink-0" />
            <span>文档预览</span>
            {previewTabs.length > 0 && (
              <span className="font-mono-code text-[11px] text-[var(--accent)]">
                {previewTabs.length}
              </span>
            )}
          </button>
        </div>

        <div className="flex shrink-0 items-center gap-1">
          {mode === "tree" && (
            <button
              type="button"
              title="刷新文件树"
              onClick={onRefreshTree}
              className="btn-press flex h-7 w-7 items-center justify-center rounded-md text-[var(--ink-muted)] hover:bg-[var(--bg-hover)] hover:text-[var(--ink)]"
            >
              <RefreshCw strokeWidth={1.65} className="h-3.5 w-3.5" />
            </button>
          )}
          <button
            type="button"
            title="收起右侧边栏"
            onClick={onCollapse}
            className="btn-press flex h-7 w-7 items-center justify-center rounded-md text-[var(--ink-muted)] hover:bg-[var(--bg-hover)] hover:text-[var(--ink)]"
          >
            <PanelRightClose strokeWidth={1.65} className="h-4 w-4" />
          </button>
        </div>
      </div>

      {mode === "preview" ? (
        <SidebarFileViewer
          tabs={previewTabs}
          activePath={activePreviewPath}
          loading={previewLoading}
          error={previewError}
          onSelectTab={onSelectPreviewTab}
          onCloseTab={onClosePreviewTab}
          onOpenInEditor={onOpenInEditor}
          onOpenFileLink={onOpenFileLink}
          onChangePdfPage={onChangePdfPage}
          onToast={onToast}
        />
      ) : (
        <>
          <div className="border-b border-[var(--border)] px-3 py-3">
            <div className="mb-2 flex items-center gap-1">
              <ProjectPickerPopover
                workspaces={workspaces}
                activeWorkspace={activeWorkspace}
                onSelectWorkspace={onSwitchWorkspace}
                onTogglePinWorkspace={onTogglePinWorkspace}
                onDetachWorkspace={onDetachWorkspace}
                onRevealWorkspace={onRevealWorkspace}
                onCopyWorkspacePath={(p) => handleCopyText(p, "项目根目录地址")}
                onOpenWsModal={onOpenWsModal}
                variant="rail"
                align="right"
                triggerId="railProjectPickerTrigger"
                popoverId="railProjectPickerPopover"
              />
              {activeWorkspace?.root_path && (
                <>
                  <button
                    type="button"
                    title="复制项目根目录地址"
                    onClick={() => handleCopyText(activeWorkspace.root_path, "项目根目录地址")}
                    className="btn-press flex h-8 w-8 shrink-0 items-center justify-center rounded-lg border border-[var(--border-strong)] bg-[var(--bg-canvas)] text-[var(--ink-secondary)] hover:bg-[var(--bg-subtle)] hover:text-[var(--ink)]"
                  >
                    <Copy strokeWidth={1.65} className="h-3.5 w-3.5" />
                  </button>
                  <button
                    type="button"
                    title="在系统文件夹中打开项目根目录"
                    onClick={() => handleRevealInExplorer("")}
                    className="btn-press flex h-8 w-8 shrink-0 items-center justify-center rounded-lg border border-[var(--border-strong)] bg-[var(--bg-canvas)] text-[var(--ink-secondary)] hover:bg-[var(--bg-subtle)] hover:text-[var(--ink)]"
                  >
                    <ExternalLink strokeWidth={1.65} className="h-3.5 w-3.5" />
                  </button>
                </>
              )}
            </div>

            <div className="flex gap-2">
              <button
                type="button"
                onClick={() => onOpenWsModal("attach")}
                className="btn-press inline-flex h-8 flex-1 items-center justify-center gap-1 rounded-lg border border-[var(--border-strong)] bg-[var(--bg-canvas)] text-[12px] font-medium text-[var(--ink)] hover:bg-[var(--bg-subtle)]"
              >
                <Plus strokeWidth={1.65} className="h-3.5 w-3.5 text-[var(--ink-secondary)]" />
                <span>插入目录</span>
              </button>
              <button
                type="button"
                onClick={() => onOpenWsModal("create")}
                className="btn-press inline-flex h-8 flex-1 items-center justify-center gap-1 rounded-lg border border-[var(--border-strong)] bg-[var(--bg-canvas)] text-[12px] font-medium text-[var(--ink)] hover:bg-[var(--bg-subtle)]"
              >
                <FolderPlus strokeWidth={1.65} className="h-3.5 w-3.5 text-[var(--ink-secondary)]" />
                <span>新建项目</span>
              </button>
            </div>

            <div className="mt-3">
              <div className="mb-1.5 text-[11px] font-medium text-[var(--ink-muted)]">
                项目本地权限
              </div>
              <LocalPermissionsPicker
                effectiveMode={activeWorkspace?.effective_permission_mode || defaultPermissionMode}
                defaultMode={defaultPermissionMode}
                source={activeWorkspace?.permission_source || "settings"}
                workspaceName={activeWorkspace?.name}
                placement="down"
                align="right"
                variant="rail"
                triggerId="railPermissionTrigger"
                popoverId="railPermissionsPopover"
                onSelectWorkspaceMode={onSelectWorkspacePermission}
                onSetGlobalDefault={onSetGlobalDefaultPermission}
                onResetToSettings={onResetWorkspacePermission}
              />
            </div>
          </div>

          <div
            onContextMenu={handleBackgroundContextMenu}
            className="flex h-8 items-center justify-between gap-1 border-b border-[var(--border)] px-3 text-[12px] text-[var(--ink-muted)]"
          >
            <span className="truncate font-mono-code" title={currentDirAbsPath}>
              /{treeRelPath}
            </span>
            <div className="flex shrink-0 items-center gap-0.5">
              <button
                type="button"
                title="返回上一级目录"
                onClick={onTreeGoUp}
                disabled={!treeRelPath}
                className="rounded p-1 hover:bg-[var(--bg-hover)] hover:text-[var(--ink)] disabled:opacity-35"
              >
                <FolderUp strokeWidth={1.65} className="h-3.5 w-3.5" />
              </button>
              <button
                type="button"
                title="新建文件"
                onClick={() => openCreateModal(false, treeRelPath)}
                className="rounded p-1 hover:bg-[var(--bg-hover)] hover:text-[var(--ink)]"
              >
                <FilePlus2 strokeWidth={1.65} className="h-3.5 w-3.5" />
              </button>
              <button
                type="button"
                title="新建子目录"
                onClick={() => openCreateModal(true, treeRelPath)}
                className="rounded p-1 hover:bg-[var(--bg-hover)] hover:text-[var(--ink)]"
              >
                <FolderPlus strokeWidth={1.65} className="h-3.5 w-3.5" />
              </button>
            </div>
          </div>

          {/* Active Clipboard Banner (copy / cut across directories) */}
          {activeClipboardValid && clipboard && (
            <div className="flex items-center justify-between gap-1.5 border-b border-[var(--border)] bg-[var(--accent-soft)]/70 px-2.5 py-1.5 text-[11.5px] text-[var(--ink)]">
              <span className="truncate">
                已{clipboard.mode === "cut" ? "剪切" : "复制"} {clipboard.items.length} 项
              </span>
              <div className="flex shrink-0 items-center gap-1">
                <button
                  type="button"
                  onClick={() => handlePaste(treeRelPath)}
                  className="rounded-md bg-[var(--accent)] px-2 py-0.5 text-[11px] font-medium text-white hover:opacity-90"
                >
                  粘贴到此处
                </button>
                <button
                  type="button"
                  title="清空剪贴板"
                  onClick={() => setClipboard(null)}
                  className="rounded p-0.5 text-[var(--ink-muted)] hover:bg-[var(--bg-hover)] hover:text-[var(--ink)]"
                >
                  <X className="h-3.5 w-3.5" />
                </button>
              </div>
            </div>
          )}

          <div
            tabIndex={0}
            onKeyDown={handleTreeKeyDown}
            onContextMenu={handleBackgroundContextMenu}
            className="quiet-scroll flex-1 space-y-0.5 p-2 outline-none"
          >
            {entries.length === 0 ? (
              <div className="px-3 py-6 text-center text-[12px] text-[var(--ink-muted)]">
                目录为空（右键可新建或粘贴）
              </div>
            ) : (
              entries.map((it) => {
                const isOpen = !it.is_dir && openFileRelPath === it.rel_path;
                const isSelected = selectedPaths.includes(it.rel_path);
                const isCut = cutPathSet.has(it.rel_path);
                const isRenaming = renamingRelPath === it.rel_path;

                if (isRenaming) {
                  return (
                    <div
                      key={it.rel_path}
                      className="flex h-8 w-full items-center gap-1.5 rounded-lg bg-[var(--accent-soft)] px-2 ring-1 ring-[var(--accent)]"
                    >
                      {fileIcon(it.name, it.is_dir)}
                      <input
                        ref={renameInputRef}
                        type="text"
                        value={renameValue}
                        onChange={(e) => setRenameValue(e.target.value)}
                        onBlur={() => commitInlineRename()}
                        onKeyDown={(e) => {
                          e.stopPropagation();
                          if (e.key === "Enter") {
                            e.preventDefault();
                            commitInlineRename();
                          } else if (e.key === "Escape") {
                            e.preventDefault();
                            setRenamingRelPath(null);
                          }
                        }}
                        className="min-w-0 flex-1 bg-transparent text-[13px] text-[var(--ink)] outline-none"
                      />
                    </div>
                  );
                }

                return (
                  <button
                    key={it.rel_path}
                    type="button"
                    title={`${getEntryAbsPath(it)}\n右键打开完整菜单 · Ctrl/Shift 多选`}
                    onClick={(e) => handleEntryClick(e, it)}
                    onContextMenu={(e) => handleEntryContextMenu(e, it)}
                    className={`flex h-8 w-full items-center justify-between gap-2 rounded-lg px-2 text-left text-[13px] transition-colors ${
                      isSelected
                        ? "bg-[var(--accent-soft)] font-medium text-[var(--accent)] ring-1 ring-[var(--accent-border)]"
                        : isOpen
                          ? "bg-[var(--accent-soft)]/70 font-medium text-[var(--accent)]"
                          : "text-[var(--ink)] hover:bg-[var(--bg-hover)]"
                    } ${isCut ? "opacity-50" : ""}`}
                  >
                    <span className="flex min-w-0 items-center gap-2 truncate">
                      {fileIcon(it.name, it.is_dir)}
                      <span className={`truncate ${it.is_dir ? "font-medium" : ""}`}>{it.name}</span>
                    </span>
                    {!it.is_dir && (
                      <span className="shrink-0 font-mono-code text-[11px] text-[var(--ink-muted)]">
                        {it.size > 1024 ? `${(it.size / 1024).toFixed(1)}K` : `${it.size}B`}
                      </span>
                    )}
                  </button>
                );
              })
            )}
          </div>
        </>
      )}

      {renderContextMenu()}
      {renderCreateModal()}
      {renderDeleteModal()}
    </motion.aside>
  );
};
