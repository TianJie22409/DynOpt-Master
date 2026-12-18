import React, { useEffect, useRef, useState } from "react";
import { AnimatePresence, motion } from "motion/react";
import {
  AlertTriangle,
  ChevronRight,
  Folder,
  FolderOpen,
  FolderUp,
  HardDrive,
  Monitor,
  X,
} from "lucide-react";
import { api } from "@/lib/api";
import { IOS_MODAL_ANIMATE, IOS_MODAL_EXIT, IOS_MODAL_INITIAL, IOS_SPRING_SNAPPY } from "@/lib/motion";
import type { ApprovalEventData, HostBrowseDir, HostBrowseShortcut, WorkspaceRecord } from "@/types";

interface ApprovalModalProps {
  approval: ApprovalEventData | null;
  onDecision: (approved: boolean) => void;
}

export const ApprovalModal: React.FC<ApprovalModalProps> = ({ approval, onDecision }) => {
  return (
    <AnimatePresence>
      {approval && (
        <motion.div
          key="approvalBackdrop"
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
          exit={{ opacity: 0 }}
          transition={{ duration: 0.16 }}
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/30 p-4"
        >
          <motion.div
            key="approvalSheet"
            initial={IOS_MODAL_INITIAL}
            animate={IOS_MODAL_ANIMATE}
            exit={IOS_MODAL_EXIT}
            transition={IOS_SPRING_SNAPPY}
            className="surface-popover w-full max-w-[496px] rounded-2xl p-6"
          >
            <div className="mb-4 flex items-center gap-3 text-[var(--accent)]">
              <div className="flex h-9 w-9 items-center justify-center rounded-lg border border-[var(--accent-border)] bg-[var(--accent-soft)]">
                <AlertTriangle strokeWidth={1.65} className="h-4 w-4" />
              </div>
              <div>
                <h3 className="m-0 text-[15px] font-semibold text-[var(--ink)]">人工审批确认 (HITL)</h3>
                <div className="font-mono-code text-[12px] text-[var(--ink-muted)]">
                  风险等级：{approval.risk_level} · 工具：{approval.tool_name}
                </div>
              </div>
            </div>

            <p className="mb-4 text-[13px] leading-relaxed text-[var(--ink-secondary)]">{approval.reason}</p>

            <pre className="quiet-scroll mb-5 max-h-[180px] overflow-auto rounded-lg border border-[var(--border)] bg-[var(--bg-rail)] p-3 font-mono-code text-[12px] text-[var(--ink)]">
              {JSON.stringify(
                {
                  tool_name: approval.tool_name,
                  risk_level: approval.risk_level,
                  arguments: approval.arguments_preview ?? approval.arguments ?? {},
                },
                null,
                2
              )}
            </pre>

            <div className="flex justify-end gap-2">
              <button
                type="button"
                onClick={() => onDecision(false)}
                className="btn-press h-9 rounded-lg border border-[var(--danger)]/35 bg-[var(--danger-soft)] px-4 text-[13px] font-medium text-[var(--danger)] hover:bg-[var(--danger)]/15"
              >
                拒绝执行
              </button>
              <button
                type="button"
                onClick={() => onDecision(true)}
                className="btn-primary h-9 rounded-lg px-4 text-[13px] font-medium"
              >
                批准继续
              </button>
            </div>
          </motion.div>
        </motion.div>
      )}
    </AnimatePresence>
  );
};

interface WorkspaceModalProps {
  open: boolean;
  mode: "attach" | "create";
  initialPath: string;
  onClose: () => void;
  onCompleted: (workspace?: WorkspaceRecord) => void;
}

export const WorkspaceModal: React.FC<WorkspaceModalProps> = ({
  open,
  mode,
  initialPath,
  onClose,
  onCompleted,
}) => {
  const [attachPath, setAttachPath] = useState("");
  const [attachName, setAttachName] = useState("");
  const [createFolder, setCreateFolder] = useState("");
  const [createParent, setCreateParent] = useState("");

  const [currentPath, setCurrentPath] = useState("");
  const [parentPath, setParentPath] = useState("");
  const [selectedPath, setSelectedPath] = useState("");
  const [drives, setDrives] = useState<string[]>([]);
  const [shortcuts, setShortcuts] = useState<HostBrowseShortcut[]>([]);
  const [dirs, setDirs] = useState<HostBrowseDir[]>([]);
  const [browsing, setBrowsing] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [err, setErr] = useState("");
  const folderInputRef = useRef<HTMLInputElement>(null);
  const attachInputRef = useRef<HTMLInputElement>(null);

  const setTarget = (p: string) => {
    const clean = p.trim();
    setSelectedPath(clean);
    if (mode === "attach") setAttachPath(clean);
    else setCreateParent(clean);
  };

  const browse = async (targetPath: string) => {
    setErr("");
    setBrowsing(true);
    try {
      const res = await api<{
        current_path: string;
        parent_path: string;
        drives: string[];
        shortcuts: HostBrowseShortcut[];
        dirs: HostBrowseDir[];
      }>(`/api/workspace/browse?path=${encodeURIComponent(targetPath)}`);
      setCurrentPath(res.current_path || "");
      setParentPath(res.parent_path || "");
      setDrives(res.drives || []);
      setShortcuts(res.shortcuts || []);
      setDirs(res.dirs || []);
      if (res.current_path) setTarget(res.current_path);
    } catch (e: any) {
      setErr(e.message || "无法读取目录");
    } finally {
      setBrowsing(false);
    }
  };

  useEffect(() => {
    if (open) {
      setErr("");
      setSubmitting(false);
      setAttachName("");
      setCreateFolder("");
      browse(initialPath || "");
      window.setTimeout(() => {
        if (mode === "create") folderInputRef.current?.focus();
        else attachInputRef.current?.focus();
      }, 40);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [open, mode]);

  if (!open) return null;

  const stripQuotes = (s: string) => {
    const t = s.trim();
    if (t.length >= 2 && t[0] === t[t.length - 1] && (t[0] === '"' || t[0] === "'")) {
      return t.slice(1, -1).trim();
    }
    return t;
  };

  const pickNative = async () => {
    setErr("");
    try {
      const res = await api<{ available: boolean; path: string; detail?: string }>(
        "/api/workspace/pick-native",
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            initial_dir: currentPath || initialPath,
            title: mode === "attach" ? "选择要插入的项目文件夹" : "选择新建项目的父目录",
          }),
        }
      );
      if (!res.available) {
        setErr(res.detail || "当前环境不可用系统弹窗，请在下方目录浏览器点选。");
        return;
      }
      if (res.path) {
        setTarget(res.path);
        await browse(res.path);
      }
    } catch (e: any) {
      setErr(e.message);
    }
  };

  const submit = async () => {
    if (submitting) return;
    setErr("");
    if (mode === "attach") {
      const rootPath = stripQuotes(attachPath);
      if (!rootPath) {
        setErr("请先在下方点选或输入要插入的本机文件夹路径。");
        attachInputRef.current?.focus();
        return;
      }
      setSubmitting(true);
      try {
        const res = await api<{ workspace?: WorkspaceRecord }>("/api/workspace/attach", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ root_path: rootPath, name: attachName.trim() }),
        });
        onClose();
        onCompleted(res?.workspace);
      } catch (e: any) {
        setErr(e?.message || "挂载项目目录失败，请检查路径是否存在。");
      } finally {
        setSubmitting(false);
      }
      return;
    }

    const folderName = stripQuotes(createFolder);
    const parentDir = stripQuotes(createParent);
    if (!folderName) {
      setErr("请先填写「新项目文件夹名称」（例如 mfg_experiment_02）；如果要打开已有文件夹，请点右侧栏「插入目录」。");
      folderInputRef.current?.focus();
      return;
    }
    if (/[<>:"|?*\\/]/.test(folderName) || folderName === "." || folderName === ".." || folderName.includes("..")) {
      setErr("文件夹名称只能是单层合法目录名，不能包含斜杠或 <>:\"|?* 等特殊字符。");
      folderInputRef.current?.focus();
      return;
    }

    setSubmitting(true);
    try {
      const res = await api<{ workspace?: WorkspaceRecord }>("/api/workspace/create", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          folder_name: folderName,
          parent_dir: parentDir,
          init_readme: true,
        }),
      });
      onClose();
      onCompleted(res?.workspace);
    } catch (e: any) {
      setErr(e?.message || "创建项目目录失败，请检查目标父目录权限与路径。");
    } finally {
      setSubmitting(false);
    }
  };

  const createPreview = (() => {
    const p = createParent.trim();
    const f = createFolder.trim();
    if (!f) return p ? `将在 ${p} 下新建项目文件夹` : "先选父目录再填写新项目名";
    const sep = p.endsWith("\\") || p.endsWith("/") ? "" : "\\";
    return p ? `将创建并打开：${p}${sep}${f}` : `将在当前工作区同级创建：${f}`;
  })();

  return (
    <motion.div
      initial={{ opacity: 0 }}
      animate={{ opacity: 1 }}
      transition={{ duration: 0.16 }}
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/30 p-4"
      onMouseDown={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <motion.div
        initial={IOS_MODAL_INITIAL}
        animate={IOS_MODAL_ANIMATE}
        transition={IOS_SPRING_SNAPPY}
        className="surface-popover w-full max-w-[648px] overflow-hidden rounded-2xl"
      >
        <div className="flex h-12 items-center justify-between border-b border-[var(--border)] bg-[var(--bg-rail)] px-5">
          <div className="flex items-center gap-2">
            <FolderOpen strokeWidth={1.65} className="h-4 w-4 text-[var(--ink-secondary)]" />
            <h3 className="m-0 text-[15px] font-semibold text-[var(--ink)]">
              {mode === "attach" ? "插入已有本机项目目录" : "新建项目目录并打开"}
            </h3>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="btn-press rounded-md p-1.5 text-[var(--ink-muted)] hover:bg-[var(--bg-hover)] hover:text-[var(--ink)]"
          >
            <X strokeWidth={1.65} className="h-4 w-4" />
          </button>
        </div>

        <div className="space-y-3 p-5">
          {mode === "attach" ? (
            <>
              <div>
                <label className="mb-1 block text-[12px] font-medium text-[var(--ink-secondary)]">
                  本机文件夹路径
                </label>
                <div className="flex gap-2">
                  <input
                    ref={attachInputRef}
                    value={attachPath}
                    onChange={(e) => {
                      setAttachPath(e.target.value);
                      if (err) setErr("");
                    }}
                    onKeyDown={(e) => {
                      if (e.key === "Enter") {
                        e.preventDefault();
                        submit();
                      }
                    }}
                    placeholder="在下方目录浏览器点选，或点击右侧系统弹窗"
                    className="h-9 flex-1 rounded-lg border border-[var(--border-strong)] bg-[var(--bg-canvas)] px-3 text-[12.5px] font-mono-code text-[var(--ink)]"
                  />
                  <button
                    type="button"
                    onClick={pickNative}
                    className="inline-flex h-9 items-center gap-1.5 rounded-lg border border-[var(--border-strong)] bg-[var(--bg-subtle)] px-3 text-[12.5px] font-medium text-[var(--ink)] hover:bg-[var(--bg-hover)]"
                  >
                    <Monitor className="h-3.5 w-3.5 text-[var(--accent)]" />
                    <span>系统弹窗</span>
                  </button>
                </div>
              </div>
              <div>
                <label className="mb-1 block text-[12px] font-medium text-[var(--ink-secondary)]">
                  显示别名（可选，留空自动取文件夹名）
                </label>
                <input
                  value={attachName}
                  onChange={(e) => setAttachName(e.target.value)}
                  placeholder="例如：MFG 实验仓库"
                  className="h-9 w-full rounded-lg border border-[var(--border-strong)] bg-[var(--bg-canvas)] px-3 text-[13px] text-[var(--ink)]"
                />
              </div>
            </>
          ) : (
            <>
              <div>
                <label className="mb-1 block text-[12px] font-medium text-[var(--ink-secondary)]">
                  新项目文件夹名称 <span className="text-[var(--danger)]">*</span>
                </label>
                <input
                  ref={folderInputRef}
                  id="inputCreateFolderName"
                  value={createFolder}
                  onChange={(e) => {
                    setCreateFolder(e.target.value);
                    if (err) setErr("");
                  }}
                  onKeyDown={(e) => {
                    if (e.key === "Enter") {
                      e.preventDefault();
                      submit();
                    }
                  }}
                  placeholder="必填，例如：mfg_experiment_02"
                  className="h-9 w-full rounded-lg border border-[var(--border-strong)] bg-[var(--bg-canvas)] px-3 text-[13px] text-[var(--ink)]"
                />
              </div>
              <div>
                <label className="mb-1 block text-[12px] font-medium text-[var(--ink-secondary)]">
                  目标父目录
                </label>
                <div className="flex gap-2">
                  <input
                    value={createParent}
                    onChange={(e) => setCreateParent(e.target.value)}
                    placeholder="留空自动使用当前工作区上级目录"
                    className="h-9 flex-1 rounded-lg border border-[var(--border-strong)] bg-[var(--bg-canvas)] px-3 text-[12.5px] font-mono-code text-[var(--ink)]"
                  />
                  <button
                    type="button"
                    onClick={pickNative}
                    className="inline-flex h-9 items-center gap-1.5 rounded-lg border border-[var(--border-strong)] bg-[var(--bg-subtle)] px-3 text-[12.5px] font-medium text-[var(--ink)] hover:bg-[var(--bg-hover)]"
                  >
                    <Monitor className="h-3.5 w-3.5 text-[var(--accent)]" />
                    <span>系统弹窗</span>
                  </button>
                </div>
                <div className="mt-1.5 text-[11.5px] font-mono-code text-[var(--ok)]">{createPreview}</div>
              </div>
            </>
          )}

          {/* Interactive Host Directory Browser */}
          <div className="overflow-hidden rounded-xl border border-[var(--border)] bg-[var(--bg-subtle)]">
            <div className="flex flex-wrap items-center gap-1.5 border-b border-[var(--border)] bg-[var(--bg-canvas)] px-3 py-2">
              <span className="inline-flex items-center gap-1 text-[11px] font-medium text-[var(--ink-muted)]">
                <HardDrive className="h-3 w-3" /> 磁盘
              </span>
              {drives.map((d) => (
                <button
                  key={d}
                  type="button"
                  onClick={() => browse(d)}
                  className="rounded-md border border-[var(--border)] bg-[var(--bg-subtle)] px-2 py-0.5 text-[11.5px] font-mono-code text-[var(--ink)] hover:border-[var(--accent-border)] hover:bg-[var(--accent-soft)] hover:text-[var(--accent)]"
                >
                  {d}
                </button>
              ))}
              <span className="ml-1 text-[11px] font-medium text-[var(--ink-muted)]">快捷</span>
              {shortcuts.map((sc) => (
                <button
                  key={sc.path}
                  type="button"
                  onClick={() => browse(sc.path)}
                  className="rounded-md border border-[var(--border)] bg-[var(--bg-subtle)] px-2 py-0.5 text-[11.5px] text-[var(--ink-secondary)] hover:border-[var(--accent-border)] hover:bg-[var(--accent-soft)] hover:text-[var(--accent)]"
                >
                  {sc.label}
                </button>
              ))}
            </div>

            <div className="flex items-center justify-between gap-2 border-b border-[var(--border)] px-3 py-1.5">
              <button
                type="button"
                onClick={() => currentPath && browse(parentPath || "")}
                disabled={!currentPath}
                className="inline-flex items-center gap-1 rounded-md border border-[var(--border)] bg-[var(--bg-canvas)] px-2 py-1 text-[11.5px] text-[var(--ink)] hover:bg-[var(--bg-hover)] disabled:opacity-40"
              >
                <FolderUp className="h-3.5 w-3.5" />
                <span>上一级</span>
              </button>
              <span className="flex-1 truncate text-[11.5px] font-mono-code text-[var(--ink-secondary)]">
                {currentPath || "此电脑（磁盘列表）"}
              </span>
              <button
                type="button"
                disabled={!currentPath}
                onClick={() => currentPath && setTarget(currentPath)}
                className="rounded-md bg-[var(--accent-soft)] px-2.5 py-1 text-[11.5px] font-medium text-[var(--accent)] hover:bg-[var(--accent-soft-2)] disabled:opacity-40"
              >
                选用当前目录
              </button>
            </div>

            <div id="dirBrowseList" className="quiet-scroll max-h-[210px] bg-[var(--bg-canvas)] p-1.5">
              {browsing ? (
                <div className="px-3 py-6 text-center text-[12px] text-[var(--ink-muted)]">
                  正在读取本机目录...
                </div>
              ) : dirs.length === 0 ? (
                <div className="px-3 py-6 text-center text-[12px] text-[var(--ink-muted)]">
                  该目录下无子文件夹，可直接点击上方「选用当前目录」
                </div>
              ) : (
                dirs.map((d) => {
                  const active = selectedPath.toLowerCase() === d.path.toLowerCase();
                  return (
                    <div
                      key={d.path}
                      onClick={() => (d.is_drive ? browse(d.path) : setTarget(d.path))}
                      onDoubleClick={() => browse(d.path)}
                      className={`flex cursor-pointer items-center justify-between gap-2 rounded-lg px-2.5 py-1.5 text-[12.5px] transition-colors ${
                        active
                          ? "bg-[var(--accent-soft)] font-medium text-[var(--accent)]"
                          : "text-[var(--ink)] hover:bg-[var(--bg-subtle)]"
                      }`}
                    >
                      <span className="flex min-w-0 items-center gap-2 truncate">
                        <Folder className="h-3.5 w-3.5 shrink-0 text-[var(--accent-amber)]" />
                        <span className="truncate">{d.name}</span>
                      </span>
                      <button
                        type="button"
                        onClick={(e) => {
                          e.stopPropagation();
                          browse(d.path);
                        }}
                        className="inline-flex items-center gap-0.5 rounded px-1.5 py-0.5 text-[11px] text-[var(--ink-muted)] hover:bg-[var(--bg-hover)] hover:text-[var(--ink)]"
                      >
                        <span>进入</span>
                        <ChevronRight className="h-3 w-3" />
                      </button>
                    </div>
                  );
                })
              )}
            </div>
          </div>

          {err && (
            <div
              id="wsModalError"
              className="rounded-lg border border-red-200 bg-[var(--danger-soft)] px-3 py-2 text-[12px] text-[var(--danger)]"
            >
              {err}
            </div>
          )}
        </div>

        <div className="flex justify-end gap-2 border-t border-[var(--border)] bg-[var(--bg-rail)] px-5 py-3">
          <button
            type="button"
            disabled={submitting}
            onClick={onClose}
            className="btn-press h-9 rounded-lg border border-[var(--border-strong)] bg-[var(--bg-canvas)] px-4 text-[13px] text-[var(--ink)] hover:bg-[var(--bg-subtle)] disabled:opacity-45"
          >
            取消
          </button>
          <button
            id="btnSubmitWorkspaceModal"
            type="button"
            disabled={submitting}
            onClick={submit}
            className="btn-primary h-9 rounded-lg px-4 text-[13px] font-medium disabled:opacity-50"
          >
            {submitting
              ? mode === "attach"
                ? "挂载中"
                : "创建中"
              : mode === "attach"
              ? "插入项目"
              : "创建并打开"}
          </button>
        </div>
      </motion.div>
    </motion.div>
  );
};
