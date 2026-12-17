import React, { useState } from "react";
import { AnimatePresence, motion } from "motion/react";
import { Check, Clock, CornerDownRight, FileText, Image as ImageIcon, Pencil, Trash2, X } from "lucide-react";
import { IOS_SPRING, IOS_SPRING_SNAPPY } from "@/lib/motion";
import type { QueuedMessageItem } from "@/types";

interface QueuedMessagesBarProps {
  items: QueuedMessageItem[];
  streaming: boolean;
  onInsertNow: (id: string) => void;
  onEditSave: (id: string, nextText: string) => void;
  onCancelItem: (id: string) => void;
}

export const QueuedMessagesBar: React.FC<QueuedMessagesBarProps> = ({
  items,
  streaming,
  onInsertNow,
  onEditSave,
  onCancelItem,
}) => {
  const [editingId, setEditingId] = useState<string | null>(null);
  const [draft, setDraft] = useState("");

  if (!items || items.length === 0) return null;

  const startEdit = (item: QueuedMessageItem) => {
    setEditingId(item.id);
    setDraft(item.text);
  };

  const commitEdit = (id: string) => {
    const clean = draft.trim();
    if (!clean) return;
    onEditSave(id, clean);
    setEditingId(null);
    setDraft("");
  };

  return (
    <motion.div
      id="sendAfterQueueBox"
      initial={{ opacity: 0, y: 6 }}
      animate={{ opacity: 1, y: 0 }}
      exit={{ opacity: 0, y: 4 }}
      transition={IOS_SPRING}
      className="surface-card mb-2 overflow-hidden rounded-xl border-[var(--border-strong)]"
    >
      <div className="flex items-center justify-between gap-2 border-b border-[var(--border)] bg-[var(--bg-rail)] px-3 py-2 text-[12px]">
        <span className="inline-flex items-center gap-1.5 font-medium text-[var(--accent)]">
          <Clock strokeWidth={1.65} className="h-3.5 w-3.5" />
          <span>
            {streaming
              ? `待本轮后发送（${items.length}）`
              : `排队消息已暂停（${items.length}）`}
          </span>
        </span>
        <span className="truncate text-[11px] text-[var(--ink-muted)]">
          {streaming ? "默认本轮后顺次发送，点「立即插入」并入当前轮" : "可立即发送、编辑或取消"}
        </span>
      </div>

      <div className="divide-y divide-[var(--border)]">
        <AnimatePresence initial={false}>
          {items.map((item, idx) => {
            const isEditing = editingId === item.id;
            return (
              <motion.div
                key={item.id}
                initial={{ opacity: 0, y: -4 }}
                animate={{ opacity: 1, y: 0 }}
                exit={{ opacity: 0, y: -4 }}
                transition={IOS_SPRING_SNAPPY}
                className="px-3 py-2"
              >
                {isEditing ? (
                  <div className="flex items-center gap-2">
                    <input
                      autoFocus
                      value={draft}
                      onChange={(e) => setDraft(e.target.value)}
                      onKeyDown={(e) => {
                        if (e.key === "Enter") {
                          e.preventDefault();
                          commitEdit(item.id);
                        } else if (e.key === "Escape") {
                          setEditingId(null);
                        }
                      }}
                      className="h-8 min-w-0 flex-1 rounded-lg border border-[var(--accent)] bg-[var(--bg-canvas)] px-2.5 text-[13px] text-[var(--ink)] outline-none"
                    />
                    <button
                      type="button"
                      onClick={() => commitEdit(item.id)}
                      className="btn-primary inline-flex h-7 items-center gap-1 rounded-md px-2.5 text-[12px] font-medium"
                    >
                      <Check strokeWidth={1.65} className="h-3.5 w-3.5" />
                      <span>保存</span>
                    </button>
                    <button
                      type="button"
                      onClick={() => setEditingId(null)}
                      className="btn-press inline-flex h-7 items-center gap-1 rounded-md border border-[var(--border-strong)] bg-[var(--bg-rail)] px-2.5 text-[12px] text-[var(--ink-secondary)] hover:bg-[var(--bg-subtle)]"
                    >
                      <X strokeWidth={1.65} className="h-3.5 w-3.5" />
                      <span>放弃</span>
                    </button>
                  </div>
                ) : (
                  <div className="flex items-center justify-between gap-3">
                    <div className="flex min-w-0 flex-1 items-center gap-2">
                      <span className="flex h-5 w-5 shrink-0 items-center justify-center rounded border border-[var(--border)] bg-[var(--bg-rail)] font-mono-code text-[11px] font-medium text-[var(--ink-secondary)]">
                        {idx + 1}
                      </span>
                      <span className="truncate text-[13px] text-[var(--ink)]">
                        {item.text ||
                          (item.files?.length && item.images.length
                            ? "仅包含图片与文档"
                            : item.files?.length
                              ? "仅包含文档附件"
                              : "仅包含图片")}
                      </span>
                      {item.images.length > 0 && (
                        <span className="inline-flex shrink-0 items-center gap-1 font-mono-code text-[11px] text-[var(--ink-muted)]">
                          <ImageIcon strokeWidth={1.65} className="h-3.5 w-3.5" />
                          {item.images.length}
                        </span>
                      )}
                      {item.files && item.files.length > 0 && (
                        <span className="inline-flex shrink-0 items-center gap-1 font-mono-code text-[11px] text-[var(--ink-muted)]">
                          <FileText strokeWidth={1.65} className="h-3.5 w-3.5" />
                          {item.files.length}
                        </span>
                      )}
                    </div>

                    <div className="flex shrink-0 items-center gap-1">
                      <button
                        type="button"
                        data-action="insert-now"
                        title={
                          streaming
                            ? "不打断原问题，立即并入当前轮一并完成"
                            : "立即发送此排队指令"
                        }
                        onClick={() => onInsertNow(item.id)}
                        className="btn-primary inline-flex h-7 items-center gap-1 rounded-md px-2.5 text-[12px] font-medium"
                      >
                        <CornerDownRight strokeWidth={1.65} className="h-3.5 w-3.5" />
                        <span>立即插入</span>
                      </button>
                      <button
                        type="button"
                        data-action="edit-queued"
                        title="编辑此排队指令"
                        onClick={() => startEdit(item)}
                        className="btn-press inline-flex h-7 items-center gap-1 rounded-md border border-[var(--border-strong)] bg-[var(--bg-canvas)] px-2 text-[12px] text-[var(--ink-secondary)] hover:bg-[var(--bg-subtle)] hover:text-[var(--ink)]"
                      >
                        <Pencil strokeWidth={1.65} className="h-3 w-3" />
                        <span>编辑</span>
                      </button>
                      <button
                        type="button"
                        data-action="cancel-queued"
                        title="取消此排队指令"
                        onClick={() => onCancelItem(item.id)}
                        className="btn-press inline-flex h-7 items-center gap-1 rounded-md border border-[var(--border-strong)] bg-[var(--bg-canvas)] px-2 text-[12px] text-[var(--ink-secondary)] hover:border-[var(--danger)]/40 hover:bg-[var(--danger-soft)] hover:text-[var(--danger)]"
                      >
                        <Trash2 strokeWidth={1.65} className="h-3 w-3" />
                        <span>取消</span>
                      </button>
                    </div>
                  </div>
                )}
              </motion.div>
            );
          })}
        </AnimatePresence>
      </div>
    </motion.div>
  );
};
