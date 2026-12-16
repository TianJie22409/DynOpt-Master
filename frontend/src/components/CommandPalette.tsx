import React, { useEffect, useMemo, useRef, useState } from "react";
import { AnimatePresence, motion } from "motion/react";
import { CornerDownLeft, Search } from "lucide-react";
import { IOS_MODAL_ANIMATE, IOS_MODAL_EXIT, IOS_MODAL_INITIAL, IOS_SPRING_SNAPPY } from "@/lib/motion";

export interface PaletteAction {
  id: string;
  label: string;
  hint?: string;
  shortcut?: string;
  run: () => void;
}

interface CommandPaletteProps {
  open: boolean;
  onClose: () => void;
  actions: PaletteAction[];
}

export const CommandPalette: React.FC<CommandPaletteProps> = ({ open, onClose, actions }) => {
  const [query, setQuery] = useState("");
  const [activeIdx, setActiveIdx] = useState(0);
  const inputRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    if (open) {
      setQuery("");
      setActiveIdx(0);
      setTimeout(() => inputRef.current?.focus(), 10);
    }
  }, [open]);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) return actions;
    return actions.filter(
      (a) => a.label.toLowerCase().includes(q) || (a.hint || "").toLowerCase().includes(q)
    );
  }, [actions, query]);

  useEffect(() => {
    setActiveIdx(0);
  }, [query]);

  const trigger = (act: PaletteAction | undefined) => {
    if (!act) return;
    onClose();
    act.run();
  };

  return (
    <AnimatePresence>
      {open && (
        <motion.div
          key="spotlightBackdrop"
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
          exit={{ opacity: 0 }}
          transition={{ duration: 0.16 }}
          className="fixed inset-0 z-50 flex items-start justify-center bg-black/30 pt-[14vh]"
          onMouseDown={(e) => {
            if (e.target === e.currentTarget) onClose();
          }}
        >
          <motion.div
            key="spotlightSheet"
            initial={IOS_MODAL_INITIAL}
            animate={IOS_MODAL_ANIMATE}
            exit={IOS_MODAL_EXIT}
            transition={IOS_SPRING_SNAPPY}
            className="surface-popover w-full max-w-[540px] overflow-hidden rounded-2xl"
          >
            <div className="flex items-center gap-3 border-b border-[var(--border)] px-4 py-3">
              <Search strokeWidth={1.65} className="h-4 w-4 text-[var(--ink-muted)]" />
              <input
                ref={inputRef}
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Escape") onClose();
                  else if (e.key === "ArrowDown") {
                    e.preventDefault();
                    setActiveIdx((i) => (filtered.length ? (i + 1) % filtered.length : 0));
                  } else if (e.key === "ArrowUp") {
                    e.preventDefault();
                    setActiveIdx((i) => (filtered.length ? (i - 1 + filtered.length) % filtered.length : 0));
                  } else if (e.key === "Enter") {
                    e.preventDefault();
                    trigger(filtered[activeIdx]);
                  }
                }}
                placeholder="搜索命令、面板或操作"
                className="flex-1 border-none bg-transparent text-[14px] text-[var(--ink)] outline-none placeholder:text-[var(--ink-muted)]"
              />
              <kbd className="keycap">Esc</kbd>
            </div>

            <div className="quiet-scroll max-h-[340px] p-2">
              {filtered.length === 0 ? (
                <div className="px-3 py-8 text-center text-[13px] text-[var(--ink-muted)]">
                  未找到匹配操作
                </div>
              ) : (
                filtered.map((act, idx) => (
                  <button
                    key={act.id}
                    type="button"
                    onMouseEnter={() => setActiveIdx(idx)}
                    onClick={() => trigger(act)}
                    className={`btn-press flex w-full items-center justify-between gap-3 rounded-lg px-3 py-2 text-left text-[13px] ${
                      idx === activeIdx
                        ? "bg-[var(--accent-soft)] text-[var(--accent)]"
                        : "text-[var(--ink)] hover:bg-[var(--bg-hover)]"
                    }`}
                  >
                    <div className="min-w-0 flex-1">
                      <div className="truncate font-medium">{act.label}</div>
                      {act.hint && (
                        <div className="truncate text-[12px] text-[var(--ink-muted)]">{act.hint}</div>
                      )}
                    </div>
                    <div className="flex items-center gap-1.5 text-[11px] text-[var(--ink-muted)]">
                      {act.shortcut && <kbd className="keycap">{act.shortcut}</kbd>}
                      {idx === activeIdx && (
                        <CornerDownLeft strokeWidth={1.65} className="h-3.5 w-3.5 text-[var(--accent)]" />
                      )}
                    </div>
                  </button>
                ))
              )}
            </div>
          </motion.div>
        </motion.div>
      )}
    </AnimatePresence>
  );
};
