import React, { useEffect, useLayoutEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";
import {
  ClipboardCopy,
  ClipboardPaste,
  Copy,
  CornerUpLeft,
  Link2,
  MessageSquareQuote,
  Scissors,
  TextSelect,
} from "lucide-react";
import {
  copyTextToClipboard,
  deleteSelectionInEditable,
  insertTextIntoEditable,
  readTextFromClipboard,
} from "@/lib/clipboard";

interface TextContextMenuProps {
  onInsertToPrompt?: (text: string) => void;
  onReplacePrompt?: (text: string) => void;
  onToast: (msg: string) => void;
}

type EditableEl = HTMLInputElement | HTMLTextAreaElement;

interface MenuSnapshot {
  x: number;
  y: number;
  kind: "editable" | "text";
  editableEl: EditableEl | null;
  editableReadOnly: boolean;
  editableSelStart: number;
  editableSelEnd: number;
  selectedText: string;
  blockKind: string | null;
  blockLabel: string;
  blockText: string;
  blockContentEl: HTMLElement | null;
  linkHref: string | null;
}

const TEXT_INPUT_TYPES = new Set(["", "text", "search", "url", "email", "password", "tel", "number"]);

function isTextEditableElement(el: Element | null): el is EditableEl {
  if (!el) return false;
  if (el instanceof HTMLTextAreaElement) return !el.disabled;
  if (el instanceof HTMLInputElement) {
    return !el.disabled && TEXT_INPUT_TYPES.has((el.type || "").toLowerCase());
  }
  return false;
}

interface CtxBtnProps {
  icon: React.ReactNode;
  label: string;
  shortcut?: string;
  disabled?: boolean;
  onClick: () => void;
}

const CtxBtn: React.FC<CtxBtnProps> = ({ icon, label, shortcut, disabled, onClick }) => (
  <button
    type="button"
    disabled={disabled}
    onClick={onClick}
    className="flex w-full items-center justify-between gap-3 rounded-lg px-2.5 py-1.5 text-left text-[12.5px] text-[var(--ink)] transition-colors hover:bg-[var(--bg-hover)] disabled:cursor-not-allowed disabled:opacity-40"
  >
    <span className="flex min-w-0 items-center gap-2 truncate">
      <span className="text-[var(--ink-secondary)]">{icon}</span>
      <span className="truncate">{label}</span>
    </span>
    {shortcut && (
      <span className="shrink-0 font-mono-code text-[10.5px] text-[var(--ink-muted)]">{shortcut}</span>
    )}
  </button>
);

const CtxDivider: React.FC = () => <div className="my-1 h-px bg-[var(--border)]" />;

export const TextContextMenu: React.FC<TextContextMenuProps> = ({
  onInsertToPrompt,
  onReplacePrompt,
  onToast,
}) => {
  const [menu, setMenu] = useState<MenuSnapshot | null>(null);
  const [pos, setPos] = useState<{ left: number; top: number }>({ left: 0, top: 0 });
  const menuRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    const onContextMenu = (e: MouseEvent) => {
      // 已经由专属右键菜单（如右侧项目文件树）接管时绝不覆盖
      if (e.defaultPrevented) return;
      const target = e.target as HTMLElement | null;
      if (!target) return;
      if (target.closest("#workspaceContextMenu") || target.closest("#textContextMenu")) return;
      // CodeMirror 编辑器区域交由系统/Electron 编辑菜单处理
      if (target.closest(".cm-editor")) return;

      const desktopBridge = (window as any).dynoptDesktop;
      const isDesktop = Boolean(desktopBridge?.isDesktop);
      const hasNativeMenu = Boolean(desktopBridge?.hasNativeContextMenu);

      // 1. 输入框 / 文本域（Electron 旧安装包无原生菜单，或有拖选文字时接管）
      const editableEl = isTextEditableElement(target) ? target : null;
      if (editableEl) {
        const start = editableEl.selectionStart ?? 0;
        const end = editableEl.selectionEnd ?? start;
        const selected = end > start ? editableEl.value.slice(start, end) : "";
        // 已内置 Electron 原生右键菜单且未拖选时，让系统原生菜单提供撤销/重做/粘贴
        if (hasNativeMenu && !selected) return;
        // 普通浏览器中未拖选时保留浏览器原生输入框右键菜单
        if (!isDesktop && !selected) return;

        e.preventDefault();
        setMenu({
          x: e.clientX,
          y: e.clientY,
          kind: "editable",
          editableEl,
          editableReadOnly: Boolean(editableEl.readOnly),
          editableSelStart: start,
          editableSelEnd: end,
          selectedText: selected,
          blockKind: null,
          blockLabel: "",
          blockText: "",
          blockContentEl: null,
          linkHref: null,
        });
        return;
      }

      // 2. 页面拖选文字或聊天消息区块右键菜单
      const selObj = window.getSelection();
      const selectedText = selObj ? selObj.toString() : "";
      const hasSelection = selectedText.trim().length > 0;

      const copyBlock = target.closest<HTMLElement>("[data-copy-block]");
      const blockKind = copyBlock?.dataset.copyBlock || null;
      const blockLabel = copyBlock?.dataset.copyLabel || "";
      const blockContentEl =
        (copyBlock?.querySelector<HTMLElement>("[data-copy-content]") as HTMLElement | null) || copyBlock;
      const blockText = (copyBlock?.dataset.copyText ?? blockContentEl?.innerText ?? "").trim();

      const anchor = target.closest<HTMLAnchorElement>("a[href]");
      const rawHref = anchor?.getAttribute("href") || "";
      const linkHref =
        anchor && rawHref && !rawHref.startsWith("#") && !rawHref.startsWith("javascript:") && !rawHref.startsWith("dynopt-file://")
          ? anchor.href
          : null;

      if (!hasSelection && !copyBlock && !(isDesktop && !hasNativeMenu && linkHref)) {
        return;
      }

      e.preventDefault();
      setMenu({
        x: e.clientX,
        y: e.clientY,
        kind: "text",
        editableEl: null,
        editableReadOnly: false,
        editableSelStart: 0,
        editableSelEnd: 0,
        selectedText,
        blockKind,
        blockLabel,
        blockText,
        blockContentEl,
        linkHref,
      });
    };

    document.addEventListener("contextmenu", onContextMenu);
    return () => document.removeEventListener("contextmenu", onContextMenu);
  }, []);

  useEffect(() => {
    if (!menu) return;
    const close = () => setMenu(null);
    const onMouseDown = (ev: MouseEvent) => {
      if (menuRef.current && menuRef.current.contains(ev.target as Node)) return;
      close();
    };
    const onKeyDown = (ev: KeyboardEvent) => {
      if (ev.key === "Escape") close();
    };
    const onScroll = (ev: Event) => {
      if (menuRef.current && menuRef.current.contains(ev.target as Node)) return;
      close();
    };
    window.addEventListener("mousedown", onMouseDown, true);
    window.addEventListener("keydown", onKeyDown);
    window.addEventListener("resize", close);
    window.addEventListener("scroll", onScroll, true);
    return () => {
      window.removeEventListener("mousedown", onMouseDown, true);
      window.removeEventListener("keydown", onKeyDown);
      window.removeEventListener("resize", close);
      window.removeEventListener("scroll", onScroll, true);
    };
  }, [menu]);

  useLayoutEffect(() => {
    if (!menu) return;
    const margin = 8;
    const el = menuRef.current;
    const rect = el ? el.getBoundingClientRect() : { width: 224, height: 180 };
    const left = Math.max(margin, Math.min(menu.x, window.innerWidth - rect.width - margin));
    const top = Math.max(margin, Math.min(menu.y, window.innerHeight - rect.height - margin));
    setPos({ left, top });
  }, [menu]);

  if (!menu) return null;

  const close = () => setMenu(null);

  const handleCopySelected = async () => {
    const text = menu.selectedText;
    close();
    if (!text) return;
    const ok = await copyTextToClipboard(text);
    const charCount = text.trim().length;
    onToast(ok ? `已复制选中内容（${charCount} 字）` : "复制失败，请使用 Ctrl+C");
  };

  const handleCopyBlock = async () => {
    const text = menu.blockText;
    const label = menu.blockLabel || "整条内容";
    close();
    if (!text) return;
    const ok = await copyTextToClipboard(text);
    onToast(ok ? `已复制${label}` : "复制失败，请手动 Ctrl+C");
  };

  const handleQuoteSelected = () => {
    const text = menu.selectedText.trim();
    close();
    if (!text || !onInsertToPrompt) return;
    const quoted = text
      .split(/\r?\n/)
      .map((line) => `> ${line}`)
      .join("\n");
    onInsertToPrompt(`${quoted}\n\n`);
  };

  const handleSelectBlock = () => {
    const targetEl = menu.blockContentEl;
    close();
    if (!targetEl) return;
    try {
      const range = document.createRange();
      range.selectNodeContents(targetEl);
      const sel = window.getSelection();
      if (sel) {
        sel.removeAllRanges();
        sel.addRange(range);
      }
    } catch {
      // ignore
    }
  };

  const handleFillPrompt = () => {
    const text = menu.blockText;
    close();
    if (!text || !onReplacePrompt) return;
    onReplacePrompt(text);
  };

  const handleCopyLink = async () => {
    const href = menu.linkHref;
    close();
    if (!href) return;
    const ok = await copyTextToClipboard(href);
    onToast(ok ? "已复制链接地址" : "复制链接失败");
  };

  const handleEditableCut = async () => {
    const { editableEl, editableSelStart, editableSelEnd, selectedText, editableReadOnly } = menu;
    close();
    if (!editableEl || editableReadOnly || !selectedText) return;
    const ok = await copyTextToClipboard(selectedText);
    if (ok) {
      deleteSelectionInEditable(editableEl, editableSelStart, editableSelEnd);
      onToast("已剪切选中内容");
    } else {
      onToast("剪切失败，请使用 Ctrl+X");
    }
  };

  const handleEditablePaste = async () => {
    const { editableEl, editableSelStart, editableSelEnd, editableReadOnly } = menu;
    close();
    if (!editableEl || editableReadOnly) return;
    const clip = await readTextFromClipboard();
    if (clip === null) {
      onToast("请使用 Ctrl+V 粘贴剪贴板内容");
      return;
    }
    insertTextIntoEditable(editableEl, clip, editableSelStart, editableSelEnd);
  };

  const handleEditableSelectAll = () => {
    const { editableEl } = menu;
    close();
    if (!editableEl) return;
    editableEl.focus();
    editableEl.select();
  };

  const hasSelection = menu.selectedText.trim().length > 0;
  const hasBlock = Boolean(menu.blockText);
  const fullCopyLabel =
    menu.blockKind === "user"
      ? "复制整条提问"
      : menu.blockKind === "assistant"
      ? "复制整条回答"
      : "复制整条内容";

  return createPortal(
    <div
      id="textContextMenu"
      ref={menuRef}
      style={{ left: pos.left, top: pos.top }}
      onMouseDown={(e) => e.preventDefault()}
      onContextMenu={(e) => e.preventDefault()}
      className="surface-popover fixed z-[95] w-[224px] rounded-xl p-1.5 shadow-xl"
    >
      {menu.kind === "editable" ? (
        <>
          <CtxBtn
            icon={<Scissors className="h-3.5 w-3.5" />}
            label="剪切"
            shortcut="Ctrl+X"
            disabled={!hasSelection || menu.editableReadOnly}
            onClick={handleEditableCut}
          />
          <CtxBtn
            icon={<Copy className="h-3.5 w-3.5" />}
            label="复制"
            shortcut="Ctrl+C"
            disabled={!hasSelection}
            onClick={handleCopySelected}
          />
          <CtxBtn
            icon={<ClipboardPaste className="h-3.5 w-3.5" />}
            label="粘贴"
            shortcut="Ctrl+V"
            disabled={menu.editableReadOnly}
            onClick={handleEditablePaste}
          />
          <CtxDivider />
          <CtxBtn
            icon={<TextSelect className="h-3.5 w-3.5" />}
            label="全选"
            shortcut="Ctrl+A"
            onClick={handleEditableSelectAll}
          />
        </>
      ) : (
        <>
          {hasSelection && (
            <>
              <CtxBtn
                icon={<Copy className="h-3.5 w-3.5" />}
                label="复制选中内容"
                shortcut="Ctrl+C"
                onClick={handleCopySelected}
              />
              {onInsertToPrompt && (
                <CtxBtn
                  icon={<MessageSquareQuote className="h-3.5 w-3.5" />}
                  label="引用到输入框"
                  onClick={handleQuoteSelected}
                />
              )}
            </>
          )}

          {hasSelection && (hasBlock || menu.linkHref) && <CtxDivider />}

          {hasBlock && (
            <>
              <CtxBtn
                icon={<ClipboardCopy className="h-3.5 w-3.5" />}
                label={fullCopyLabel}
                onClick={handleCopyBlock}
              />
              {menu.blockKind === "user" && onReplacePrompt && (
                <CtxBtn
                  icon={<CornerUpLeft className="h-3.5 w-3.5" />}
                  label="填入输入框重新编辑"
                  onClick={handleFillPrompt}
                />
              )}
              <CtxBtn
                icon={<TextSelect className="h-3.5 w-3.5" />}
                label="全选本条内容"
                onClick={handleSelectBlock}
              />
            </>
          )}

          {menu.linkHref && (
            <>
              {hasBlock && <CtxDivider />}
              <CtxBtn
                icon={<Link2 className="h-3.5 w-3.5" />}
                label="复制链接地址"
                onClick={handleCopyLink}
              />
            </>
          )}
        </>
      )}
    </div>,
    document.body
  );
};
