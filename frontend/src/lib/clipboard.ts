/**
 * 通用可靠剪贴板与输入框编辑辅助（兼容 Chrome/Edge、非 HTTPS 局域网及 Electron 桌面壳）。
 */

export async function copyTextToClipboard(text: string): Promise<boolean> {
  if (!text) return false;
  try {
    if (navigator.clipboard && typeof navigator.clipboard.writeText === "function") {
      await navigator.clipboard.writeText(text);
      return true;
    }
  } catch {
    // 降级到 execCommand("copy")
  }

  // 保存当前选区，避免降级复制导致页面拖选高亮闪烁或丢失
  const sel = window.getSelection();
  const savedRanges: Range[] = [];
  if (sel && sel.rangeCount > 0) {
    for (let i = 0; i < sel.rangeCount; i += 1) {
      savedRanges.push(sel.getRangeAt(i).cloneRange());
    }
  }
  const activeEl = document.activeElement as HTMLElement | null;

  let ok = false;
  try {
    const ta = document.createElement("textarea");
    ta.value = text;
    ta.setAttribute("readonly", "true");
    ta.style.position = "fixed";
    ta.style.left = "-9999px";
    ta.style.top = "-9999px";
    ta.style.opacity = "0";
    document.body.appendChild(ta);
    ta.focus();
    ta.select();
    ta.setSelectionRange(0, text.length);
    ok = document.execCommand("copy");
    document.body.removeChild(ta);
  } catch {
    ok = false;
  } finally {
    try {
      if (activeEl && typeof activeEl.focus === "function" && activeEl !== document.body) {
        activeEl.focus({ preventScroll: true });
      }
      if (sel && savedRanges.length > 0) {
        sel.removeAllRanges();
        for (const r of savedRanges) sel.addRange(r);
      }
    } catch {
      // ignore selection restore errors
    }
  }
  return ok;
}

export async function readTextFromClipboard(): Promise<string | null> {
  try {
    if (navigator.clipboard && typeof navigator.clipboard.readText === "function") {
      return await navigator.clipboard.readText();
    }
  } catch {
    // 浏览器未授权剪贴板读取时返回 null，由调用方提示使用 Ctrl+V
  }
  return null;
}

function setNativeEditableValue(el: HTMLInputElement | HTMLTextAreaElement, nextValue: string): void {
  const proto =
    el instanceof HTMLTextAreaElement
      ? window.HTMLTextAreaElement.prototype
      : window.HTMLInputElement.prototype;
  const descriptor = Object.getOwnPropertyDescriptor(proto, "value");
  if (descriptor && typeof descriptor.set === "function") {
    descriptor.set.call(el, nextValue);
  } else {
    el.value = nextValue;
  }
  el.dispatchEvent(new Event("input", { bubbles: true }));
}

export function insertTextIntoEditable(
  el: HTMLInputElement | HTMLTextAreaElement,
  text: string,
  selStart?: number | null,
  selEnd?: number | null
): void {
  if (el.readOnly || el.disabled) return;
  el.focus();
  const start = selStart ?? el.selectionStart ?? el.value.length;
  const end = selEnd ?? el.selectionEnd ?? start;
  try {
    el.setSelectionRange(start, end);
  } catch {
    // 部分 input type 不支持 setSelectionRange
  }
  try {
    if (document.execCommand("insertText", false, text)) {
      return;
    }
  } catch {
    // fallback below
  }
  const next = el.value.slice(0, start) + text + el.value.slice(end);
  setNativeEditableValue(el, next);
  try {
    const caret = start + text.length;
    el.setSelectionRange(caret, caret);
  } catch {
    // ignore
  }
}

export function deleteSelectionInEditable(
  el: HTMLInputElement | HTMLTextAreaElement,
  selStart?: number | null,
  selEnd?: number | null
): void {
  insertTextIntoEditable(el, "", selStart, selEnd);
}
