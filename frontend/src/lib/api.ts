import type { FileLinkRequest, ModelCapabilities } from "@/types";

const FIELD_LABEL_MAP: Record<string, string> = {
  folder_name: "新项目文件夹名称",
  parent_dir: "目标父目录",
  root_path: "本机文件夹路径",
  username: "用户名",
  password: "密码",
  base_url: "接口地址",
  model: "模型名称",
  name: "名称",
};

/**
 * 将 FastAPI 返回的字符串、422 校验数组（[{loc, msg}]）或对象错误统一格式化为可读中文文本，
 * 杜绝前端界面出现 `[object Object]`。
 */
export function formatApiErrorDetail(detail: unknown, fallback: string): string {
  if (typeof detail === "string") {
    const trimmed = detail.trim();
    return trimmed || fallback;
  }
  if (Array.isArray(detail)) {
    const parts = detail
      .map((item) => {
        if (typeof item === "string") return item.trim();
        if (item && typeof item === "object") {
          const rec = item as Record<string, any>;
          const locArr = Array.isArray(rec.loc) ? rec.loc : [];
          const fieldKey = String(locArr[locArr.length - 1] || "");
          const fieldLabel = FIELD_LABEL_MAP[fieldKey] || fieldKey;
          const rawMsg = String(rec.msg || rec.message || "").trim();
          if (rec.type === "string_too_short" && fieldLabel) {
            return `请填写「${fieldLabel}」`;
          }
          if (fieldLabel && rawMsg) return `${fieldLabel}：${rawMsg}`;
          if (rawMsg) return rawMsg;
        }
        return "";
      })
      .filter(Boolean);
    return parts.length > 0 ? parts.join("；") : fallback;
  }
  if (detail && typeof detail === "object") {
    const rec = detail as Record<string, any>;
    if (typeof rec.message === "string" && rec.message.trim()) return rec.message.trim();
    if (typeof rec.msg === "string" && rec.msg.trim()) return rec.msg.trim();
    try {
      return JSON.stringify(detail);
    } catch {
      return fallback;
    }
  }
  return fallback;
}

export async function api<T = any>(url: string, opts: RequestInit = {}): Promise<T> {
  const res = await fetch(url, { credentials: "same-origin", ...opts });
  const ct = res.headers.get("content-type") || "";
  const body = ct.includes("application/json") ? await res.json() : await res.text();
  if (!res.ok) {
    const detail = typeof body === "object" && body !== null && "detail" in body ? (body as any).detail : body;
    throw new Error(formatApiErrorDetail(detail, `请求失败（HTTP ${res.status}）`));
  }
  return body as T;
}

export function artifactUrl(absPath: string, download = false): string {
  return `/api/files/artifact?path=${encodeURIComponent(absPath)}${download ? "&download=true" : ""}`;
}

export const EFFORT_SHORT_MAP: Record<string, string> = {
  "": "Default",
  none: "Off",
  disabled: "Off",
  enabled: "On",
  minimal: "Minimal",
  low: "Low",
  medium: "Medium",
  high: "High",
  xhigh: "Extra High",
  max: "Max",
};

const FRIENDLY_KM: Record<number, string> = {
  4096: "4K",
  8192: "8K",
  16384: "16K",
  32768: "32K",
  65536: "64K",
  131072: "128K",
  204800: "200K",
  262144: "256K",
  524288: "512K",
  1048576: "1M",
  2097152: "2M",
};

export function formatCtxKM(tokens: number | undefined | null): string {
  const n = Number(tokens) || 128000;
  if (FRIENDLY_KM[n]) return FRIENDLY_KM[n];
  if (n >= 1_000_000) {
    const m = n / 1_000_000;
    return (Math.abs(m - Math.round(m)) < 1e-6 ? String(Math.round(m)) : String(Number(m.toFixed(2)))) + "M";
  }
  if (n >= 1_000) {
    const k = n / 1_000;
    return (Math.abs(k - Math.round(k)) < 0.05 ? String(Math.round(k)) : String(Number(k.toFixed(1)))) + "K";
  }
  return String(n);
}

export function splitCtxToUnit(tokens: number): { num: number; unit: "K" | "M" } {
  const label = formatCtxKM(tokens);
  if (label.endsWith("M")) return { num: parseFloat(label.slice(0, -1)), unit: "M" };
  if (label.endsWith("K")) return { num: parseFloat(label.slice(0, -1)), unit: "K" };
  return { num: Math.max(4, Math.round(tokens / 1000)), unit: "K" };
}

export function formatEffortShort(effort: string | null | undefined, caps?: ModelCapabilities | null): string {
  const key = String(effort || "").trim().toLowerCase();
  if (caps && caps.supports_effort === false) return "标准模式";
  if (!key) {
    if (caps?.default_effort) return EFFORT_SHORT_MAP[caps.default_effort] || caps.default_effort;
    return "Default";
  }
  return EFFORT_SHORT_MAP[key] || key;
}

export function splitThinkContent(rawText: string): {
  thinkingText: string;
  answerText: string;
  inProgress: boolean;
} {
  const text = String(rawText ?? "");
  const thoughts: string[] = [];
  let inProgress = false;
  let cleaned = text.replace(/<think>([\s\S]*?)<\/think>/gi, (_, inner) => {
    if (inner && inner.trim()) thoughts.push(inner.trim());
    return "";
  });
  const openIdx = cleaned.search(/<think>/i);
  if (openIdx !== -1) {
    inProgress = true;
    const partial = cleaned.slice(openIdx + 7).trim();
    if (partial) thoughts.push(partial);
    cleaned = cleaned.slice(0, openIdx);
  }
  return {
    thinkingText: thoughts.join("\n\n"),
    answerText: cleaned.replace(/^\s+/, ""),
    inProgress,
  };
}

/**
 * 将 \[...\]、\(...\) 以及顶层 \begin{equation|align|gather} 转为 remark-math 标准 $ / $$ 语法，
 * 同时严格跳过围栏代码块与行内反引号代码，避免误伤代码里的反斜杠或 $ 符号。
 */
export function normalizeLatexDelimiters(input: string): string {
  const text = String(input ?? "");
  const segments = text.split(/(```[\s\S]*?```|`[^`\n]+`)/g);
  return segments
    .map((seg, idx) => {
      if (idx % 2 === 1) return seg; // 代码块或行内代码原样保留
      let out = seg;
      // 单行 $$ ... $$ 展开为多行块级公式，确保 remark-math 始终以 display 模式渲染（而非行内公式）
      out = out.replace(/\$\$([^\n$]+?)\$\$/g, (_, inner) => `\n$$\n${inner.trim()}\n$$\n`);
      // \[ ... \] -> $$\n...\n$$
      out = out.replace(/\\\[([\s\S]*?)\\\]/g, (_, inner) => `\n$$\n${inner.trim()}\n$$\n`);
      // \( ... \) -> $...$
      out = out.replace(/\\\(([\s\S]*?)\\\)/g, (_, inner) => `$${inner.trim()}$`);
      // 未包裹在 $$ 里的 \begin{equation/align/gather}...\end{...} 自动包上 $$
      out = out.replace(
        /(?<!\$)(\\begin\{(equation\*?|align\*?|aligned|gather\*?)\}[\s\S]*?\\end\{\2\})(?!\$)/g,
        (_, block) => `\n$$\n${block}\n$$\n`
      );
      return out;
    })
    .join("");
}

/* ===================== 回答内本地文件/文献超链接解析与增强 ===================== */

const PREVIEWABLE_EXT_PATTERN =
  "md|markdown|pdf|py|tex|bib|cls|sty|json|csv|tsv|txt|log|yaml|yml|toml|ini|cfg|xml|ts|tsx|js|jsx|css|html|htm|sh|ps1|bat|sql|c|cpp|h|rs|go|png|jpg|jpeg|webp|gif|svg|docx|xlsx|pptx";

const INLINE_FILE_EXT_RE = new RegExp(
  `\\.(?:${PREVIEWABLE_EXT_PATTERN})(?:#(?:page=\\d+|L\\d+(?:-L?\\d+)?)|:\\d+(?:-\\d+)?)?$`,
  "i"
);

const PROSE_PATH_RE = new RegExp(
  `(?<![A-Za-z0-9_/:])((?:[A-Za-z]:[/\\\\]|\\.\\.?[/\\\\]|(?:app|dynopt|frontend|data|runs|tests|scripts|docs|benchmark|eval|skills)[/\\\\])[^\\s\\u4e00-\\u9fff\\\`"'<>()\\[\\]{},;!?，。；！？、]+?\\.(?:${PREVIEWABLE_EXT_PATTERN})(?:#(?:page=\\d+|L\\d+(?:-L?\\d+)?))?)`,
  "gi"
);

/**
 * 供 ReactMarkdown 使用的安全 URL 白名单：在保留 XSS 防护的同时，放行本地预览所需的
 * file://、paper://、local://、/api/files/ 及相对路径。
 */
export function safeMarkdownUrlTransform(url: string): string {
  const clean = String(url || "").trim();
  if (!clean) return "";
  const lower = clean.toLowerCase();
  if (lower.startsWith("javascript:") || lower.startsWith("vbscript:") || lower.startsWith("data:")) {
    return "";
  }
  if (
    lower.startsWith("http://") ||
    lower.startsWith("https://") ||
    lower.startsWith("mailto:") ||
    lower.startsWith("file://") ||
    lower.startsWith("paper://") ||
    lower.startsWith("local://") ||
    clean.startsWith("/") ||
    clean.startsWith("./") ||
    clean.startsWith("../") ||
    clean.startsWith("#") ||
    /^[A-Za-z]:[/\\]/.test(clean)
  ) {
    return clean;
  }
  // 无 scheme 的相对路径（如 README.md、dynopt/tools/web.py）直接放行
  if (!/^[a-zA-Z][a-zA-Z0-9+.-]*:/.test(clean)) {
    return clean;
  }
  return "";
}

export function isLocalFileHref(href?: string): boolean {
  const clean = String(href || "").trim();
  if (!clean) return false;
  const lower = clean.toLowerCase();
  if (
    lower.startsWith("http://") ||
    lower.startsWith("https://") ||
    lower.startsWith("mailto:") ||
    lower.startsWith("tel:") ||
    lower.startsWith("javascript:") ||
    lower.startsWith("data:") ||
    clean.startsWith("#")
  ) {
    return false;
  }
  return true;
}

export function looksLikePreviewableFilePath(raw: string): boolean {
  const s = String(raw || "").trim();
  if (!s || s.length < 3 || s.length > 260) return false;
  const lower = s.toLowerCase();
  if (
    lower.startsWith("http://") ||
    lower.startsWith("https://") ||
    lower.startsWith("-") ||
    lower.startsWith("$")
  ) {
    return false;
  }
  if (/[;|&><(){}=*?'"`\n\r]/.test(s)) return false;
  if (!INLINE_FILE_EXT_RE.test(s)) return false;
  if (s.includes(" ")) {
    // 含空格仅允许 PDF/Word/Excel/Markdown 文献名或带路径分隔符的本地路径
    const isDocExt = /\.(?:pdf|docx|xlsx|md|markdown|pptx)(?:#page=\d+)?$/i.test(s);
    const hasSep = s.includes("/") || s.includes("\\");
    if (!isDocExt && !hasSep) return false;
    if (s.split(/\s+/).length > 18) return false;
  }
  return true;
}

export function parseFileHref(href: string, label?: string): FileLinkRequest {
  let target = String(href || "").trim();
  let page: number | undefined;
  let lineStart: number | undefined;
  let lineEnd: number | undefined;

  const fragMatch = target.match(/#(page=(\d+)|L(\d+)(?:-L?(\d+))?)$/i);
  if (fragMatch) {
    if (fragMatch[2]) page = Math.max(1, parseInt(fragMatch[2], 10));
    if (fragMatch[3]) lineStart = Math.max(1, parseInt(fragMatch[3], 10));
    if (fragMatch[4]) lineEnd = Math.max(lineStart || 1, parseInt(fragMatch[4], 10));
    target = target.slice(0, fragMatch.index);
  } else if (!target.toLowerCase().startsWith("paper://")) {
    // 兼容 file.py:42 或 file.py:10-20 写法（避开 Windows 盘符 C:/ 与 paper:// 文献标题）
    const colonLine = target.match(/:(\d+)(?:-(\d+))?$/);
    if (colonLine && colonLine.index !== undefined && colonLine.index > 2) {
      lineStart = Math.max(1, parseInt(colonLine[1], 10));
      if (colonLine[2]) lineEnd = Math.max(lineStart, parseInt(colonLine[2], 10));
      target = target.slice(0, colonLine.index);
    }
  }

  return { target, label, page, lineStart, lineEnd };
}

/**
 * 面向 Markdown `[label](url)` 链接的严格 URI 编码：额外转义括号，
 * 避免含 `(PINN)`、`(\u03b5, u)` 等括号的论文标题截断 Markdown 链接语法。
 */
function encodeMarkdownLinkSegment(value: string): string {
  return encodeURIComponent(value)
    .replace(/\(/g, "%28")
    .replace(/\)/g, "%29");
}

/**
 * 将正文中的书名号文献引用《论文标题》（章节，P.2）与裸项目文件路径自动转为可点击 Markdown 链接，
 * 严格跳过围栏代码块、行内代码、数学公式与已有 Markdown 链接。
 */
export function enhanceFileAndCitationLinks(input: string): string {
  const text = String(input ?? "");
  const protectedSegs = text.split(
    /(```[\s\S]*?```|`[^`\n]+`|\$\$[\s\S]*?\$\$|\$[^$\n]+?\$|\[[^\]\n]+\]\([^)\n]+\))/g
  );
  return protectedSegs
    .map((seg, idx) => {
      if (idx % 2 === 1) return seg;
      let out = seg;
      // 1. 带页码/章节的书名号文献引用：《Title》（Front Matter，P.2）或含年份括号（Acta Astronautica 224 (2024)，P.2）
      out = out.replace(
        /《([^《》\n]{2,220})》([（(](?:[^（）()\n]|\([^()\n]{1,40}\)){1,160}[）)])/g,
        (_, title: string, meta: string) => {
          const cleanTitle = title.trim();
          const pageMatch = meta.match(/(?:[Pp]\.\s*(\d+)|第\s*(\d+)\s*页)/);
          const pageNo = pageMatch ? pageMatch[1] || pageMatch[2] : "";
          const frag = pageNo ? `#page=${pageNo}` : "";
          return `[《${cleanTitle}》${meta}](paper://${encodeMarkdownLinkSegment(cleanTitle)}${frag})`;
        }
      );
      // 2. 独立书名号（不含在已生成链接里的）：《Title》 -> paper:// 链接
      const splitLinks = out.split(/(\[[^\]\n]+\]\([^)\n]+\))/g);
      out = splitLinks
        .map((sub, j) => {
          if (j % 2 === 1) return sub;
          let s = sub.replace(/《([^《》\n]{4,220})》/g, (_, title: string) => {
            const cleanTitle = title.trim();
            return `[《${cleanTitle}》](paper://${encodeMarkdownLinkSegment(cleanTitle)})`;
          });
          // 3. 正文里未加方括号的项目/产物相对或绝对文件路径
          const subLinks2 = s.split(/(\[[^\]\n]+\]\([^)\n]+\))/g);
          s = subLinks2
            .map((part, k) => {
              if (k % 2 === 1) return part;
              return part.replace(PROSE_PATH_RE, (fullPath: string) => {
                const base = fullPath.split(/[\\/]/).pop() || fullPath;
                const cleanBase = base.replace(/#.*$/, "");
                return `[${cleanBase}](local://${encodeMarkdownLinkSegment(fullPath)})`;
              });
            })
            .join("");
          return s;
        })
        .join("");
      return out;
    })
    .join("");
}
