import React, { useMemo, useState } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import remarkMath from "remark-math";
import rehypeKatex from "rehype-katex";
import rehypeHighlight from "rehype-highlight";
import {
  BookOpen,
  Check,
  Copy,
  FileCode2,
  FileSpreadsheet,
  FileText,
  Image as ImageIcon,
} from "lucide-react";
import {
  enhanceFileAndCitationLinks,
  isLocalFileHref,
  looksLikePreviewableFilePath,
  normalizeLatexDelimiters,
  parseFileHref,
  safeMarkdownUrlTransform,
} from "@/lib/api";
import { copyTextToClipboard } from "@/lib/clipboard";
import type { FileLinkRequest } from "@/types";

interface MarkdownMathProps {
  content: string;
  className?: string;
  onOpenFileLink?: (req: FileLinkRequest) => void;
}

function extractText(node: React.ReactNode): string {
  if (typeof node === "string") return node;
  if (typeof node === "number") return String(node);
  if (Array.isArray(node)) return node.map(extractText).join("");
  if (React.isValidElement(node)) {
    return extractText((node.props as any).children);
  }
  return "";
}

function fileBadgeIcon(target: string) {
  const clean = target.split("#")[0].toLowerCase();
  if (clean.endsWith(".pdf")) {
    return <FileText className="h-3 w-3 shrink-0 text-red-500 dark:text-red-400" />;
  }
  if (clean.endsWith(".md") || clean.endsWith(".markdown")) {
    return <FileText className="h-3 w-3 shrink-0 text-[var(--accent)]" />;
  }
  if (clean.endsWith(".png") || clean.endsWith(".jpg") || clean.endsWith(".jpeg") || clean.endsWith(".svg") || clean.endsWith(".webp")) {
    return <ImageIcon className="h-3 w-3 shrink-0 text-teal-600 dark:text-teal-400" />;
  }
  if (clean.endsWith(".csv") || clean.endsWith(".tsv") || clean.endsWith(".xlsx")) {
    return <FileSpreadsheet className="h-3 w-3 shrink-0 text-emerald-600 dark:text-emerald-400" />;
  }
  if (
    clean.endsWith(".py") ||
    clean.endsWith(".ts") ||
    clean.endsWith(".tsx") ||
    clean.endsWith(".js") ||
    clean.endsWith(".json") ||
    clean.endsWith(".tex")
  ) {
    return <FileCode2 className="h-3 w-3 shrink-0 text-[var(--accent)]" />;
  }
  return <FileText className="h-3 w-3 shrink-0 text-[var(--accent)]" />;
}

function CodeBlock({ children, className }: { children?: React.ReactNode; className?: string }) {
  const [copied, setCopied] = useState(false);
  const langMatch = /language-([a-zA-Z0-9_+-]+)/.exec(className || "");
  const lang = langMatch ? langMatch[1] : "code";

  const handleCopy = async () => {
    const ok = await copyTextToClipboard(extractText(children).replace(/\n$/, ""));
    if (ok) {
      setCopied(true);
      setTimeout(() => setCopied(false), 1400);
    }
  };

  return (
    <div className="my-3 overflow-hidden rounded-lg border border-[var(--border)] bg-[#141418] text-[#e4e4e7]">
      <div className="flex items-center justify-between border-b border-[#25252e] bg-[#1a1a21] px-3 py-1.5 text-[11px] text-[#a1a1aa]">
        <span className="font-mono-code lowercase">{lang}</span>
        <button
          type="button"
          onClick={handleCopy}
          className="inline-flex items-center gap-1 rounded px-1.5 py-0.5 text-[11px] text-[#a1a1aa] hover:bg-[#272731] hover:text-white transition-colors"
        >
          {copied ? <Check className="h-3 w-3 text-amber-400" /> : <Copy className="h-3 w-3" />}
          <span>{copied ? "已复制" : "复制"}</span>
        </button>
      </div>
      <pre className="m-0 overflow-x-auto p-3.5 text-[12.5px] leading-relaxed font-mono-code">
        <code className={className}>{children}</code>
      </pre>
    </div>
  );
}

export const MarkdownMath: React.FC<MarkdownMathProps> = React.memo(
  ({ content, className = "", onOpenFileLink }) => {
    const normalized = useMemo(() => {
      const mathReady = normalizeLatexDelimiters(content);
      return onOpenFileLink ? enhanceFileAndCitationLinks(mathReady) : mathReady;
    }, [content, onOpenFileLink]);

    return (
      <div className={`dynopt-prose ${className}`}>
        <ReactMarkdown
          urlTransform={safeMarkdownUrlTransform}
          remarkPlugins={[remarkGfm, remarkMath]}
          rehypePlugins={[
            [rehypeKatex, { throwOnError: false, strict: "ignore", trust: false }],
            [rehypeHighlight, { detect: true, ignoreMissing: true }],
          ]}
          components={{
            pre({ children }) {
              const child = React.Children.toArray(children)[0];
              if (React.isValidElement(child)) {
                return (
                  <CodeBlock className={(child.props as any).className}>
                    {(child.props as any).children}
                  </CodeBlock>
                );
              }
              return <CodeBlock>{children}</CodeBlock>;
            },
            code({ className: codeCls, children, ...rest }) {
              const raw = extractText(children).trim();
              if (
                onOpenFileLink &&
                !codeCls &&
                !raw.includes("\n") &&
                looksLikePreviewableFilePath(raw)
              ) {
                return (
                  <button
                    type="button"
                    data-file-link={raw}
                    title={`点击在右侧边栏查看 ${raw}`}
                    onClick={(e) => {
                      e.preventDefault();
                      e.stopPropagation();
                      onOpenFileLink(parseFileHref(raw, raw));
                    }}
                    className="inline-flex cursor-pointer items-center gap-1 rounded-[5px] border border-[var(--accent-border)]/75 bg-[var(--accent-soft)]/70 px-1.5 py-[0.5px] align-baseline font-mono-code text-[0.86em] font-medium text-[var(--accent)] transition-colors hover:border-[var(--accent)] hover:bg-[var(--accent-soft-2)]"
                  >
                    {fileBadgeIcon(raw)}
                    <span>{raw}</span>
                  </button>
                );
              }
              return (
                <code className={codeCls} {...rest}>
                  {children}
                </code>
              );
            },
            a({ href, children, ...rest }) {
              const rawHref = String(href || "").trim();
              if (onOpenFileLink && isLocalFileHref(rawHref)) {
                const label = extractText(children).trim();
                const req = parseFileHref(rawHref, label);
                const isPaper = rawHref.toLowerCase().startsWith("paper://");
                const locHint = req.page
                  ? `（第 ${req.page} 页）`
                  : req.lineStart
                  ? `（第 ${req.lineStart}${req.lineEnd && req.lineEnd !== req.lineStart ? `-${req.lineEnd}` : ""} 行）`
                  : "";

                if (isPaper) {
                  return (
                    <a
                      href={rawHref}
                      data-file-link={rawHref}
                      title={`点击在右侧边栏查看原文献${locHint}`}
                      onClick={(e) => {
                        e.preventDefault();
                        e.stopPropagation();
                        onOpenFileLink(req);
                      }}
                      className="inline cursor-pointer rounded px-0.5 text-[var(--accent)] decoration-[var(--accent-border)] underline decoration-dotted underline-offset-[3px] transition-colors hover:bg-[var(--accent-soft)] hover:decoration-solid"
                    >
                      <BookOpen className="mr-0.5 inline h-3 w-3 align-[-2px] text-[var(--accent)] opacity-80" />
                      {children}
                    </a>
                  );
                }

                return (
                  <a
                    href={rawHref}
                    data-file-link={rawHref}
                    title={`点击在右侧边栏打开预览：${req.target}${locHint}`}
                    onClick={(e) => {
                      e.preventDefault();
                      e.stopPropagation();
                      onOpenFileLink(req);
                    }}
                    className="inline-flex cursor-pointer items-center gap-1 rounded-md border border-[var(--accent-border)]/75 bg-[var(--accent-soft)]/75 px-1.5 py-[1px] align-baseline text-[12.5px] font-medium text-[var(--accent)] !no-underline transition-colors hover:border-[var(--accent)] hover:bg-[var(--accent-soft-2)]"
                  >
                    {fileBadgeIcon(req.target)}
                    <span>{children}</span>
                  </a>
                );
              }
              return (
                <a href={href} target="_blank" rel="noreferrer" {...rest}>
                  {children}
                </a>
              );
            },
          }}
        >
          {normalized}
        </ReactMarkdown>
      </div>
    );
  }
);
