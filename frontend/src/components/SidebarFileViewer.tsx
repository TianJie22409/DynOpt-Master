import React, { useEffect, useMemo, useRef, useState } from "react";
import {
  Check,
  Code2,
  Copy,
  Download,
  ExternalLink,
  Eye,
  FileCode2,
  FileSpreadsheet,
  FileText,
  Image as ImageIcon,
  Loader2,
  Pencil,
  Table2,
  X,
  ZoomIn,
  ZoomOut,
} from "lucide-react";
import { MarkdownMath } from "@/components/MarkdownMath";
import { copyTextToClipboard } from "@/lib/clipboard";
import type { FileLinkRequest, SidebarPreviewDoc } from "@/types";

interface SidebarFileViewerProps {
  tabs: SidebarPreviewDoc[];
  activePath: string | null;
  loading: boolean;
  error: string | null;
  onSelectTab: (path: string) => void;
  onCloseTab: (path: string) => void;
  onOpenInEditor: (relPath: string) => void;
  onOpenFileLink: (req: FileLinkRequest) => void;
  onChangePdfPage: (path: string, page: number) => void;
  onToast: (msg: string) => void;
}

function formatBytes(size: number): string {
  if (size >= 1024 * 1024) return `${(size / (1024 * 1024)).toFixed(2)} MB`;
  if (size >= 1024) return `${(size / 1024).toFixed(1)} KB`;
  return `${size} B`;
}

function tabIcon(doc: SidebarPreviewDoc) {
  if (doc.viewer_kind === "pdf") {
    return <FileText className="h-3.5 w-3.5 shrink-0 text-red-500 dark:text-red-400" />;
  }
  if (doc.viewer_kind === "image") {
    return <ImageIcon className="h-3.5 w-3.5 shrink-0 text-teal-600 dark:text-teal-400" />;
  }
  if (doc.viewer_kind === "csv" || doc.office_format === "xlsx") {
    return <FileSpreadsheet className="h-3.5 w-3.5 shrink-0 text-emerald-600 dark:text-emerald-400" />;
  }
  if (doc.viewer_kind === "code") {
    return <FileCode2 className="h-3.5 w-3.5 shrink-0 text-[var(--accent)]" />;
  }
  return <FileText className="h-3.5 w-3.5 shrink-0 text-[var(--accent)]" />;
}

export const SidebarFileViewer: React.FC<SidebarFileViewerProps> = ({
  tabs,
  activePath,
  loading,
  error,
  onSelectTab,
  onCloseTab,
  onOpenInEditor,
  onOpenFileLink,
  onChangePdfPage,
  onToast,
}) => {
  const activeDoc = useMemo(
    () => tabs.find((t) => t.path === activePath) || tabs[tabs.length - 1] || null,
    [tabs, activePath]
  );

  const [mdMode, setMdMode] = useState<"rendered" | "source">("rendered");
  const [csvMode, setCsvMode] = useState<"table" | "raw">("table");
  const [imgZoom, setImgZoom] = useState<number>(100);
  const [sheetIdx, setSheetIdx] = useState<number>(0);
  const [pdfPageInput, setPdfPageInput] = useState<string>("1");
  const [copied, setCopied] = useState(false);

  const highlightLineRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    setMdMode("rendered");
    setCsvMode("table");
    setImgZoom(100);
    setSheetIdx(0);
    setPdfPageInput(String(activeDoc?.page || 1));
  }, [activeDoc?.path, activeDoc?.page]);

  useEffect(() => {
    if (highlightLineRef.current) {
      highlightLineRef.current.scrollIntoView({ behavior: "smooth", block: "center" });
    }
  }, [activeDoc?.path, activeDoc?.line_start, activeDoc?.line_end, mdMode]);

  const handleCopyContent = async () => {
    if (!activeDoc?.content) return;
    const ok = await copyTextToClipboard(activeDoc.content);
    if (ok) {
      setCopied(true);
      onToast("已复制文件内容");
      window.setTimeout(() => setCopied(false), 1400);
    } else {
      onToast("复制失败，请手动使用 Ctrl+C");
    }
  };

  const applyPdfPage = (e: React.FormEvent) => {
    e.preventDefault();
    if (!activeDoc) return;
    const n = parseInt(pdfPageInput, 10);
    if (!Number.isFinite(n) || n < 1) return;
    const clamped = activeDoc.page_count ? Math.min(activeDoc.page_count, n) : n;
    onChangePdfPage(activeDoc.path, clamped);
  };

  const renderNumberedLines = (content: string, lineStart?: number | null, lineEnd?: number | null) => {
    const lines = content.split(/\r?\n/);
    const start = lineStart || 0;
    const end = lineEnd || start;
    return (
      <div className="font-mono-code text-[12px] leading-[1.65]">
        {lines.map((line, i) => {
          const lineNo = i + 1;
          const isHighlighted = start > 0 && lineNo >= start && lineNo <= end;
          return (
            <div
              key={lineNo}
              ref={lineNo === start ? highlightLineRef : undefined}
              className={`flex px-3 ${
                isHighlighted
                  ? "bg-[var(--accent-soft-2)]/85 border-l-2 border-[var(--accent)]"
                  : "hover:bg-[var(--bg-subtle)]"
              }`}
            >
              <span className="mr-3 w-10 shrink-0 select-none text-right text-[11px] text-[var(--ink-muted)]">
                {lineNo}
              </span>
              <span className="min-w-0 flex-1 whitespace-pre-wrap break-all text-[var(--ink)]">
                {line || " "}
              </span>
            </div>
          );
        })}
      </div>
    );
  };

  return (
    <div id="sidebarFileViewer" className="flex min-h-0 flex-1 flex-col bg-[var(--bg-canvas)]">
      {/* Multi-file tabs strip */}
      {tabs.length > 0 && (
        <div className="flex items-center gap-1 overflow-x-auto border-b border-[var(--border)] bg-[var(--bg-rail)] px-2 py-1.5">
          {tabs.map((doc) => {
            const isActive = activeDoc?.path === doc.path;
            return (
              <div
                key={doc.path}
                onClick={() => onSelectTab(doc.path)}
                title={doc.display_path}
                className={`group flex max-w-[180px] shrink-0 cursor-pointer items-center gap-1.5 rounded-md border px-2 py-1 text-[11.5px] transition-colors ${
                  isActive
                    ? "border-[var(--accent-border)] bg-[var(--bg-canvas)] font-medium text-[var(--ink)] shadow-xs"
                    : "border-transparent bg-transparent text-[var(--ink-secondary)] hover:bg-[var(--bg-hover)]"
                }`}
              >
                {tabIcon(doc)}
                <span className="truncate">{doc.name}</span>
                {doc.viewer_kind === "pdf" && doc.page ? (
                  <span className="shrink-0 rounded bg-[var(--accent-soft)] px-1 text-[10px] font-mono-code text-[var(--accent)]">
                    P.{doc.page}
                  </span>
                ) : null}
                <button
                  type="button"
                  title="关闭标签"
                  onClick={(e) => {
                    e.stopPropagation();
                    onCloseTab(doc.path);
                  }}
                  className="ml-0.5 rounded p-0.5 text-[var(--ink-muted)] opacity-60 hover:bg-[var(--bg-hover)] hover:text-[var(--ink)] group-hover:opacity-100"
                >
                  <X className="h-3 w-3" />
                </button>
              </div>
            );
          })}
        </div>
      )}

      {/* Action toolbar for active preview */}
      {activeDoc && (
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--border)] bg-[var(--bg-subtle)]/70 px-3 py-1.5 text-[11.5px]">
          <div className="flex min-w-0 items-center gap-1.5">
            <span className="truncate font-mono-code text-[var(--ink-secondary)]" title={activeDoc.path}>
              {activeDoc.display_path}
            </span>
            <span className="shrink-0 rounded bg-[var(--bg-canvas)] px-1.5 py-0.5 text-[10px] text-[var(--ink-muted)] ring-1 ring-[var(--border)]">
              {formatBytes(activeDoc.size)}
            </span>
          </div>

          <div className="flex shrink-0 items-center gap-1">
            {activeDoc.viewer_kind === "markdown" && (
              <div className="inline-flex rounded-md border border-[var(--border)] bg-[var(--bg-canvas)] p-0.5 text-[11px]">
                <button
                  type="button"
                  onClick={() => setMdMode("rendered")}
                  className={`inline-flex items-center gap-1 rounded px-1.5 py-0.5 ${
                    mdMode === "rendered"
                      ? "bg-[var(--accent-soft)] font-medium text-[var(--accent)]"
                      : "text-[var(--ink-muted)] hover:text-[var(--ink)]"
                  }`}
                >
                  <Eye className="h-3 w-3" />
                  <span>渲染</span>
                </button>
                <button
                  type="button"
                  onClick={() => setMdMode("source")}
                  className={`inline-flex items-center gap-1 rounded px-1.5 py-0.5 ${
                    mdMode === "source"
                      ? "bg-[var(--accent-soft)] font-medium text-[var(--accent)]"
                      : "text-[var(--ink-muted)] hover:text-[var(--ink)]"
                  }`}
                >
                  <Code2 className="h-3 w-3" />
                  <span>源码</span>
                </button>
              </div>
            )}

            {activeDoc.viewer_kind === "csv" && (
              <div className="inline-flex rounded-md border border-[var(--border)] bg-[var(--bg-canvas)] p-0.5 text-[11px]">
                <button
                  type="button"
                  onClick={() => setCsvMode("table")}
                  className={`inline-flex items-center gap-1 rounded px-1.5 py-0.5 ${
                    csvMode === "table"
                      ? "bg-[var(--accent-soft)] font-medium text-[var(--accent)]"
                      : "text-[var(--ink-muted)] hover:text-[var(--ink)]"
                  }`}
                >
                  <Table2 className="h-3 w-3" />
                  <span>表格</span>
                </button>
                <button
                  type="button"
                  onClick={() => setCsvMode("raw")}
                  className={`inline-flex items-center gap-1 rounded px-1.5 py-0.5 ${
                    csvMode === "raw"
                      ? "bg-[var(--accent-soft)] font-medium text-[var(--accent)]"
                      : "text-[var(--ink-muted)] hover:text-[var(--ink)]"
                  }`}
                >
                  <Code2 className="h-3 w-3" />
                  <span>文本</span>
                </button>
              </div>
            )}

            {activeDoc.viewer_kind === "pdf" && (
              <form onSubmit={applyPdfPage} className="inline-flex items-center gap-1">
                <span className="text-[11px] text-[var(--ink-muted)]">第</span>
                <input
                  type="number"
                  min={1}
                  max={activeDoc.page_count || undefined}
                  value={pdfPageInput}
                  onChange={(e) => setPdfPageInput(e.target.value)}
                  className="h-6 w-12 rounded border border-[var(--border-strong)] bg-[var(--bg-canvas)] px-1.5 text-center font-mono-code text-[11px] text-[var(--ink)]"
                />
                <span className="text-[11px] text-[var(--ink-muted)]">
                  {activeDoc.page_count ? `/ ${activeDoc.page_count} 页` : "页"}
                </span>
                <button
                  type="submit"
                  className="h-6 rounded border border-[var(--border-strong)] bg-[var(--bg-canvas)] px-1.5 text-[11px] text-[var(--ink)] hover:border-[var(--accent-border)] hover:text-[var(--accent)]"
                >
                  跳转
                </button>
              </form>
            )}

            {activeDoc.viewer_kind === "image" && (
              <div className="inline-flex items-center gap-0.5">
                <button
                  type="button"
                  title="缩小"
                  onClick={() => setImgZoom((z) => Math.max(40, z - 20))}
                  className="rounded p-1 text-[var(--ink-secondary)] hover:bg-[var(--bg-hover)]"
                >
                  <ZoomOut className="h-3.5 w-3.5" />
                </button>
                <span className="w-9 text-center font-mono-code text-[11px] text-[var(--ink-muted)]">
                  {imgZoom}%
                </span>
                <button
                  type="button"
                  title="放大"
                  onClick={() => setImgZoom((z) => Math.min(240, z + 20))}
                  className="rounded p-1 text-[var(--ink-secondary)] hover:bg-[var(--bg-hover)]"
                >
                  <ZoomIn className="h-3.5 w-3.5" />
                </button>
              </div>
            )}

            {activeDoc.content !== undefined && (
              <button
                type="button"
                title="复制内容"
                onClick={handleCopyContent}
                className="inline-flex h-6 items-center gap-1 rounded border border-[var(--border)] bg-[var(--bg-canvas)] px-1.5 text-[11px] text-[var(--ink-secondary)] hover:text-[var(--ink)]"
              >
                {copied ? <Check className="h-3 w-3 text-[var(--ok)]" /> : <Copy className="h-3 w-3" />}
              </button>
            )}

            {activeDoc.in_workspace &&
              activeDoc.workspace_rel_path &&
              (activeDoc.viewer_kind === "markdown" ||
                activeDoc.viewer_kind === "code" ||
                activeDoc.viewer_kind === "csv") && (
                <button
                  type="button"
                  title="在代码编辑器中编辑"
                  onClick={() => onOpenInEditor(activeDoc.workspace_rel_path!)}
                  className="inline-flex h-6 items-center gap-1 rounded border border-[var(--border)] bg-[var(--bg-canvas)] px-2 text-[11px] font-medium text-[var(--ink-secondary)] hover:border-[var(--accent-border)] hover:text-[var(--accent)]"
                >
                  <Pencil className="h-3 w-3" />
                  <span>编辑</span>
                </button>
              )}

            <a
              href={`${activeDoc.raw_url}${activeDoc.viewer_kind === "pdf" && activeDoc.page ? `#page=${activeDoc.page}` : ""}`}
              target="_blank"
              rel="noreferrer"
              title="在新标签页打开"
              className="inline-flex h-6 items-center rounded border border-[var(--border)] bg-[var(--bg-canvas)] px-1.5 text-[var(--ink-secondary)] hover:text-[var(--ink)]"
            >
              <ExternalLink className="h-3 w-3" />
            </a>
            <a
              href={activeDoc.download_url}
              title="下载文件"
              className="inline-flex h-6 items-center rounded border border-[var(--border)] bg-[var(--bg-canvas)] px-1.5 text-[var(--ink-secondary)] hover:text-[var(--ink)]"
            >
              <Download className="h-3 w-3" />
            </a>
          </div>
        </div>
      )}

      {/* Body */}
      <div className="relative min-h-0 flex-1 overflow-hidden">
        {loading && (
          <div className="absolute inset-0 z-20 flex items-center justify-center bg-[var(--bg-canvas)]/85">
            <div className="flex items-center gap-2 rounded-lg border border-[var(--border)] bg-[var(--bg-canvas)] px-3.5 py-2 text-[12px] text-[var(--ink-secondary)] shadow-sm">
              <Loader2 className="h-3.5 w-3.5 animate-spin text-[var(--accent)]" />
              <span>正在加载文件预览...</span>
            </div>
          </div>
        )}

        {error && !activeDoc && (
          <div className="p-5 text-[12.5px] text-[var(--danger)]">{error}</div>
        )}

        {!activeDoc && !loading && !error && (
          <div className="flex h-full flex-col items-center justify-center px-6 text-center text-[12.5px] text-[var(--ink-muted)]">
            <FileText className="mb-2.5 h-8 w-8 opacity-35" />
            <p className="m-0 font-medium text-[var(--ink-secondary)]">侧边文档预览器</p>
            <p className="mt-1 text-[12px]">
              点击对话回答里的文件超链接、书名号论文引用或右侧文件树中的 MD / PDF / 图片 / 代码，即可直接在此对照阅读
            </p>
          </div>
        )}

        {activeDoc?.viewer_kind === "markdown" && (
          <div className="quiet-scroll h-full">
            {mdMode === "rendered" ? (
              <div className="px-5 py-4">
                <MarkdownMath
                  content={activeDoc.content || ""}
                  className="text-[13.5px]"
                  onOpenFileLink={onOpenFileLink}
                />
                {activeDoc.truncated && (
                  <div className="mt-4 rounded-lg border border-[var(--border)] bg-[var(--bg-subtle)] px-3 py-2 text-[11.5px] text-[var(--ink-muted)]">
                    文件较大，预览已截断至前 512 KB，点击右上角可下载完整文件。
                  </div>
                )}
              </div>
            ) : (
              <div className="py-2">
                {renderNumberedLines(activeDoc.content || "", activeDoc.line_start, activeDoc.line_end)}
              </div>
            )}
          </div>
        )}

        {activeDoc?.viewer_kind === "pdf" && (
          <iframe
            key={`${activeDoc.raw_url}#page=${activeDoc.page || 1}`}
            src={`${activeDoc.raw_url}#page=${activeDoc.page || 1}&view=FitH&navpanes=0`}
            title={activeDoc.name}
            className="h-full w-full border-0 bg-[#525659]"
          />
        )}

        {activeDoc?.viewer_kind === "image" && (
          <div className="quiet-scroll flex h-full items-center justify-center bg-[var(--bg-subtle)] p-4">
            <img
              src={activeDoc.raw_url}
              alt={activeDoc.name}
              style={{ width: `${imgZoom}%`, maxWidth: "none" }}
              className="rounded-lg border border-[var(--border)] bg-white object-contain transition-transform"
            />
          </div>
        )}

        {activeDoc?.viewer_kind === "code" && (
          <div className="quiet-scroll h-full py-2">
            {renderNumberedLines(activeDoc.content || "", activeDoc.line_start, activeDoc.line_end)}
          </div>
        )}

        {activeDoc?.viewer_kind === "csv" && (
          <div className="quiet-scroll h-full">
            {csvMode === "table" ? (
              <div className="overflow-x-auto p-3">
                <table className="w-full border-collapse text-[12px]">
                  {activeDoc.headers && activeDoc.headers.length > 0 && (
                    <thead>
                      <tr>
                        {activeDoc.headers.map((h, i) => (
                          <th
                            key={i}
                            className="sticky top-0 border border-[var(--border)] bg-[var(--bg-subtle)] px-2.5 py-1.5 text-left font-semibold text-[var(--ink)]"
                          >
                            {h}
                          </th>
                        ))}
                      </tr>
                    </thead>
                  )}
                  <tbody>
                    {(activeDoc.rows || []).map((r, ri) => (
                      <tr key={ri} className="hover:bg-[var(--bg-subtle)]/70">
                        {r.map((cell, ci) => (
                          <td
                            key={ci}
                            className="border border-[var(--border)] px-2.5 py-1 font-mono-code text-[11.5px] text-[var(--ink-secondary)]"
                          >
                            {cell}
                          </td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
                {(activeDoc.total_rows || 0) > (activeDoc.rows?.length || 0) && (
                  <div className="mt-2 text-[11px] text-[var(--ink-muted)]">
                    已展示前 {activeDoc.rows?.length} / {activeDoc.total_rows} 行，完整数据可点击右上角下载。
                  </div>
                )}
              </div>
            ) : (
              <div className="py-2">{renderNumberedLines(activeDoc.content || "")}</div>
            )}
          </div>
        )}

        {activeDoc?.viewer_kind === "office" && activeDoc.office_format === "docx" && (
          <div className="quiet-scroll h-full space-y-3 px-5 py-4 text-[13.5px] leading-relaxed text-[var(--ink)]">
            {(activeDoc.paragraphs || []).map((p, i) => (
              <p key={i} className="m-0">
                {p}
              </p>
            ))}
            {(activeDoc.tables || []).map((tbl, ti) => (
              <div key={ti} className="overflow-x-auto pt-2">
                <table className="w-full border-collapse text-[12px]">
                  <tbody>
                    {tbl.map((row, ri) => (
                      <tr key={ri} className={ri === 0 ? "bg-[var(--bg-subtle)] font-semibold" : ""}>
                        {row.map((cell, ci) => (
                          <td key={ci} className="border border-[var(--border)] px-2.5 py-1.5">
                            {cell}
                          </td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            ))}
          </div>
        )}

        {activeDoc?.viewer_kind === "office" && activeDoc.office_format === "xlsx" && (
          <div className="flex h-full flex-col">
            {(activeDoc.sheets || []).length > 1 && (
              <div className="flex items-center gap-1 border-b border-[var(--border)] bg-[var(--bg-subtle)] px-3 py-1.5">
                {(activeDoc.sheets || []).map((sh, i) => (
                  <button
                    key={sh.sheet}
                    type="button"
                    onClick={() => setSheetIdx(i)}
                    className={`rounded-md px-2 py-0.5 text-[11.5px] ${
                      sheetIdx === i
                        ? "bg-[var(--accent-soft)] font-medium text-[var(--accent)]"
                        : "text-[var(--ink-secondary)] hover:bg-[var(--bg-hover)]"
                    }`}
                  >
                    {sh.sheet}
                  </button>
                ))}
              </div>
            )}
            <div className="quiet-scroll flex-1 overflow-x-auto p-3">
              {(() => {
                const curSheet = (activeDoc.sheets || [])[sheetIdx];
                if (!curSheet || curSheet.rows.length === 0) {
                  return <div className="text-[12px] text-[var(--ink-muted)]">工作表为空</div>;
                }
                return (
                  <table className="w-full border-collapse text-[12px]">
                    <tbody>
                      {curSheet.rows.map((row, ri) => (
                        <tr key={ri} className={ri === 0 ? "bg-[var(--bg-subtle)] font-semibold" : ""}>
                          {row.map((cell, ci) => (
                            <td
                              key={ci}
                              className="border border-[var(--border)] px-2.5 py-1 font-mono-code text-[11.5px]"
                            >
                              {cell}
                            </td>
                          ))}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                );
              })()}
            </div>
          </div>
        )}

        {activeDoc?.viewer_kind === "binary" && (
          <div className="flex h-full flex-col">
            {activeDoc.sibling_preview_url && activeDoc.sibling_kind === "image" ? (
              <div className="quiet-scroll flex flex-1 items-center justify-center bg-[var(--bg-subtle)] p-4">
                <img
                  src={activeDoc.sibling_preview_url}
                  alt={activeDoc.name}
                  className="max-h-full max-w-full rounded-lg border border-[var(--border)] bg-white object-contain"
                />
              </div>
            ) : activeDoc.sibling_preview_url && activeDoc.sibling_kind === "pdf" ? (
              <iframe
                src={activeDoc.sibling_preview_url}
                title={activeDoc.name}
                className="h-full w-full flex-1 border-0 bg-[#525659]"
              />
            ) : (
              <div className="flex flex-1 flex-col items-center justify-center gap-3 p-6 text-center">
                <FileText className="h-10 w-10 text-[var(--ink-muted)] opacity-50" />
                <div className="text-[13px] font-medium text-[var(--ink)]">{activeDoc.name}</div>
                <p className="m-0 max-w-xs text-[12px] text-[var(--ink-muted)]">
                  {activeDoc.note || "该文件为二进制格式，可点击下方按钮下载到本地打开。"}
                </p>
                <a
                  href={activeDoc.download_url}
                  className="inline-flex h-8 items-center gap-1.5 rounded-lg bg-[var(--accent)] px-3.5 text-[12px] font-medium text-white hover:bg-[var(--accent-hover)]"
                >
                  <Download className="h-3.5 w-3.5" />
                  <span>下载文件</span>
                </a>
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
};
