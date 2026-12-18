import React, { useEffect, useMemo, useRef, useState } from "react";
import {
  Activity,
  BookOpen,
  Check,
  Copy,
  Database,
  Download,
  ExternalLink,
  Eye,
  FileText,
  Layers,
  PauseCircle,
  PlayCircle,
  Plus,
  RefreshCw,
  Search,
  Trash2,
  UploadCloud,
} from "lucide-react";
import { api, artifactUrl } from "@/lib/api";
import type { FileLinkRequest } from "@/types";

/* ===================== 1. Sandbox Runs & Figures ===================== */
export const RunsPanel: React.FC<{ runs: any[]; onRefresh: () => void }> = ({ runs, onRefresh }) => (
  <div className="quiet-scroll h-full bg-[var(--bg-app)] p-6">
    <div className="mx-auto max-w-[1060px] space-y-4">
      <div className="flex items-center justify-between">
        <div>
          <h2 className="m-0 text-[16px] font-semibold text-[var(--ink)]">实验曲线与沙盒产物</h2>
          <p className="m-0 text-[12.5px] text-[var(--ink-muted)]">零 Token 实时看板，直接读取 runs/ 落盘指标与图件</p>
        </div>
        <button
          type="button"
          onClick={onRefresh}
          className="inline-flex h-8 items-center gap-1.5 rounded-lg border border-[var(--border-strong)] bg-[var(--bg-canvas)] px-3 text-[12px] hover:bg-[var(--bg-subtle)]"
        >
          <RefreshCw className="h-3.5 w-3.5" /> 刷新
        </button>
      </div>

      {runs.length === 0 ? (
        <div className="rounded-2xl border border-dashed border-[var(--border)] bg-[var(--bg-canvas)] p-10 text-center text-[13px] text-[var(--ink-muted)]">
          暂无沙盒落盘产物，运行一次 /solve 求解后此处会自动展示指标与曲线图
        </div>
      ) : (
        <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
          {runs.map((r) => (
            <div
              key={r.run_id}
              className="rounded-2xl border border-[var(--border)] bg-[var(--bg-canvas)] p-4 shadow-[var(--shadow-card)]"
            >
              <div className="mb-2 flex items-center gap-2 font-mono-code text-[13px] font-semibold text-[var(--ink)]">
                <Activity className="h-4 w-4 text-[var(--accent)]" />
                <span>{r.run_id}</span>
              </div>
              <pre className="quiet-scroll m-0 max-h-[140px] overflow-auto rounded-xl border border-[var(--border)] bg-[var(--bg-subtle)] p-3 font-mono-code text-[11.5px] text-[var(--ink-secondary)]">
                {JSON.stringify(r.metrics, null, 2)}
              </pre>
              {r.figures?.length > 0 && (
                <div className="mt-3 flex flex-wrap gap-2.5">
                  {r.figures.map((fp: string) => (
                    <a
                      key={fp}
                      href={artifactUrl(fp)}
                      target="_blank"
                      rel="noreferrer"
                      className="block w-[200px] overflow-hidden rounded-xl border border-[var(--border)] bg-[var(--bg-subtle)] p-1.5 hover:border-[var(--accent-border)]"
                    >
                      <img src={artifactUrl(fp)} alt={fp} className="h-28 w-full rounded bg-white object-contain" />
                      <div className="mt-1 truncate px-1 font-mono-code text-[10.5px] text-[var(--ink-muted)]">
                        {fp.split(/[\\/]/).pop()}
                      </div>
                    </a>
                  ))}
                </div>
              )}
            </div>
          ))}
        </div>
      )}
    </div>
  </div>
);

/* ===================== 2. Academic Diagrams & LaTeX Papers ===================== */
const SUPPORTED_PUBLISHERS: Array<{ id: string; label: string; sub: string }> = [
  { id: "elsevier", label: "Elsevier", sub: "官方 elsarticle" },
  { id: "ieee_journal", label: "IEEE 期刊", sub: "官方 IEEEtran · 10p" },
  { id: "conference", label: "IEEE 会议", sub: "双盲 IEEEtran · 8p" },
  { id: "aiaa", label: "AIAA / JGCD", sub: "官方 new-aiaa" },
  { id: "springer_lncs", label: "Springer LNCS", sub: "官方 llncs · 15p" },
  { id: "springer_nature", label: "Springer Nature", sub: "官方 sn-jnl v3.1" },
  { id: "nature", label: "Nature 系列", sub: "官方 sn-nature" },
  { id: "mdpi", label: "MDPI", sub: "官方 mdpi.cls" },
  { id: "siam", label: "SIAM", sub: "官方 siamart" },
  { id: "acm", label: "ACM", sub: "官方 acmart · 10p" },
  { id: "aps_revtex", label: "APS REVTeX", sub: "官方 revtex4-2" },
  { id: "neurips", label: "NeurIPS 2025", sub: "官方 neurips_2025 · 9p" },
  { id: "jmlr", label: "JMLR", sub: "官方 jmlr2e" },
  { id: "arxiv", label: "arXiv 预印本", sub: "官方 arxiv.sty + .tar.gz" },
];

export const PapersPanel: React.FC<{
  diagrams: any[];
  manuscripts: any[];
  onRefresh: () => void;
  onStartPaperDraft?: (venueId: string, label: string) => void;
  onPreviewFile?: (absPath: string) => void;
}> = ({ diagrams, manuscripts, onRefresh, onStartPaperDraft, onPreviewFile }) => (
  <div className="quiet-scroll h-full bg-[var(--bg-app)] p-6">
    <div className="mx-auto max-w-[1060px] space-y-6">
      <div className="flex items-center justify-between">
        <div>
          <h2 className="m-0 text-[16px] font-semibold text-[var(--ink)]">学术框架图与论文 PDF 成稿</h2>
          <p className="m-0 text-[12.5px] text-[var(--ink-muted)]">
            支持 .pptx 矢量下载与 14 类国际出版商 / 顶会官方原版 LaTeX 模板 TeX Live 2026 编译预览
          </p>
        </div>
        <button
          type="button"
          onClick={onRefresh}
          className="inline-flex h-8 items-center gap-1.5 rounded-lg border border-[var(--border-strong)] bg-[var(--bg-canvas)] px-3 text-[12px] hover:bg-[var(--bg-subtle)]"
        >
          <RefreshCw className="h-3.5 w-3.5" /> 刷新
        </button>
      </div>

      {/* Supported Publisher / Database Templates Quick-Launch Strip */}
      <div className="rounded-2xl border border-[var(--border)] bg-[var(--bg-canvas)] p-4">
        <div className="mb-2.5 flex items-center justify-between">
          <span className="text-[12.5px] font-semibold text-[var(--ink)]">
            已内置国际主流出版商与预印本 LaTeX 模板（点击快速起稿）
          </span>
          <span className="text-[11px] text-[var(--ink-muted)]">TeX Live 2026 四重确定性审计</span>
        </div>
        <div className="flex flex-wrap gap-2">
          {SUPPORTED_PUBLISHERS.map((pub) => (
            <button
              key={pub.id}
              type="button"
              onClick={() => onStartPaperDraft?.(pub.id, pub.label)}
              className="group inline-flex items-center gap-1.5 rounded-lg border border-[var(--border)] bg-[var(--bg-subtle)] px-2.5 py-1.5 text-left transition-colors hover:border-[var(--accent-border)] hover:bg-[var(--accent-soft)]"
            >
              <span className="text-[12px] font-semibold text-[var(--ink)] group-hover:text-[var(--accent)]">
                {pub.label}
              </span>
              <span className="text-[10.5px] text-[var(--ink-muted)]">{pub.sub}</span>
            </button>
          ))}
        </div>
      </div>

      <div>
        <h3 className="mb-3 flex items-center gap-2 text-[13.5px] font-semibold text-[var(--ink)]">
          <Layers className="h-4 w-4 text-[var(--accent)]" /> 学术框架图（{diagrams.length}）
        </h3>
        {diagrams.length === 0 ? (
          <div className="rounded-2xl border border-dashed border-[var(--border)] bg-[var(--bg-canvas)] p-6 text-center text-[12.5px] text-[var(--ink-muted)]">
            暂无框架图产物
          </div>
        ) : (
          <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
            {diagrams.map((d) => (
              <div key={d.pptx_path} className="rounded-2xl border border-[var(--border)] bg-[var(--bg-canvas)] p-4">
                <div className="mb-2 font-semibold text-[var(--ink)]">{d.name}</div>
                {d.png_path && (
                  <a href={artifactUrl(d.png_path)} target="_blank" rel="noreferrer">
                    <img
                      src={artifactUrl(d.png_path)}
                      alt={d.name}
                      className="max-h-56 w-full rounded-xl border border-[var(--border)] bg-white object-contain"
                    />
                  </a>
                )}
                <div className="mt-3 flex flex-wrap gap-2">
                  <a
                    href={artifactUrl(d.pptx_path, true)}
                    className="inline-flex h-8 items-center gap-1.5 rounded-lg bg-[var(--accent)] px-3 text-[12px] font-medium text-white no-underline hover:bg-[var(--accent-hover)]"
                  >
                    <Download className="h-3.5 w-3.5" /> 下载 .pptx
                  </a>
                  {d.pdf_path && (
                    <a
                      href={artifactUrl(d.pdf_path)}
                      target="_blank"
                      rel="noreferrer"
                      className="inline-flex h-8 items-center gap-1.5 rounded-lg border border-[var(--border-strong)] px-3 text-[12px] text-[var(--ink)] no-underline hover:bg-[var(--bg-subtle)]"
                    >
                      <ExternalLink className="h-3.5 w-3.5" /> 预览 PDF
                    </a>
                  )}
                </div>
              </div>
            ))}
          </div>
        )}
      </div>

      <div>
        <h3 className="mb-3 flex items-center gap-2 text-[13.5px] font-semibold text-[var(--ink)]">
          <FileText className="h-4 w-4 text-[var(--accent)]" /> LaTeX 编译成稿（{manuscripts.length}）
        </h3>
        {manuscripts.length === 0 ? (
          <div className="rounded-2xl border border-dashed border-[var(--border)] bg-[var(--bg-canvas)] p-6 text-center text-[12.5px] text-[var(--ink-muted)]">
            暂无 LaTeX 编译成稿
          </div>
        ) : (
          <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
            {manuscripts.map((m) => (
              <div key={m.pdf_path} className="rounded-2xl border border-[var(--border)] bg-[var(--bg-canvas)] p-4">
                <div className="mb-2 font-semibold text-[var(--ink)]">{m.name}</div>
                <iframe
                  src={artifactUrl(m.pdf_path)}
                  title={m.name}
                  className="h-72 w-full rounded-xl border border-[var(--border)]"
                />
                <div className="mt-3 flex flex-wrap gap-2">
                  {onPreviewFile && (
                    <button
                      type="button"
                      onClick={() => onPreviewFile(m.pdf_path)}
                      className="inline-flex h-8 items-center gap-1.5 rounded-lg border border-[var(--accent-border)] bg-[var(--accent-soft)] px-3 text-[12px] font-medium text-[var(--accent)] hover:bg-[var(--accent-soft-2)]"
                    >
                      <ExternalLink className="h-3.5 w-3.5" /> 侧边栏阅读
                    </button>
                  )}
                  <a
                    href={artifactUrl(m.pdf_path, true)}
                    className="inline-flex h-8 items-center gap-1.5 rounded-lg bg-[var(--accent)] px-3 text-[12px] font-medium text-white no-underline hover:bg-[var(--accent-hover)]"
                  >
                    <Download className="h-3.5 w-3.5" /> 下载 PDF
                  </a>
                  {m.tex_path && (
                    <a
                      href={artifactUrl(m.tex_path, true)}
                      className="inline-flex h-8 items-center gap-1.5 rounded-lg border border-[var(--border-strong)] px-3 text-[12px] text-[var(--ink)] no-underline hover:bg-[var(--bg-subtle)]"
                    >
                      下载 main.tex
                    </a>
                  )}
                  {m.arxiv_bundle_path && (
                    <a
                      href={artifactUrl(m.arxiv_bundle_path, true)}
                      className="inline-flex h-8 items-center gap-1.5 rounded-lg border border-[var(--border-strong)] px-3 text-[12px] text-[var(--ink)] no-underline hover:bg-[var(--bg-subtle)]"
                    >
                      <Download className="h-3.5 w-3.5" /> arXiv 上传包 (.tar.gz)
                    </a>
                  )}
                </div>
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  </div>
);

/* ===================== 3. Literature Hybrid RAG Panel ===================== */
function normalizeFsPathKey(p?: string | null): string {
  return String(p || "")
    .trim()
    .replace(/\\/g, "/")
    .toLowerCase();
}

export const RagPanel: React.FC<{
  onUploaded: () => void;
  onToast: (msg: string) => void;
  onPreviewFile?: (req: FileLinkRequest) => void;
  activePreviewPath?: string | null;
}> = ({ onUploaded, onToast, onPreviewFile, activePreviewPath }) => {
  const [docs, setDocs] = useState<any[]>([]);
  const [total, setTotal] = useState(0);
  const [docFilter, setDocFilter] = useState("");
  const [showAllDocs, setShowAllDocs] = useState(false);
  const [query, setQuery] = useState("");
  const [hits, setHits] = useState<any[] | null>(null);
  const [belowInfo, setBelowInfo] = useState("");
  const [dragOver, setDragOver] = useState(false);
  const [uploading, setUploading] = useState("");
  const [syncState, setSyncState] = useState<any>(null);
  const fileRef = useRef<HTMLInputElement>(null);

  const activePreviewKey = normalizeFsPathKey(activePreviewPath);

  const filteredDocs = useMemo(() => {
    const q = docFilter.trim().toLowerCase();
    if (!q) return docs;
    return docs.filter(
      (d) =>
        String(d.title || "").toLowerCase().includes(q) ||
        String(d.cite_key || "").toLowerCase().includes(q) ||
        String(d.corpus_type || "").toLowerCase().includes(q) ||
        String(d.file_type || "").toLowerCase().includes(q)
    );
  }, [docs, docFilter]);

  const visibleDocs = useMemo(
    () => (docFilter.trim() || showAllDocs ? filteredDocs : filteredDocs.slice(0, 200)),
    [docFilter, filteredDocs, showAllDocs]
  );

  const handleOpenDocPreview = (doc: any, page?: number | null) => {
    if (!onPreviewFile) return;
    const src = String(doc?.source_path || "").trim();
    if (doc?.file_exists === false) {
      onToast(`原文件不存在或已移动：${src || doc.title || doc.cite_key}`);
      return;
    }
    const target = src || (doc?.title ? `paper://${doc.title}` : doc?.cite_key ? `paper://${doc.cite_key}` : "");
    if (!target) {
      onToast("该文献缺少可预览的原文件路径");
      return;
    }
    onPreviewFile({
      target,
      label: doc?.title || doc?.citation || doc?.cite_key,
      page: page && page > 0 ? page : undefined,
    });
  };

  const loadDocs = async () => {
    try {
      const res = await api<{ total: number; documents: any[] }>("/api/knowledge/documents");
      setTotal(res.total || 0);
      setDocs(res.documents || []);
    } catch {}
  };

  const pollSyncStatus = async () => {
    try {
      const res = await api<{ sync: any }>("/api/knowledge/sync/status");
      setSyncState(res.sync || null);
      return res.sync;
    } catch {
      return null;
    }
  };

  useEffect(() => {
    loadDocs();
    pollSyncStatus();
  }, []);

  useEffect(() => {
    if (!syncState?.running) return;
    const timer = window.setInterval(async () => {
      const st = await pollSyncStatus();
      if (st && !st.running) {
        await loadDocs();
        onUploaded();
        onToast(`本地文献同步完成：新增 ${st.ingested || 0} 篇，跳过 ${st.skipped || 0} 篇`);
      }
    }, 1500);
    return () => window.clearInterval(timer);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [syncState?.running]);

  const startLocalSync = async () => {
    try {
      const res = await api<{ status: string; sync: any }>("/api/knowledge/sync", { method: "POST" });
      setSyncState(res.sync || null);
      if (res.status === "started") {
        onToast("已启动本地文献目录增量同步，自动跳过重复文件");
      }
    } catch (e: any) {
      onToast(`启动同步失败：${e.message}`);
    }
  };

  const uploadFiles = async (files: FileList | File[]) => {
    for (const f of Array.from(files)) {
      setUploading(`正在入库 ${f.name}...`);
      const fd = new FormData();
      fd.append("file", f);
      fd.append("corpus_type", "paper");
      try {
        const res = await api<any>("/api/knowledge/upload", { method: "POST", body: fd });
        onToast(`入库成功：${res.ingest.cite_key}（${res.ingest.chunk_count} 切块）`);
        await loadDocs();
        onUploaded();
      } catch (e: any) {
        onToast(`入库失败：${e.message}`);
      }
    }
    setUploading("");
  };

  const runSearch = async () => {
    if (!query.trim()) return;
    setBelowInfo("");
    try {
      const res = await api<any>("/api/knowledge/search", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ query: query.trim(), top_k: 5 }),
      });
      if (res.below_threshold) {
        setHits([]);
        setBelowInfo(`未命中相关文献（最高分 ${Number(res.top_score).toFixed(4)} 低于 0.05 防幻觉闸门）`);
      } else {
        setHits(res.hits || []);
      }
    } catch (e: any) {
      setBelowInfo(e.message);
    }
  };

  return (
    <div className="quiet-scroll h-full bg-[var(--bg-app)] p-6">
      <div className="mx-auto max-w-[1060px] space-y-5">
        <div className="flex items-center justify-between">
          <div>
            <h2 className="m-0 text-[16px] font-semibold text-[var(--ink)]">本地科研文献库 Hybrid RAG</h2>
            <p className="m-0 text-[12.5px] text-[var(--ink-muted)]">
              双栏 PDF / .tex / .md 公式保护切块 + BM25 + 向量 RRF + 0.05 防幻觉闸门
            </p>
          </div>
          <div className="flex items-center gap-2">
            <button
              id="btnSyncLocalKnowledge"
              type="button"
              disabled={Boolean(syncState?.running)}
              onClick={startLocalSync}
              className="inline-flex h-8 items-center gap-1.5 rounded-lg bg-[var(--accent)] px-3 text-[12px] font-medium text-white hover:bg-[var(--accent-hover)] disabled:opacity-55"
            >
              <RefreshCw className={`h-3.5 w-3.5 ${syncState?.running ? "animate-spin" : ""}`} />
              <span>{syncState?.running ? "同步入库中..." : "同步本地目录"}</span>
            </button>
            <button
              type="button"
              onClick={loadDocs}
              className="inline-flex h-8 items-center gap-1.5 rounded-lg border border-[var(--border-strong)] bg-[var(--bg-canvas)] px-3 text-[12px] hover:bg-[var(--bg-subtle)]"
            >
              <RefreshCw className="h-3.5 w-3.5" /> 刷新
            </button>
          </div>
        </div>

        {syncState && (syncState.running || syncState.finished_at > 0) && (
          <div className="rounded-xl border border-[var(--accent-border)] bg-[var(--accent-soft)] px-4 py-2.5 text-[12px]">
            <div className="flex flex-wrap items-center justify-between gap-2 font-medium text-[var(--accent)]">
              <span>
                {syncState.running
                  ? `正在扫描同步本地文献（${syncState.processed || 0} / ${syncState.total || "?"}）`
                  : `最近一次目录同步完成（共扫描 ${syncState.total || 0} 篇）`}
              </span>
              <span className="font-mono-code text-[11.5px]">
                新增 {syncState.ingested || 0} · 跳过重复 {syncState.skipped || 0}
                {syncState.errors ? ` · 失败 ${syncState.errors}` : ""}
              </span>
            </div>
            {syncState.running && syncState.current_file && (
              <div className="mt-1 truncate font-mono-code text-[11px] text-[var(--ink-secondary)]">
                当前处理：{syncState.current_file}
              </div>
            )}
          </div>
        )}

        <div
          onClick={() => fileRef.current?.click()}
          onDragOver={(e) => {
            e.preventDefault();
            setDragOver(true);
          }}
          onDragLeave={() => setDragOver(false)}
          onDrop={(e) => {
            e.preventDefault();
            setDragOver(false);
            if (e.dataTransfer.files.length) uploadFiles(e.dataTransfer.files);
          }}
          className={`cursor-pointer rounded-2xl border-2 border-dashed p-6 text-center transition-colors ${
            dragOver
              ? "border-[var(--accent)] bg-[var(--accent-soft)]"
              : "border-[var(--border-strong)] bg-[var(--bg-canvas)] hover:border-[var(--accent-border)]"
          }`}
        >
          <UploadCloud className="mx-auto mb-2 h-6 w-6 text-[var(--accent)]" />
          <div className="text-[13.5px] font-medium text-[var(--ink)]">
            {uploading || "拖拽论文 PDF / .tex / .md 到此处，或点击直接入库 RAG"}
          </div>
          <div className="mt-1 text-[12px] text-[var(--ink-muted)]">
            自动保留双栏阅读顺序与公式块完整性，写入 SQLite WAL 知识库
          </div>
          <input
            ref={fileRef}
            type="file"
            accept=".pdf,.tex,.md,.txt"
            multiple
            className="hidden"
            onChange={(e) => {
              if (e.target.files?.length) uploadFiles(e.target.files);
              e.target.value = "";
            }}
          />
        </div>

        <div className="rounded-2xl border border-[var(--border)] bg-[var(--bg-canvas)] p-4 shadow-[var(--shadow-card)]">
          <div className="mb-3 text-[13.5px] font-semibold text-[var(--ink)]">零 Token 混合检索测试</div>
          <div className="flex gap-2">
            <input
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              onKeyDown={(e) => e.key === "Enter" && runSearch()}
              placeholder="例如：Mean-Field Game Fokker-Planck mass conservation"
              className="h-9 flex-1 rounded-lg border border-[var(--border-strong)] bg-[var(--bg-canvas)] px-3 text-[13px]"
            />
            <button
              type="button"
              onClick={runSearch}
              className="inline-flex h-9 items-center gap-1.5 rounded-lg bg-[var(--accent)] px-4 text-[13px] font-medium text-white hover:bg-[var(--accent-hover)]"
            >
              <Search className="h-3.5 w-3.5" /> 检索
            </button>
          </div>
          {belowInfo && <div className="mt-3 text-[12.5px] text-[var(--accent)]">{belowInfo}</div>}
          {hits && hits.length > 0 && (
            <div className="mt-3 divide-y divide-[var(--border)]">
              {hits.map((h, i) => {
                const canOpen = Boolean(onPreviewFile && (h.source_path || h.cite_key));
                return (
                  <div
                    key={i}
                    onClick={() => canOpen && handleOpenDocPreview(h, h.page_num)}
                    className={`py-2.5 ${
                      canOpen ? "cursor-pointer rounded-lg px-2 -mx-2 transition-colors hover:bg-[var(--bg-subtle)]" : ""
                    }`}
                    title={canOpen ? "点击在右侧栏打开对应文献阅读" : undefined}
                  >
                    <div className="flex items-center justify-between gap-2 text-[12.5px] font-semibold text-[var(--ink)]">
                      <span className="min-w-0 truncate">{h.citation}</span>
                      <div className="flex shrink-0 items-center gap-2">
                        {canOpen && (
                          <span className="inline-flex items-center gap-1 rounded-md border border-[var(--accent-border)] bg-[var(--accent-soft)] px-1.5 py-0.5 text-[11px] font-medium text-[var(--accent)]">
                            <Eye className="h-3 w-3" />
                            {h.page_num ? `P.${h.page_num} 阅读` : "右侧阅读"}
                          </span>
                        )}
                        <span className="font-mono-code text-[11.5px] text-[var(--accent)]">{h.score}</span>
                      </div>
                    </div>
                    <div className="mt-1 text-[12px] text-[var(--ink-secondary)]">{h.snippet}</div>
                  </div>
                );
              })}
            </div>
          )}
        </div>

        <div className="overflow-hidden rounded-2xl border border-[var(--border)] bg-[var(--bg-canvas)] shadow-[var(--shadow-card)]">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--border)] px-4 py-3">
            <div className="flex items-center gap-2 text-[13.5px] font-semibold text-[var(--ink)]">
              <BookOpen className="h-4 w-4 text-[var(--accent)]" />
              <span>已入库文献目录（{total} 篇）</span>
              {onPreviewFile && (
                <span className="hidden text-[11.5px] font-normal text-[var(--ink-muted)] sm:inline">
                  · 点击任意文献在右侧栏打开阅读
                </span>
              )}
            </div>
            <div className="flex items-center gap-2">
              {docFilter.trim() && (
                <span className="text-[11.5px] text-[var(--ink-muted)]">
                  匹配 {filteredDocs.length} / {total}
                </span>
              )}
              <div className="relative">
                <Search className="pointer-events-none absolute left-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-[var(--ink-muted)]" />
                <input
                  value={docFilter}
                  onChange={(e) => setDocFilter(e.target.value)}
                  placeholder="筛选标题 / Cite Key..."
                  className="h-7 w-48 rounded-lg border border-[var(--border-strong)] bg-[var(--bg-subtle)] pl-7 pr-2.5 text-[12px] text-[var(--ink)] placeholder:text-[var(--ink-muted)] focus:border-[var(--accent-border)] focus:bg-[var(--bg-canvas)] focus:outline-none sm:w-56"
                />
              </div>
            </div>
          </div>
          <div className="quiet-scroll max-h-[460px] overflow-x-auto">
            <table className="w-full border-collapse text-[12.5px]">
              <thead className="sticky top-0 z-10 bg-[var(--bg-subtle)] text-[11.5px] text-[var(--ink-muted)]">
                <tr>
                  <th className="border-b border-[var(--border)] px-3.5 py-2 text-left">Cite Key</th>
                  <th className="border-b border-[var(--border)] px-3.5 py-2 text-left">标题</th>
                  <th className="border-b border-[var(--border)] px-3.5 py-2 text-left whitespace-nowrap">分仓</th>
                  <th className="border-b border-[var(--border)] px-3.5 py-2 text-left whitespace-nowrap">类型</th>
                  <th className="border-b border-[var(--border)] px-3.5 py-2 text-left whitespace-nowrap">切块</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[var(--border)]">
                {visibleDocs.length === 0 ? (
                  <tr>
                    <td colSpan={5} className="px-4 py-8 text-center text-[12.5px] text-[var(--ink-muted)]">
                      {docFilter.trim() ? "没有匹配的已入库文献" : "暂未录入文献，拖拽文件至上方或点击「同步本地目录」即可入库"}
                    </td>
                  </tr>
                ) : (
                  visibleDocs.map((d) => {
                    const isMissing = d.file_exists === false;
                    const isReading = Boolean(
                      activePreviewKey && d.source_path && normalizeFsPathKey(d.source_path) === activePreviewKey
                    );
                    const clickable = Boolean(onPreviewFile);
                    return (
                      <tr
                        key={d.doc_id || d.cite_key}
                        tabIndex={clickable ? 0 : undefined}
                        role={clickable ? "button" : undefined}
                        onClick={() => clickable && handleOpenDocPreview(d)}
                        onKeyDown={(e) => {
                          if (clickable && (e.key === "Enter" || e.key === " ")) {
                            e.preventDefault();
                            handleOpenDocPreview(d);
                          }
                        }}
                        title={
                          isMissing
                            ? `原文件不存在或已移动：${d.source_path || d.title}`
                            : clickable
                              ? `点击在右侧栏打开阅读：${d.title}`
                              : d.title
                        }
                        className={`group transition-colors ${
                          clickable ? "cursor-pointer" : ""
                        } ${
                          isReading
                            ? "bg-[var(--accent-soft)]"
                            : "hover:bg-[var(--bg-subtle)]"
                        } ${isMissing ? "opacity-55" : ""}`}
                      >
                        <td
                          className="max-w-[170px] truncate px-3.5 py-2 font-mono-code text-[11.5px] text-[var(--accent)]"
                          title={d.cite_key}
                        >
                          {d.cite_key}
                        </td>
                        <td className="min-w-[200px] px-3.5 py-2 text-[var(--ink)]">
                          <div className="flex items-center justify-between gap-2">
                            <span className={isReading ? "font-medium text-[var(--accent)]" : ""}>
                              {d.title}
                            </span>
                            {clickable && (
                              <span
                                className={`inline-flex shrink-0 items-center gap-1 rounded-md px-1.5 py-0.5 text-[11px] transition-opacity ${
                                  isReading
                                    ? "border border-[var(--accent-border)] bg-[var(--bg-canvas)] font-medium text-[var(--accent)] opacity-100"
                                    : isMissing
                                      ? "text-[var(--ink-muted)] opacity-75"
                                      : "border border-[var(--border)] bg-[var(--bg-canvas)] text-[var(--ink-secondary)] opacity-0 group-hover:opacity-100 group-focus:opacity-100"
                                }`}
                              >
                                <Eye className="h-3 w-3" />
                                <span>{isReading ? "阅读中" : isMissing ? "文件缺失" : "右侧阅读"}</span>
                              </span>
                            )}
                          </div>
                        </td>
                        <td className="whitespace-nowrap px-3.5 py-2 text-[var(--ink-secondary)]">
                          {d.corpus_type}
                        </td>
                        <td className="whitespace-nowrap px-3.5 py-2 uppercase text-[var(--ink-muted)]">
                          {d.file_type}
                        </td>
                        <td className="whitespace-nowrap px-3.5 py-2 font-mono-code text-[var(--ink-secondary)]">
                          {d.chunk_count}
                        </td>
                      </tr>
                    );
                  })
                )}
              </tbody>
            </table>
          </div>
          {!docFilter.trim() && !showAllDocs && filteredDocs.length > 200 && (
            <div className="border-t border-[var(--border)] bg-[var(--bg-subtle)]/50 px-4 py-2 text-center">
              <button
                type="button"
                onClick={() => setShowAllDocs(true)}
                className="text-[12px] font-medium text-[var(--accent)] hover:underline"
              >
                展开全部已入库文献（还有 {filteredDocs.length - 200} 篇）
              </button>
            </div>
          )}
        </div>
      </div>
    </div>
  );
};

/* ===================== 4. System: Memory, MCP, 60-Task Bench & Cherry Studio Card ===================== */
const MEMORY_CATEGORY_LABELS: Record<string, string> = {
  preference: "研究偏好",
  convention: "数学与编码约定",
  project_fact: "课题与环境事实",
  pitfall: "排障经验",
};

export const SystemPanel: React.FC<{
  data: any;
  onRefresh: () => void;
  onToast: (msg: string) => void;
}> = ({ data, onRefresh, onToast }) => {
  const [copiedUrl, setCopiedUrl] = useState(false);
  const [mems, setMems] = useState<any[]>(() => (Array.isArray(data?.memories) ? data.memories : []));
  const [memSearch, setMemSearch] = useState("");
  const [memCat, setMemCat] = useState<string>("all");
  const [selectedKeys, setSelectedKeys] = useState<Set<string>>(new Set());
  const [confirmClearAll, setConfirmClearAll] = useState(false);
  const [busyMemKey, setBusyMemKey] = useState<string | null>(null);
  const [showAddForm, setShowAddForm] = useState(false);
  const [newKey, setNewKey] = useState("");
  const [newCat, setNewCat] = useState("preference");
  const [newImp, setNewImp] = useState(3);
  const [newContent, setNewContent] = useState("");

  useEffect(() => {
    if (Array.isArray(data?.memories)) {
      setMems(data.memories);
    }
  }, [data?.memories]);

  const mcps = data?.mcp_servers || [];
  const bench = data?.benchmark || {};
  const bridgeUrl = `${window.location.origin}/v1`;

  const enabledCount = mems.filter((m) => m.enabled !== false).length;
  const filteredMems = mems.filter((m) => {
    if (memCat !== "all" && m.category !== memCat) return false;
    const q = memSearch.trim().toLowerCase();
    if (!q) return true;
    return (
      String(m.key || "").toLowerCase().includes(q) ||
      String(m.content || "").toLowerCase().includes(q) ||
      String(MEMORY_CATEGORY_LABELS[m.category] || m.category || "").toLowerCase().includes(q)
    );
  });

  const allFilteredSelected =
    filteredMems.length > 0 && filteredMems.every((m) => selectedKeys.has(m.key));

  const toggleSelectKey = (key: string) => {
    setSelectedKeys((prev) => {
      const next = new Set(prev);
      if (next.has(key)) next.delete(key);
      else next.add(key);
      return next;
    });
  };

  const toggleSelectAllFiltered = () => {
    setSelectedKeys((prev) => {
      const next = new Set(prev);
      if (allFilteredSelected) {
        filteredMems.forEach((m) => next.delete(m.key));
      } else {
        filteredMems.forEach((m) => next.add(m.key));
      }
      return next;
    });
  };

  const handleDeleteOne = async (key: string) => {
    setBusyMemKey(key);
    try {
      const res = await api<{ memories: any[] }>(`/api/memories/${encodeURIComponent(key)}`, {
        method: "DELETE",
      });
      setMems(res.memories || []);
      setSelectedKeys((prev) => {
        const next = new Set(prev);
        next.delete(key);
        return next;
      });
      onToast(`已删除长期记忆「${key}」`);
      onRefresh();
    } catch (e: any) {
      onToast(`删除失败：${e.message}`);
    } finally {
      setBusyMemKey(null);
    }
  };

  const handleToggleEnabled = async (m: any) => {
    const nextEnabled = m.enabled === false;
    setBusyMemKey(m.key);
    try {
      const res = await api<{ memories: any[] }>(
        `/api/memories/${encodeURIComponent(m.key)}/enabled`,
        {
          method: "PATCH",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ enabled: nextEnabled }),
        }
      );
      setMems(res.memories || []);
      onToast(
        nextEnabled
          ? `已重新启用「${m.key}」，将自动注入后续对话`
          : `已暂停「${m.key}」，不会再影响其他工作任务`
      );
      onRefresh();
    } catch (e: any) {
      onToast(`切换状态失败：${e.message}`);
    } finally {
      setBusyMemKey(null);
    }
  };

  const handleBatchDelete = async () => {
    const keys = Array.from(selectedKeys);
    if (keys.length === 0) return;
    setBusyMemKey("__batch__");
    try {
      const res = await api<{ deleted_count: number; memories: any[] }>(
        "/api/memories/batch-delete",
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ keys }),
        }
      );
      setMems(res.memories || []);
      setSelectedKeys(new Set());
      onToast(`已批量删除 ${res.deleted_count} 条长期记忆`);
      onRefresh();
    } catch (e: any) {
      onToast(`批量删除失败：${e.message}`);
    } finally {
      setBusyMemKey(null);
    }
  };

  const handleClearAll = async () => {
    setBusyMemKey("__clear__");
    try {
      const res = await api<{ deleted_count: number }>("/api/memories", {
        method: "DELETE",
      });
      setMems([]);
      setSelectedKeys(new Set());
      setConfirmClearAll(false);
      onToast(`已清空全部 ${res.deleted_count} 条长期记忆`);
      onRefresh();
    } catch (e: any) {
      onToast(`清空失败：${e.message}`);
    } finally {
      setBusyMemKey(null);
    }
  };

  const handleAddMemory = async () => {
    const k = newKey.trim();
    const c = newContent.trim();
    if (!k || !c) {
      onToast("请填写记忆标识 key 与内容");
      return;
    }
    setBusyMemKey("__add__");
    try {
      const res = await api<{ memories: any[] }>("/api/memories", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          key: k,
          content: c,
          category: newCat,
          importance: newImp,
        }),
      });
      setMems(res.memories || []);
      setNewKey("");
      setNewContent("");
      setShowAddForm(false);
      onToast(`已保存长期记忆「${k}」`);
      onRefresh();
    } catch (e: any) {
      onToast(`保存失败：${e.message}`);
    } finally {
      setBusyMemKey(null);
    }
  };

  return (
    <div className="quiet-scroll h-full bg-[var(--bg-app)] p-6">
      <div className="mx-auto max-w-[1060px] space-y-5">
        <div className="flex items-center justify-between">
          <div>
            <h2 className="m-0 text-[16px] font-semibold text-[var(--ink)]">
              科研记忆 · 外部 MCP · 60 题基准 · OpenAI 桥接
            </h2>
          </div>
          <button
            type="button"
            onClick={onRefresh}
            className="inline-flex h-8 items-center gap-1.5 rounded-lg border border-[var(--border-strong)] bg-[var(--bg-canvas)] px-3 text-[12px] hover:bg-[var(--bg-subtle)]"
          >
            <RefreshCw className="h-3.5 w-3.5" /> 刷新
          </button>
        </div>

        {/* Cherry Studio / OpenAI Bridge Quick Card */}
        <div className="rounded-2xl border border-[var(--accent-border)] bg-[var(--accent-soft)] p-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <div className="text-[13.5px] font-semibold text-[var(--ink)]">
                Cherry Studio / Open WebUI 兼容网关已在线
              </div>
              <div className="mt-0.5 text-[12px] text-[var(--ink-secondary)]">
                模型：dynopt-master / dynopt-solve / dynopt-fast / dynopt-deep · Key 占位：sk-dynopt-local
              </div>
            </div>
            <button
              type="button"
              onClick={async () => {
                await navigator.clipboard.writeText(bridgeUrl);
                setCopiedUrl(true);
                onToast(`已复制 ${bridgeUrl}`);
                setTimeout(() => setCopiedUrl(false), 1500);
              }}
              className="inline-flex h-8 items-center gap-1.5 rounded-lg bg-[var(--accent)] px-3 font-mono-code text-[12px] font-medium text-white hover:bg-[var(--accent-hover)]"
            >
              {copiedUrl ? <Check className="h-3.5 w-3.5" /> : <Copy className="h-3.5 w-3.5" />}
              <span>{bridgeUrl}</span>
            </button>
          </div>
        </div>

        <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
          <div className="rounded-2xl border border-[var(--border)] bg-[var(--bg-canvas)] p-4">
            <h3 className="m-0 mb-2 text-[14px] font-semibold text-[var(--ink)]">DynOpt-Bench v1（60 题）</h3>
            <div className="text-[13px] text-[var(--ink-secondary)]">
              一致性校验：<strong className="text-[var(--ok)]">{bench.passed ? "PASS" : "CHECK"}</strong> · 总题量{" "}
              <strong>{bench.total_tasks || 0}</strong>
            </div>
            <pre className="mt-2.5 rounded-xl border border-[var(--border)] bg-[var(--bg-subtle)] p-3 font-mono-code text-[11.5px]">
              {JSON.stringify(bench.level_counts || {}, null, 2)}
            </pre>
          </div>

          <div className="rounded-2xl border border-[var(--border)] bg-[var(--bg-canvas)] p-4">
            <h3 className="m-0 mb-2 text-[14px] font-semibold text-[var(--ink)]">外部科研 MCP 服务</h3>
            {mcps.length === 0 ? (
              <div className="text-[12.5px] text-[var(--ink-muted)]">未配置外部 MCP 服务</div>
            ) : (
              <div className="divide-y divide-[var(--border)]">
                {mcps.map((m: any) => (
                  <div key={m.name} className="flex items-center justify-between py-2 text-[12.5px]">
                    <div>
                      <span className="font-semibold text-[var(--ink)]">{m.name}</span>{" "}
                      <span className="font-mono-code text-[11px] text-[var(--ink-muted)]">{m.transport}</span>
                    </div>
                    <span className={`rounded-full px-2 py-0.5 text-[11px] ${m.enabled ? "bg-[var(--ok-soft)] text-[var(--ok)]" : "bg-[var(--bg-subtle)] text-[var(--ink-muted)]"}`}>
                      {m.enabled ? "已启用" : "停用"}
                    </span>
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>

        {/* Long-Term Research Memory Manager */}
        <div
          id="researchMemoryPanel"
          className="rounded-2xl border border-[var(--border)] bg-[var(--bg-canvas)] p-4"
        >
          <div className="flex flex-wrap items-start justify-between gap-3">
            <div>
              <h3 className="m-0 flex items-center gap-2 text-[14px] font-semibold text-[var(--ink)]">
                <Database className="h-4 w-4 text-[var(--accent)]" />
                <span>长期科研记忆</span>
                <span className="rounded-full bg-[var(--bg-subtle)] px-2 py-0.5 font-mono-code text-[11px] font-normal text-[var(--ink-secondary)]">
                  注入中 {enabledCount} / 共 {mems.length} 条
                </span>
              </h3>
              <p className="m-0 mt-1 text-[12px] text-[var(--ink-muted)]">
                仅标记为「注入中」的条目会自动进入对话提示词；切换不同课题或项目时，可随时暂停、单条删除、勾选批量删除或一键清空。
              </p>
            </div>

            <div className="flex flex-wrap items-center gap-1.5">
              {selectedKeys.size > 0 && (
                <button
                  id="btnBatchDeleteMemories"
                  type="button"
                  disabled={busyMemKey !== null}
                  onClick={handleBatchDelete}
                  className="inline-flex h-8 items-center gap-1.5 rounded-lg border border-red-200 bg-[var(--danger-soft)] px-2.5 text-[12px] font-medium text-[var(--danger)] hover:bg-red-100 disabled:opacity-50"
                >
                  <Trash2 className="h-3.5 w-3.5" />
                  <span>删除已选 ({selectedKeys.size})</span>
                </button>
              )}

              <button
                id="btnToggleAddMemory"
                type="button"
                onClick={() => setShowAddForm((v) => !v)}
                className="inline-flex h-8 items-center gap-1 rounded-lg border border-[var(--border-strong)] bg-[var(--bg-canvas)] px-2.5 text-[12px] font-medium text-[var(--ink)] hover:border-[var(--accent-border)] hover:bg-[var(--accent-soft)] hover:text-[var(--accent)]"
              >
                <Plus className="h-3.5 w-3.5" />
                <span>新增记忆</span>
              </button>

              {mems.length > 0 &&
                (confirmClearAll ? (
                  <div className="inline-flex items-center gap-1 rounded-lg border border-red-200 bg-[var(--danger-soft)] px-2 py-1 text-[11.5px]">
                    <span className="text-[var(--danger)]">确认清空全部？</span>
                    <button
                      id="btnConfirmClearAllMemories"
                      type="button"
                      disabled={busyMemKey !== null}
                      onClick={handleClearAll}
                      className="rounded bg-[var(--danger)] px-2 py-0.5 font-medium text-white hover:opacity-90"
                    >
                      确认清空
                    </button>
                    <button
                      type="button"
                      onClick={() => setConfirmClearAll(false)}
                      className="rounded px-1.5 py-0.5 text-[var(--ink-secondary)] hover:bg-[var(--bg-canvas)]"
                    >
                      取消
                    </button>
                  </div>
                ) : (
                  <button
                    id="btnClearAllMemories"
                    type="button"
                    disabled={busyMemKey !== null}
                    onClick={() => setConfirmClearAll(true)}
                    className="inline-flex h-8 items-center gap-1 rounded-lg border border-[var(--border-strong)] bg-[var(--bg-canvas)] px-2.5 text-[12px] text-[var(--danger)] hover:border-red-200 hover:bg-[var(--danger-soft)] disabled:opacity-50"
                  >
                    <Trash2 className="h-3.5 w-3.5" />
                    <span>清空全部</span>
                  </button>
                ))}
            </div>
          </div>

          {showAddForm && (
            <div className="mt-3 rounded-xl border border-[var(--accent-border)] bg-[var(--bg-subtle)] p-3">
              <div className="grid grid-cols-1 gap-2 sm:grid-cols-3">
                <input
                  value={newKey}
                  onChange={(e) => setNewKey(e.target.value)}
                  placeholder="唯一短键（如 target_journal）"
                  className="h-8 rounded-lg border border-[var(--border-strong)] bg-[var(--bg-canvas)] px-2.5 font-mono-code text-[12px] text-[var(--ink)] outline-none focus:border-[var(--accent)]"
                />
                <select
                  value={newCat}
                  onChange={(e) => setNewCat(e.target.value)}
                  className="h-8 rounded-lg border border-[var(--border-strong)] bg-[var(--bg-canvas)] px-2 text-[12px] text-[var(--ink)]"
                >
                  <option value="preference">研究偏好 (preference)</option>
                  <option value="convention">数学与编码约定 (convention)</option>
                  <option value="project_fact">课题与环境事实 (project_fact)</option>
                  <option value="pitfall">排障经验 (pitfall)</option>
                </select>
                <select
                  value={newImp}
                  onChange={(e) => setNewImp(Number(e.target.value))}
                  className="h-8 rounded-lg border border-[var(--border-strong)] bg-[var(--bg-canvas)] px-2 text-[12px] text-[var(--ink)]"
                >
                  <option value={5}>优先级 P5（最高）</option>
                  <option value={4}>优先级 P4（高）</option>
                  <option value={3}>优先级 P3（默认）</option>
                  <option value={2}>优先级 P2（低）</option>
                  <option value={1}>优先级 P1（参考）</option>
                </select>
              </div>
              <div className="mt-2 flex gap-2">
                <input
                  value={newContent}
                  onChange={(e) => setNewContent(e.target.value)}
                  placeholder="记忆正文内容，例如：当前论文默认采用 IEEE TAC 10 页双栏模板..."
                  className="h-8 flex-1 rounded-lg border border-[var(--border-strong)] bg-[var(--bg-canvas)] px-2.5 text-[12.5px] text-[var(--ink)] outline-none focus:border-[var(--accent)]"
                />
                <button
                  type="button"
                  disabled={busyMemKey !== null}
                  onClick={handleAddMemory}
                  className="inline-flex h-8 items-center rounded-lg bg-[var(--accent)] px-3 text-[12px] font-medium text-white hover:bg-[var(--accent-hover)] disabled:opacity-50"
                >
                  保存
                </button>
              </div>
            </div>
          )}

          {mems.length > 0 && (
            <div className="mt-3 flex flex-wrap items-center justify-between gap-2 border-y border-[var(--border)] py-2">
              <div className="flex flex-wrap items-center gap-1.5">
                <label className="mr-1 inline-flex cursor-pointer items-center gap-1.5 text-[12px] text-[var(--ink-secondary)] select-none">
                  <input
                    type="checkbox"
                    checked={allFilteredSelected}
                    onChange={toggleSelectAllFiltered}
                    className="h-3.5 w-3.5 accent-[var(--accent)]"
                  />
                  <span>全选当前</span>
                </label>
                {[
                  { id: "all", label: "全部" },
                  { id: "preference", label: "研究偏好" },
                  { id: "convention", label: "数学/编码约定" },
                  { id: "project_fact", label: "课题事实" },
                  { id: "pitfall", label: "排障经验" },
                ].map((c) => (
                  <button
                    key={c.id}
                    type="button"
                    onClick={() => setMemCat(c.id)}
                    className={`rounded-full px-2.5 py-0.5 text-[11.5px] transition-colors ${
                      memCat === c.id
                        ? "bg-[var(--accent-soft)] font-medium text-[var(--accent)] ring-1 ring-[var(--accent-border)]"
                        : "bg-[var(--bg-subtle)] text-[var(--ink-secondary)] hover:text-[var(--ink)]"
                    }`}
                  >
                    {c.label}
                  </button>
                ))}
              </div>
              <div className="flex items-center gap-1.5 rounded-lg border border-[var(--border)] bg-[var(--bg-subtle)] px-2.5 py-1">
                <Search className="h-3 w-3 text-[var(--ink-muted)]" />
                <input
                  value={memSearch}
                  onChange={(e) => setMemSearch(e.target.value)}
                  placeholder="筛选记忆关键词..."
                  className="w-36 border-none bg-transparent text-[11.5px] text-[var(--ink)] outline-none placeholder:text-[var(--ink-muted)]"
                />
              </div>
            </div>
          )}

          {mems.length === 0 ? (
            <div className="py-6 text-center text-[12.5px] text-[var(--ink-muted)]">
              暂无长期记忆条目。在对话中告知你的长期习惯或点击右上角「新增记忆」即可保存。
            </div>
          ) : filteredMems.length === 0 ? (
            <div className="py-5 text-center text-[12.5px] text-[var(--ink-muted)]">
              当前筛选条件下没有匹配的记忆条目
            </div>
          ) : (
            <div className="divide-y divide-[var(--border)]">
              {filteredMems.map((m: any) => {
                const isEnabled = m.enabled !== false;
                const isSelected = selectedKeys.has(m.key);
                const isBusy = busyMemKey === m.key;
                return (
                  <div
                    key={m.key}
                    data-memory-key={m.key}
                    className={`flex items-start justify-between gap-3 py-2.5 text-[12.5px] transition-opacity ${
                      isEnabled ? "opacity-100" : "opacity-60"
                    }`}
                  >
                    <div className="flex min-w-0 flex-1 items-start gap-2.5">
                      <input
                        type="checkbox"
                        checked={isSelected}
                        onChange={() => toggleSelectKey(m.key)}
                        aria-label={`选择记忆 ${m.key}`}
                        className="mt-1 h-3.5 w-3.5 shrink-0 accent-[var(--accent)]"
                      />
                      <div className="min-w-0 flex-1">
                        <div className="flex flex-wrap items-center gap-1.5">
                          <span className="rounded bg-[var(--bg-subtle)] px-1.5 py-0.5 text-[10.5px] font-medium text-[var(--ink-secondary)] ring-1 ring-[var(--border)]">
                            {MEMORY_CATEGORY_LABELS[m.category] || m.category}
                          </span>
                          <span className="font-mono-code text-[12px] font-semibold text-[var(--accent)]">
                            {m.key}
                          </span>
                          <span className="rounded bg-[var(--bg-subtle)] px-1.5 py-0.5 font-mono-code text-[10px] text-[var(--ink-muted)]">
                            P{m.importance || 3}
                          </span>
                          <span
                            className={`rounded-full px-2 py-0.5 text-[10.5px] font-medium ${
                              isEnabled
                                ? "bg-[var(--ok-soft)] text-[var(--ok)]"
                                : "bg-[var(--bg-subtle)] text-[var(--ink-muted)]"
                            }`}
                          >
                            {isEnabled ? "注入中" : "已暂停"}
                          </span>
                        </div>
                        <div className="mt-1 break-words text-[12.5px] leading-relaxed text-[var(--ink-secondary)]">
                          {m.content}
                        </div>
                      </div>
                    </div>

                    <div className="flex shrink-0 items-center gap-1">
                      <button
                        type="button"
                        disabled={isBusy || busyMemKey === "__batch__" || busyMemKey === "__clear__"}
                        title={
                          isEnabled
                            ? "暂停此记忆（不删除，但不再注入对话，避免影响其他任务）"
                            : "恢复启用此记忆（重新自动注入对话提示词）"
                        }
                        onClick={() => handleToggleEnabled(m)}
                        className="inline-flex h-7 items-center gap-1 rounded-lg border border-[var(--border)] bg-[var(--bg-canvas)] px-2 text-[11.5px] text-[var(--ink-secondary)] hover:bg-[var(--bg-subtle)] hover:text-[var(--ink)] disabled:opacity-45"
                      >
                        {isEnabled ? (
                          <>
                            <PauseCircle className="h-3.5 w-3.5" />
                            <span>暂停</span>
                          </>
                        ) : (
                          <>
                            <PlayCircle className="h-3.5 w-3.5 text-[var(--ok)]" />
                            <span>启用</span>
                          </>
                        )}
                      </button>
                      <button
                        type="button"
                        disabled={isBusy || busyMemKey === "__batch__" || busyMemKey === "__clear__"}
                        title={`永久删除记忆 ${m.key}`}
                        onClick={() => handleDeleteOne(m.key)}
                        className="inline-flex h-7 items-center gap-1 rounded-lg border border-[var(--border)] bg-[var(--bg-canvas)] px-2 text-[11.5px] text-[var(--danger)] hover:border-red-200 hover:bg-[var(--danger-soft)] disabled:opacity-45"
                      >
                        <Trash2 className="h-3.5 w-3.5" />
                        <span>删除</span>
                      </button>
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
