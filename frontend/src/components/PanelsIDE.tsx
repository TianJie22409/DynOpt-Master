import React, { useEffect, useMemo, useRef, useState } from "react";
import CodeMirror from "@uiw/react-codemirror";
import { python } from "@codemirror/lang-python";
import { markdown } from "@codemirror/lang-markdown";
import { json } from "@codemirror/lang-json";
import { javascript } from "@codemirror/lang-javascript";
import { html } from "@codemirror/lang-html";
import { oneDark } from "@codemirror/theme-one-dark";
import {
  ArrowLeft,
  ArrowRight,
  Camera,
  Eraser,
  FileCode2,
  Globe,
  Play,
  Save,
  Send,
  Terminal as TerminalIcon,
} from "lucide-react";
import { api } from "@/lib/api";

/* ===================== 1. CodeMirror 6 File Editor ===================== */
interface CodeEditorPanelProps {
  relPath: string | null;
  content: string;
  dirty: boolean;
  dark: boolean;
  statusText: string;
  onChange: (val: string) => void;
  onSave: () => void;
  onSendToChat: () => void;
}

export const CodeEditorPanel: React.FC<CodeEditorPanelProps> = ({
  relPath,
  content,
  dirty,
  dark,
  statusText,
  onChange,
  onSave,
  onSendToChat,
}) => {
  const extensions = useMemo(() => {
    const p = (relPath || "").toLowerCase();
    if (p.endsWith(".py")) return [python()];
    if (p.endsWith(".json")) return [json()];
    if (p.endsWith(".md") || p.endsWith(".tex")) return [markdown()];
    if (p.endsWith(".js") || p.endsWith(".jsx") || p.endsWith(".ts") || p.endsWith(".tsx")) {
      return [javascript({ jsx: true, typescript: p.endsWith(".ts") || p.endsWith(".tsx") })];
    }
    if (p.endsWith(".html") || p.endsWith(".htm")) return [html()];
    return [];
  }, [relPath]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "s" && relPath) {
        e.preventDefault();
        onSave();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [relPath, onSave]);

  return (
    <div className="flex h-full min-h-0 flex-col bg-[var(--bg-canvas)]">
      <div className="flex items-center justify-between gap-3 border-b border-[var(--border)] px-5 py-2.5">
        <div className="flex min-w-0 items-center gap-2">
          <FileCode2 className="h-4 w-4 shrink-0 text-[var(--accent)]" />
          <span className="truncate font-mono-code text-[13px] font-medium text-[var(--ink)]">
            {relPath || "从右侧项目工作区点击任意文件开始查看与编辑"}
          </span>
          {dirty && (
            <span className="rounded-full bg-[var(--accent-soft)] px-2 py-0.5 text-[10.5px] font-medium text-[var(--accent)]">
              未保存
            </span>
          )}
        </div>
        <div className="flex items-center gap-2">
          <button
            type="button"
            disabled={!relPath}
            onClick={onSendToChat}
            className="inline-flex h-8 items-center gap-1.5 rounded-lg border border-[var(--border-strong)] bg-[var(--bg-canvas)] px-3 text-[12px] font-medium text-[var(--ink)] hover:bg-[var(--bg-subtle)] disabled:opacity-40"
          >
            <Send className="h-3.5 w-3.5 text-[var(--accent)]" />
            <span>发给智能体</span>
          </button>
          <button
            type="button"
            disabled={!relPath}
            onClick={onSave}
            className="inline-flex h-8 items-center gap-1.5 rounded-lg bg-[var(--accent)] px-3 text-[12px] font-medium text-white hover:bg-[var(--accent-hover)] disabled:opacity-40"
          >
            <Save className="h-3.5 w-3.5" />
            <span>保存 (Ctrl+S)</span>
          </button>
        </div>
      </div>

      <div className="quiet-scroll min-h-0 flex-1 overflow-auto">
        {relPath ? (
          <CodeMirror
            value={content}
            height="100%"
            theme={dark ? oneDark : "light"}
            extensions={extensions}
            onChange={(val) => onChange(val)}
            basicSetup={{ lineNumbers: true, foldGutter: true, highlightActiveLine: true }}
            className="h-full text-[13px]"
          />
        ) : (
          <div className="flex h-full items-center justify-center p-10 text-center text-[13px] text-[var(--ink-muted)]">
            点击右侧项目文件树中的 Python / LaTeX / Markdown / JSON 文件即可在此语法高亮编辑
          </div>
        )}
      </div>

      <div className="border-t border-[var(--border)] bg-[var(--bg-subtle)] px-5 py-1.5 text-[11.5px] text-[var(--ink-muted)]">
        {statusText || "就绪"}
      </div>
    </div>
  );
};

/* ===================== 2. Integrated Control Terminal ===================== */
interface TermEntry {
  id: string;
  cwd: string;
  cmd: string;
  stdout: string;
  stderr: string;
  rc: number;
  sec: number;
}

export const TerminalPanel: React.FC<{ cwd: string; onCwdChange: (c: string) => void }> = ({
  cwd,
  onCwdChange,
}) => {
  const [shell, setShell] = useState<"powershell" | "cmd">("powershell");
  const [cmd, setCmd] = useState("");
  const [running, setRunning] = useState(false);
  const [logs, setLogs] = useState<TermEntry[]>([]);
  const [history, setHistory] = useState<string[]>([]);
  const [histIdx, setHistIdx] = useState(-1);
  const screenRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (screenRef.current) screenRef.current.scrollTop = screenRef.current.scrollHeight;
  }, [logs]);

  const execCmd = async (raw: string) => {
    const clean = raw.trim();
    if (!clean || running) return;
    setCmd("");
    setHistory((h) => {
      const next = [...h, clean];
      setHistIdx(next.length);
      return next;
    });
    setRunning(true);
    const startCwd = cwd;
    try {
      const res = await api<{
        cwd: string;
        stdout: string;
        stderr: string;
        returncode: number;
        duration_sec: number;
      }>("/api/terminal/exec", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ command: clean, shell }),
      });
      onCwdChange(res.cwd);
      setLogs((prev) => [
        ...prev,
        {
          id: `${Date.now()}_${Math.random()}`,
          cwd: startCwd,
          cmd: clean,
          stdout: res.stdout || "",
          stderr: res.stderr || "",
          rc: res.returncode,
          sec: res.duration_sec,
        },
      ]);
    } catch (e: any) {
      setLogs((prev) => [
        ...prev,
        {
          id: `${Date.now()}_${Math.random()}`,
          cwd: startCwd,
          cmd: clean,
          stdout: "",
          stderr: e.message || "执行失败",
          rc: 1,
          sec: 0,
        },
      ]);
    } finally {
      setRunning(false);
    }
  };

  return (
    <div className="flex h-full min-h-0 flex-col bg-[var(--bg-canvas)]">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--border)] px-5 py-2.5">
        <div className="flex min-w-0 items-center gap-2">
          <TerminalIcon className="h-4 w-4 shrink-0 text-[var(--accent)]" />
          <span className="text-[13px] font-semibold text-[var(--ink)]">控制终端</span>
          <span className="truncate rounded-md bg-[var(--bg-subtle)] px-2 py-0.5 font-mono-code text-[11.5px] text-[var(--ink-secondary)]">
            {cwd}
          </span>
        </div>
        <div className="flex items-center gap-1.5">
          <select
            value={shell}
            onChange={(e) => setShell(e.target.value as any)}
            className="h-7 rounded-md border border-[var(--border-strong)] bg-[var(--bg-subtle)] px-2 text-[12px] text-[var(--ink)]"
          >
            <option value="powershell">PowerShell</option>
            <option value="cmd">CMD</option>
          </select>
          <button
            type="button"
            onClick={() => execCmd("git status --short")}
            className="h-7 rounded-md border border-[var(--border)] bg-[var(--bg-canvas)] px-2.5 text-[11.5px] text-[var(--ink-secondary)] hover:bg-[var(--bg-subtle)]"
          >
            git status
          </button>
          <button
            type="button"
            onClick={() => execCmd("Get-ChildItem")}
            className="h-7 rounded-md border border-[var(--border)] bg-[var(--bg-canvas)] px-2.5 text-[11.5px] text-[var(--ink-secondary)] hover:bg-[var(--bg-subtle)]"
          >
            ls / dir
          </button>
          <button
            type="button"
            onClick={() => setLogs([])}
            className="inline-flex h-7 items-center gap-1 rounded-md border border-[var(--border)] bg-[var(--bg-canvas)] px-2.5 text-[11.5px] text-[var(--ink-secondary)] hover:bg-[var(--bg-subtle)]"
          >
            <Eraser className="h-3 w-3" />
            <span>清屏</span>
          </button>
        </div>
      </div>

      <div className="flex min-h-0 flex-1 flex-col gap-3 p-4">
        <div
          ref={screenRef}
          className="quiet-scroll flex-1 rounded-xl border border-[#24242c] bg-[#121216] p-4 font-mono-code text-[12.5px] leading-relaxed text-[#e4e4e7]"
        >
          <div className="text-[#8a8a96]">
            DynOpt-Master Integrated Terminal Ready（支持 cd 目录持久化与高危破坏命令拦截）
          </div>
          {logs.map((lg) => (
            <div key={lg.id} className="mt-3">
              <div className="font-semibold text-amber-400">
                [{lg.cwd}]&gt; {lg.cmd}
              </div>
              {lg.stdout && <pre className="m-0 mt-1 whitespace-pre-wrap break-words text-[#e4e4e7]">{lg.stdout}</pre>}
              {lg.stderr && <pre className="m-0 mt-1 whitespace-pre-wrap break-words text-red-400">{lg.stderr}</pre>}
              <div className={`mt-0.5 text-[11px] ${lg.rc === 0 ? "text-teal-400" : "text-red-400"}`}>
                [exit={lg.rc}, {lg.sec}s]
              </div>
            </div>
          ))}
        </div>

        <div className="flex items-center gap-2">
          <div className="flex flex-1 items-center gap-2 rounded-xl border border-[var(--border-strong)] bg-[var(--bg-canvas)] px-3 py-2 focus-within:border-[var(--accent)]">
            <span className="font-mono-code text-[12.5px] font-semibold text-[var(--accent)]">
              {shell === "powershell" ? "PS>" : "CMD>"}
            </span>
            <input
              value={cmd}
              onChange={(e) => setCmd(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter") {
                  e.preventDefault();
                  execCmd(cmd);
                } else if (e.key === "ArrowUp" && history.length) {
                  e.preventDefault();
                  const ni = Math.max(0, histIdx - 1);
                  setHistIdx(ni);
                  setCmd(history[ni] || "");
                } else if (e.key === "ArrowDown" && history.length) {
                  e.preventDefault();
                  const ni = Math.min(history.length, histIdx + 1);
                  setHistIdx(ni);
                  setCmd(history[ni] || "");
                }
              }}
              placeholder="输入命令按 Enter 执行（如 dir、git log -n 5、cd subdir）..."
              className="flex-1 border-none bg-transparent font-mono-code text-[12.5px] text-[var(--ink)] outline-none"
            />
          </div>
          <button
            type="button"
            disabled={running || !cmd.trim()}
            onClick={() => execCmd(cmd)}
            className="inline-flex h-10 items-center gap-1.5 rounded-xl bg-[var(--accent)] px-4 text-[13px] font-medium text-white hover:bg-[var(--accent-hover)] disabled:opacity-45"
          >
            <Play className="h-3.5 w-3.5" />
            <span>执行</span>
          </button>
        </div>
      </div>
    </div>
  );
};

/* ===================== 3. Built-in Research Browser ===================== */
export const BrowserPanel: React.FC<{
  initialUrl?: string;
  onFeedAgent: (text: string) => void;
}> = ({ initialUrl, onFeedAgent }) => {
  const [url, setUrl] = useState(initialUrl || "https://arxiv.org/list/math.OC/recent");
  const [page, setPage] = useState<any>(null);
  const [loading, setLoading] = useState(false);
  const [err, setErr] = useState("");
  const [history, setHistory] = useState<string[]>([]);
  const [histIdx, setHistIdx] = useState(-1);

  const go = async (targetUrl: string, screenshot: boolean, push = true) => {
    const u = targetUrl.trim();
    if (!u) return;
    setLoading(true);
    setErr("");
    try {
      const res = await api<any>("/api/browser/fetch", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ url: u, capture_screenshot: screenshot }),
      });
      setPage(res);
      setUrl(res.url);
      if (push) {
        const sliced = history.slice(0, histIdx + 1);
        sliced.push(res.url);
        setHistory(sliced);
        setHistIdx(sliced.length - 1);
      }
    } catch (e: any) {
      setErr(e.message || "网页加载失败");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    if (initialUrl) {
      setUrl(initialUrl);
      go(initialUrl, false, true);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [initialUrl]);

  const nav = (delta: number) => {
    const nxt = histIdx + delta;
    if (nxt < 0 || nxt >= history.length) return;
    setHistIdx(nxt);
    setUrl(history[nxt]);
    go(history[nxt], false, false);
  };

  return (
    <div className="flex h-full min-h-0 flex-col bg-[var(--bg-canvas)]">
      <div className="flex items-center gap-2 border-b border-[var(--border)] px-4 py-2.5">
        <button
          type="button"
          onClick={() => nav(-1)}
          disabled={histIdx <= 0}
          className="rounded-lg border border-[var(--border)] p-1.5 text-[var(--ink-secondary)] hover:bg-[var(--bg-subtle)] disabled:opacity-35"
        >
          <ArrowLeft className="h-3.5 w-3.5" />
        </button>
        <button
          type="button"
          onClick={() => nav(1)}
          disabled={histIdx >= history.length - 1}
          className="rounded-lg border border-[var(--border)] p-1.5 text-[var(--ink-secondary)] hover:bg-[var(--bg-subtle)] disabled:opacity-35"
        >
          <ArrowRight className="h-3.5 w-3.5" />
        </button>
        <div className="flex flex-1 items-center gap-2 rounded-lg border border-[var(--border-strong)] bg-[var(--bg-subtle)] px-3 py-1.5 focus-within:border-[var(--accent)] focus-within:bg-[var(--bg-canvas)]">
          <Globe className="h-3.5 w-3.5 text-[var(--ink-muted)]" />
          <input
            value={url}
            onChange={(e) => setUrl(e.target.value)}
            onKeyDown={(e) => e.key === "Enter" && go(url, false)}
            placeholder="输入论文、arXiv 或文档网址..."
            className="flex-1 border-none bg-transparent font-mono-code text-[12.5px] text-[var(--ink)] outline-none"
          />
        </div>
        <button
          type="button"
          disabled={loading}
          onClick={() => go(url, false)}
          className="h-8 rounded-lg bg-[var(--accent)] px-3 text-[12px] font-medium text-white hover:bg-[var(--accent-hover)] disabled:opacity-50"
        >
          {loading ? "加载中..." : "访问并抽取"}
        </button>
        <button
          type="button"
          disabled={loading}
          onClick={() => go(url, true)}
          className="inline-flex h-8 items-center gap-1 rounded-lg border border-[var(--border-strong)] bg-[var(--bg-canvas)] px-2.5 text-[12px] text-[var(--ink)] hover:bg-[var(--bg-subtle)]"
        >
          <Camera className="h-3.5 w-3.5 text-[var(--accent)]" />
          <span>真实截图</span>
        </button>
        <button
          type="button"
          disabled={!page}
          onClick={() =>
            page &&
            onFeedAgent(
              `请基于以下内置浏览器抓取的网页内容回答我的问题：\n标题：${page.title}\n链接：${page.url}\n正文摘录：\n${String(
                page.text_content || ""
              ).slice(0, 4000)}\n\n我的问题：`
            )
          }
          className="inline-flex h-8 items-center gap-1 rounded-lg border border-[var(--accent-border)] bg-[var(--accent-soft)] px-2.5 text-[12px] font-medium text-[var(--accent)] hover:bg-[var(--accent-soft-2)] disabled:opacity-40"
        >
          <Send className="h-3.5 w-3.5" />
          <span>喂给智能体</span>
        </button>
      </div>

      {err && (
        <div className="border-b border-red-200 bg-[var(--danger-soft)] px-5 py-2 text-[12.5px] text-[var(--danger)]">
          {err}
        </div>
      )}

      <div className="grid min-h-0 flex-1 grid-cols-1 gap-3 p-4 lg:grid-cols-[1.25fr_1fr]">
        <div className="flex min-h-0 flex-col overflow-hidden rounded-xl border border-[var(--border)] bg-[var(--bg-subtle)]">
          <div className="flex items-center justify-between border-b border-[var(--border)] bg-[var(--bg-canvas)] px-3.5 py-2 text-[12px] font-medium text-[var(--ink-secondary)]">
            <span className="truncate">{page?.title || "视觉预览区（支持 iframe 与无头真实截图）"}</span>
            {page && (
              <span className="rounded-full bg-[var(--bg-subtle)] px-2 py-0.5 text-[11px]">
                {page.screenshot_url ? "无头截图" : page.iframe_allowed ? "iframe" : "反嵌站点"}
              </span>
            )}
          </div>
          <div className="quiet-scroll flex flex-1 items-center justify-center">
            {!page ? (
              <div className="p-6 text-center text-[12.5px] text-[var(--ink-muted)]">
                输入网址点击「访问并抽取」或「真实截图」即可浏览
              </div>
            ) : page.screenshot_url ? (
              <a href={page.screenshot_url} target="_blank" rel="noreferrer" className="block h-full w-full overflow-auto">
                <img src={page.screenshot_url} alt={page.title} className="block w-full" />
              </a>
            ) : page.iframe_allowed ? (
              <iframe src={page.url} title={page.title} className="h-full w-full border-none bg-white" />
            ) : (
              <div className="p-6 text-center text-[12.5px] text-[var(--ink-muted)]">
                <p className="mb-3">该网站设置了 X-Frame-Options/CSP 禁止 iframe 嵌套。</p>
                <button
                  type="button"
                  onClick={() => go(page.url, true, false)}
                  className="rounded-lg bg-[var(--accent)] px-3.5 py-2 text-[12.5px] font-medium text-white hover:bg-[var(--accent-hover)]"
                >
                  用本机 Chrome/Edge 拍真实页面截图
                </button>
              </div>
            )}
          </div>
        </div>

        <div className="flex min-h-0 flex-col overflow-hidden rounded-xl border border-[var(--border)] bg-[var(--bg-canvas)]">
          <div className="flex items-center justify-between border-b border-[var(--border)] bg-[var(--bg-subtle)] px-3.5 py-2 text-[12px] font-medium text-[var(--ink-secondary)]">
            <span>洁净正文与页面链接</span>
            {page && <span className="font-mono-code text-[11px]">HTTP {page.http_status}</span>}
          </div>
          <div className="quiet-scroll flex-1 p-4 text-[12.5px] leading-relaxed text-[var(--ink)]">
            {page ? (
              <>
                <div className="mb-1 text-[14px] font-semibold">{page.title}</div>
                <div className="mb-3 truncate font-mono-code text-[11px] text-[var(--ink-muted)]">
                  {page.url}
                </div>
                <div className="whitespace-pre-wrap break-words text-[var(--ink-secondary)]">
                  {page.text_content}
                </div>
                {page.links?.length > 0 && (
                  <div className="mt-4 border-t border-[var(--border)] pt-3">
                    <div className="mb-1.5 text-[12px] font-semibold text-[var(--ink)]">页面快捷链接</div>
                    <div className="space-y-1">
                      {page.links.slice(0, 15).map((lk: any, i: number) => (
                        <button
                          key={i}
                          type="button"
                          onClick={() => go(lk.url, false)}
                          className="block truncate text-left text-[12px] text-[var(--accent)] hover:underline"
                        >
                          {lk.text}
                        </button>
                      ))}
                    </div>
                  </div>
                )}
              </>
            ) : (
              <div className="text-[var(--ink-muted)]">等待加载网页...</div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
};
