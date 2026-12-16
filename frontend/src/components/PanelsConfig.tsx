import React, { useEffect, useRef, useState } from "react";
import {
  Blocks,
  CheckCircle2,
  Cpu,
  Edit3,
  Play,
  Plug,
  RefreshCw,
  Search,
  Star,
  Trash2,
  Zap,
} from "lucide-react";
import { api, formatCtxKM, formatEffortShort, splitCtxToUnit } from "@/lib/api";
import type {
  ExternalPluginItem,
  KernelDefaultInfo,
  ModelCapabilities,
  ModelConfigVO,
  ModelPreset,
  SkillMeta,
} from "@/types";

/* ===================== 1. zrtagent-Style Model Tuning Center ===================== */
interface ModelsPanelProps {
  models: ModelConfigVO[];
  presets: ModelPreset[];
  kernelDefault: KernelDefaultInfo | null;
  onRefresh: () => void;
  onSelectActiveModel?: (configId: string) => void;
  onToast: (msg: string) => void;
}

export const ModelsPanel: React.FC<ModelsPanelProps> = ({
  models,
  presets,
  kernelDefault,
  onRefresh,
  onSelectActiveModel,
  onToast,
}) => {
  const [editId, setEditId] = useState("");
  const [name, setName] = useState("");
  const [provider, setProvider] = useState("");
  const [protocol, setProtocol] = useState<"chat_completions" | "responses">("chat_completions");
  const [baseUrl, setBaseUrl] = useState("");
  const [apiKey, setApiKey] = useState("");
  const [modelId, setModelId] = useState("");
  const [effort, setEffort] = useState("");
  const [ctxNum, setCtxNum] = useState("128");
  const [ctxUnit, setCtxUnit] = useState<"K" | "M">("K");
  const [caps, setCaps] = useState<ModelCapabilities | null>(null);
  const [formMsg, setFormMsg] = useState<{ ok: boolean; text: string } | null>(null);
  const [testLogs, setTestLogs] = useState<Record<string, { ok?: boolean; text: string }>>({});
  const syncTimer = useRef<number | null>(null);

  const applyTokensToUnit = (tokens: number) => {
    const sp = splitCtxToUnit(tokens);
    setCtxNum(String(sp.num));
    setCtxUnit(sp.unit);
  };

  useEffect(() => {
    if (!caps && presets.length > 0) {
      setCaps(presets[0].capabilities);
      applyTokensToUnit(presets[0].context_window);
      setEffort(presets[0].reasoning_effort || "");
    }
  }, [caps, presets]);

  const scheduleCapSync = (m: string, p: string, u: string) => {
    if (syncTimer.current) window.clearTimeout(syncTimer.current);
    syncTimer.current = window.setTimeout(async () => {
      if (!m && !p && !u) return;
      try {
        const res = await api<{ capabilities: ModelCapabilities }>(
          `/api/models/capabilities?model=${encodeURIComponent(m)}&provider=${encodeURIComponent(
            p
          )}&base_url=${encodeURIComponent(u)}`
        );
        setCaps(res.capabilities);
        const allowed = new Set(res.capabilities.effort_options.map((o) => o.value));
        setEffort((cur) => (allowed.has(cur) ? cur : res.capabilities.default_effort || ""));
      } catch {}
    }, 240);
  };

  const applyPreset = (pr: ModelPreset) => {
    setEditId("");
    setName(`${pr.provider} (${pr.model})`);
    setProvider(pr.provider);
    setProtocol(pr.protocol);
    setBaseUrl(pr.base_url);
    setModelId(pr.model);
    setCaps(pr.capabilities);
    setEffort(pr.reasoning_effort || "");
    applyTokensToUnit(pr.context_window);
    setFormMsg(null);
  };

  const editItem = (m: ModelConfigVO) => {
    setEditId(m.config_id);
    setName(m.name);
    setProvider(m.provider);
    setProtocol(m.protocol);
    setBaseUrl(m.base_url);
    setModelId(m.model);
    setApiKey("");
    setCaps(m.capabilities);
    setEffort(m.reasoning_effort || "");
    applyTokensToUnit(m.context_window);
    setFormMsg(null);
  };

  const resetForm = () => {
    setEditId("");
    setName("");
    setProvider("");
    setProtocol("chat_completions");
    setBaseUrl("");
    setApiKey("");
    setModelId("");
    setEffort("");
    setCtxNum("128");
    setCtxUnit("K");
    setFormMsg(null);
  };

  const save = async () => {
    setFormMsg(null);
    const num = parseFloat(ctxNum);
    const ctxStr = Number.isFinite(num) && num > 0 ? `${num}${ctxUnit}` : "128K";
    const payload = {
      name: name.trim(),
      provider: provider.trim() || "自定义",
      protocol,
      base_url: baseUrl.trim(),
      api_key: apiKey,
      model: modelId.trim(),
      reasoning_effort: caps?.supports_effort === false ? null : effort || null,
      context_window: ctxStr,
    };
    try {
      if (editId) {
        await api(`/api/models/${editId}`, {
          method: "PUT",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        });
        setFormMsg({ ok: true, text: "模型配置已更新" });
        onToast("模型配置已更新");
      } else {
        await api("/api/models", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        });
        setFormMsg({ ok: true, text: "已新增模型配置" });
        onToast("已新增模型配置");
      }
      resetForm();
      onRefresh();
    } catch (e: any) {
      setFormMsg({ ok: false, text: e.message });
    }
  };

  const testConn = async (cid: string) => {
    setTestLogs((prev) => ({ ...prev, [cid]: { text: "正在发 1-token 探针..." } }));
    try {
      const res = await api<{ ok: boolean; detail: string }>(`/api/models/${cid}/test`, {
        method: "POST",
      });
      setTestLogs((prev) => ({ ...prev, [cid]: { ok: res.ok, text: res.detail } }));
    } catch (e: any) {
      setTestLogs((prev) => ({ ...prev, [cid]: { ok: false, text: e.message } }));
    }
  };

  return (
    <div className="quiet-scroll h-full bg-[var(--bg-app)] p-6">
      <div className="mx-auto max-w-[1060px] space-y-5">
        <div className="flex items-center justify-between">
          <div>
            <h2 className="m-0 text-[16px] font-semibold tracking-[-0.015em] text-[var(--ink)]">
              模型调配中心
            </h2>
            <p className="m-0 text-[12.5px] text-[var(--ink-muted)]">
              按厂商官方文档自动匹配思考强度与 K/M 上下文上限，API Key 仅服务端落库脱敏展示
            </p>
          </div>
          <button
            type="button"
            onClick={onRefresh}
            className="inline-flex h-8 items-center gap-1.5 rounded-lg border border-[var(--border-strong)] bg-[var(--bg-canvas)] px-3 text-[12px] text-[var(--ink)] hover:bg-[var(--bg-subtle)]"
          >
            <RefreshCw className="h-3.5 w-3.5" />
            <span>刷新</span>
          </button>
        </div>

        <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
          {/* Form Card */}
          <div className="rounded-2xl border border-[var(--border)] bg-[var(--bg-canvas)] p-5 shadow-[var(--shadow-card)]">
            <h3 className="m-0 mb-3 text-[14px] font-semibold text-[var(--ink)]">
              {editId ? `编辑配置：${name}` : "新增模型配置"}
            </h3>

            <div className="mb-3 flex flex-wrap gap-1.5">
              {presets.map((pr) => (
                <button
                  key={`${pr.provider}_${pr.model}`}
                  type="button"
                  onClick={() => applyPreset(pr)}
                  className="rounded-lg border border-[var(--border)] bg-[var(--bg-subtle)] px-2.5 py-1 text-[11.5px] font-medium text-[var(--ink-secondary)] hover:border-[var(--accent-border)] hover:bg-[var(--accent-soft)] hover:text-[var(--accent)]"
                >
                  {pr.provider}
                </button>
              ))}
            </div>

            <div className="space-y-3">
              <div className="grid grid-cols-2 gap-3">
                <div>
                  <label className="mb-1 block text-[11.5px] font-medium text-[var(--ink-secondary)]">
                    配置名称
                  </label>
                  <input
                    value={name}
                    onChange={(e) => setName(e.target.value)}
                    placeholder="MiniMax M4 主力"
                    className="h-9 w-full rounded-lg border border-[var(--border-strong)] bg-[var(--bg-canvas)] px-3 text-[13px]"
                  />
                </div>
                <div>
                  <label className="mb-1 block text-[11.5px] font-medium text-[var(--ink-secondary)]">
                    厂商标签
                  </label>
                  <input
                    value={provider}
                    onChange={(e) => {
                      setProvider(e.target.value);
                      scheduleCapSync(modelId, e.target.value, baseUrl);
                    }}
                    placeholder="MiniMax / DeepSeek / OpenAI"
                    className="h-9 w-full rounded-lg border border-[var(--border-strong)] bg-[var(--bg-canvas)] px-3 text-[13px]"
                  />
                </div>
              </div>

              <div className="grid grid-cols-2 gap-3">
                <div>
                  <label className="mb-1 block text-[11.5px] font-medium text-[var(--ink-secondary)]">
                    接口协议
                  </label>
                  <select
                    value={protocol}
                    onChange={(e) => setProtocol(e.target.value as any)}
                    className="h-9 w-full rounded-lg border border-[var(--border-strong)] bg-[var(--bg-canvas)] px-2.5 text-[13px]"
                  >
                    <option value="chat_completions">Chat Completions（国产推荐）</option>
                    <option value="responses">OpenAI Responses API</option>
                  </select>
                </div>
                <div>
                  <label className="mb-1 block text-[11.5px] font-medium text-[var(--ink-secondary)]">
                    模型标识 (Model ID)
                  </label>
                  <input
                    value={modelId}
                    onChange={(e) => {
                      setModelId(e.target.value);
                      scheduleCapSync(e.target.value, provider, baseUrl);
                    }}
                    placeholder="MiniMax-M4"
                    className="h-9 w-full rounded-lg border border-[var(--border-strong)] bg-[var(--bg-canvas)] px-3 font-mono-code text-[12.5px]"
                  />
                </div>
              </div>

              {caps &&
                caps.supported_protocols &&
                !caps.supported_protocols.includes(protocol) && (
                  <div className="flex items-center justify-between gap-2 rounded-lg border border-amber-300/60 bg-amber-500/10 px-3 py-2 text-[11.5px] text-amber-700 dark:text-amber-300">
                    <span>
                      当前模型家族官方仅支持 {caps.supported_protocols.join(" / ")}，选择 {protocol} 可能导致 404。
                    </span>
                    <button
                      type="button"
                      onClick={() =>
                        setProtocol(
                          (caps.recommended_protocol as "chat_completions" | "responses") ||
                            "chat_completions"
                        )
                      }
                      className="shrink-0 rounded-md border border-amber-400/60 bg-[var(--bg-canvas)] px-2 py-0.5 text-[11px] font-medium hover:bg-amber-500/15"
                    >
                      切回推荐协议
                    </button>
                  </div>
                )}

              <div>
                <label className="mb-1 block text-[11.5px] font-medium text-[var(--ink-secondary)]">
                  Base URL
                </label>
                <input
                  value={baseUrl}
                  onChange={(e) => {
                    setBaseUrl(e.target.value);
                    scheduleCapSync(modelId, provider, e.target.value);
                  }}
                  placeholder="https://api.minimax.cn/v1"
                  className="h-9 w-full rounded-lg border border-[var(--border-strong)] bg-[var(--bg-canvas)] px-3 font-mono-code text-[12.5px]"
                />
              </div>

              <div>
                <label className="mb-1 block text-[11.5px] font-medium text-[var(--ink-secondary)]">
                  API Key（编辑留空则沿用原 Key）
                </label>
                <input
                  type="password"
                  value={apiKey}
                  onChange={(e) => setApiKey(e.target.value)}
                  placeholder="sk-..."
                  className="h-9 w-full rounded-lg border border-[var(--border-strong)] bg-[var(--bg-canvas)] px-3 font-mono-code text-[12.5px]"
                />
              </div>

              <div className="grid grid-cols-2 gap-3">
                <div className="min-w-0">
                  <label className="mb-1 block text-[11.5px] font-medium text-[var(--ink-secondary)]">
                    思考强度（官方规格）
                  </label>
                  <select
                    value={effort}
                    disabled={caps?.supports_effort === false}
                    onChange={(e) => setEffort(e.target.value)}
                    className="h-9 w-full min-w-0 rounded-lg border border-[var(--border-strong)] bg-[var(--bg-canvas)] px-2.5 text-[12.5px] disabled:opacity-50"
                  >
                    {caps?.supports_effort === false ? (
                      <option value="">固定默认（官方不可调）</option>
                    ) : (
                      <>
                        <option value="">
                          官方默认 ({formatEffortShort(caps?.default_effort, caps)})
                        </option>
                        {(caps?.effort_options || []).map((o) => (
                          <option key={o.value} value={o.value}>
                            {o.label} · {o.desc}
                          </option>
                        ))}
                      </>
                    )}
                  </select>
                </div>

                <div className="min-w-0">
                  <label className="mb-1 block text-[11.5px] font-medium text-[var(--ink-secondary)]">
                    上下文窗口 (K / M)
                  </label>
                  <div className="flex min-w-0 gap-1.5">
                    <input
                      id="mCtxNum"
                      type="number"
                      step="any"
                      min={1}
                      value={ctxNum}
                      onChange={(e) => setCtxNum(e.target.value)}
                      className="h-9 min-w-0 flex-1 rounded-lg border border-[var(--border-strong)] bg-[var(--bg-canvas)] px-2.5 font-mono-code text-[13px]"
                    />
                    <select
                      id="mCtxUnit"
                      value={ctxUnit}
                      onChange={(e) => setCtxUnit(e.target.value as "K" | "M")}
                      className="h-9 w-14 shrink-0 rounded-lg border border-[var(--border-strong)] bg-[var(--bg-subtle)] px-2 text-[13px] font-medium"
                    >
                      <option value="K">K</option>
                      <option value="M">M</option>
                    </select>
                  </div>
                  <div className="mt-1.5 flex flex-wrap gap-1">
                    {(caps?.context_options || []).map((c) => (
                      <button
                        key={c.tokens}
                        type="button"
                        onClick={() => applyTokensToUnit(c.tokens)}
                        className="rounded border border-[var(--border)] bg-[var(--bg-subtle)] px-1.5 py-0.5 text-[11px] font-mono-code text-[var(--ink-secondary)] hover:border-[var(--accent-border)] hover:text-[var(--accent)]"
                      >
                        {c.label}
                      </button>
                    ))}
                  </div>
                </div>
              </div>

              {caps && (
                <div className="rounded-lg border border-[var(--border)] bg-[var(--bg-subtle)] px-3 py-2 text-[11.5px] leading-relaxed text-[var(--ink-secondary)]">
                  [{caps.family_label}] 上限 {caps.max_context_label} · {caps.doc_note}
                </div>
              )}

              <div className="flex items-center gap-2 pt-1">
                <button
                  type="button"
                  onClick={save}
                  className="h-9 rounded-lg bg-[var(--accent)] px-4 text-[13px] font-medium text-white hover:bg-[var(--accent-hover)]"
                >
                  保存配置
                </button>
                <button
                  type="button"
                  onClick={resetForm}
                  className="h-9 rounded-lg border border-[var(--border-strong)] bg-[var(--bg-canvas)] px-3.5 text-[13px] text-[var(--ink)] hover:bg-[var(--bg-subtle)]"
                >
                  清空
                </button>
                {formMsg && (
                  <span className={`text-[12px] ${formMsg.ok ? "text-[var(--ok)]" : "text-[var(--danger)]"}`}>
                    {formMsg.text}
                  </span>
                )}
              </div>
            </div>
          </div>

          {/* Saved List Card */}
          <div className="rounded-2xl border border-[var(--border)] bg-[var(--bg-canvas)] p-5 shadow-[var(--shadow-card)]">
            <h3 className="m-0 mb-2 text-[14px] font-semibold text-[var(--ink)]">
              已保存模型（{models.length}）
            </h3>
            {kernelDefault && (
              <div className="mb-3 rounded-xl border border-[var(--accent-border)] bg-[var(--accent-soft)] px-3 py-2 text-[12px] text-[var(--ink-secondary)]">
                内核 .env 默认底座：<strong className="font-semibold text-[var(--ink)]">{kernelDefault.model}</strong> · 上下文{" "}
                {kernelDefault.context_window_label} · Key: {kernelDefault.api_key_masked}
              </div>
            )}

            <div className="space-y-2.5">
              {models.length === 0 ? (
                <div className="rounded-xl border border-dashed border-[var(--border)] p-6 text-center text-[12.5px] text-[var(--ink-muted)]">
                  暂无自定义配置，可在左侧点厂商预设快速添加
                </div>
              ) : (
                models.map((m) => (
                  <div
                    key={m.config_id}
                    className={`rounded-xl border p-3.5 transition-colors ${
                      m.is_default
                        ? "border-[var(--accent-border)] bg-[var(--accent-soft)]"
                        : "border-[var(--border)] bg-[var(--bg-subtle)]"
                    }`}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="font-semibold text-[var(--ink)]">{m.name}</span>
                      <div className="flex items-center gap-1.5">
                        {m.is_default && (
                          <span className="rounded-full bg-[var(--accent)] px-2 py-0.5 text-[10.5px] font-medium text-white">
                            默认
                          </span>
                        )}
                        <span className="rounded-full border border-[var(--border)] bg-[var(--bg-canvas)] px-2 py-0.5 text-[10.5px] text-[var(--ink-secondary)]">
                          {m.provider}
                        </span>
                      </div>
                    </div>
                    <div className="mt-1 font-mono-code text-[11.5px] text-[var(--ink-secondary)]">
                      {m.model} · {m.protocol} · 上下文 {m.context_window_label || formatCtxKM(m.context_window)}
                      {m.reasoning_effort ? ` · 思考 ${formatEffortShort(m.reasoning_effort, m.capabilities)}` : ""}
                    </div>
                    <div className="mt-0.5 truncate font-mono-code text-[11px] text-[var(--ink-muted)]">
                      {m.base_url} · Key: {m.api_key_masked}
                    </div>
                    {m.protocol_warning && (
                      <div className="mt-1.5 rounded-md border border-amber-300/60 bg-amber-500/10 px-2 py-1 text-[11px] text-amber-700 dark:text-amber-300">
                        {m.protocol_warning}
                      </div>
                    )}
                    <div className="mt-2.5 flex flex-wrap gap-1.5">
                      {!m.is_default && (
                        <button
                          type="button"
                          onClick={async () => {
                            await api(`/api/models/${m.config_id}/default`, { method: "POST" });
                            onRefresh();
                            onSelectActiveModel?.(m.config_id);
                            onToast(`已将 ${m.name}（${m.model}）设为默认并切换生效`);
                          }}
                          className="inline-flex h-7 items-center gap-1 rounded-md bg-[var(--accent)] px-2.5 text-[11.5px] font-medium text-white hover:bg-[var(--accent-hover)]"
                        >
                          <Star className="h-3 w-3" /> 设为默认
                        </button>
                      )}
                      <button
                        type="button"
                        onClick={() => editItem(m)}
                        className="inline-flex h-7 items-center gap-1 rounded-md border border-[var(--border-strong)] bg-[var(--bg-canvas)] px-2.5 text-[11.5px] text-[var(--ink)] hover:bg-[var(--bg-hover)]"
                      >
                        <Edit3 className="h-3 w-3" /> 编辑
                      </button>
                      <button
                        type="button"
                        onClick={() => testConn(m.config_id)}
                        className="inline-flex h-7 items-center gap-1 rounded-md border border-[var(--border-strong)] bg-[var(--bg-canvas)] px-2.5 text-[11.5px] text-[var(--ink)] hover:bg-[var(--bg-hover)]"
                      >
                        <Zap className="h-3 w-3 text-[var(--accent-amber)]" /> 测试连通
                      </button>
                      <button
                        type="button"
                        onClick={async () => {
                          await api(`/api/models/${m.config_id}`, { method: "DELETE" });
                          onRefresh();
                          onToast("已删除模型配置");
                        }}
                        className="inline-flex h-7 items-center gap-1 rounded-md border border-red-200 bg-[var(--danger-soft)] px-2.5 text-[11.5px] text-[var(--danger)]"
                      >
                        <Trash2 className="h-3 w-3" /> 删除
                      </button>
                    </div>
                    {testLogs[m.config_id] && (
                      <div
                        className={`mt-2 text-[11.5px] ${
                          testLogs[m.config_id].ok === true
                            ? "text-[var(--ok)]"
                            : testLogs[m.config_id].ok === false
                            ? "text-[var(--danger)]"
                            : "text-[var(--ink-muted)]"
                        }`}
                      >
                        {testLogs[m.config_id].text}
                      </div>
                    )}
                  </div>
                ))
              )}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};

/* ===================== 2. Local .agents/skills Explorer ===================== */
export const SkillsPanel: React.FC<{ onUseSkill: (name: string) => void }> = ({ onUseSkill }) => {
  const [q, setQ] = useState("");
  const [skills, setSkills] = useState<SkillMeta[]>([]);
  const [selected, setSelected] = useState<{ name: string; skill_md_path: string; content: string } | null>(null);

  const load = async (query: string) => {
    try {
      const res = await api<{ skills: SkillMeta[] }>(`/api/skills?q=${encodeURIComponent(query)}`);
      setSkills(res.skills || []);
    } catch {}
  };

  useEffect(() => {
    load(q);
  }, [q]);

  const preview = async (name: string) => {
    try {
      const res = await api<{ skill: { name: string; skill_md_path: string; content: string } }>(
        `/api/skills/${encodeURIComponent(name)}`
      );
      setSelected(res.skill);
    } catch {}
  };

  return (
    <div className="flex h-full min-h-0 flex-col bg-[var(--bg-app)] p-5">
      <div className="mb-3 flex items-center justify-between gap-3">
        <div>
          <h2 className="m-0 text-[15.5px] font-semibold text-[var(--ink)]">
            本地技能库（已零拷贝挂载 {skills.length} 项）
          </h2>
          <p className="m-0 text-[12px] text-[var(--ink-muted)]">
            只读导入本机 ~/.agents/skills，对话中输入 /skill 即可随时调用
          </p>
        </div>
        <div className="flex items-center gap-2 rounded-lg border border-[var(--border-strong)] bg-[var(--bg-canvas)] px-3 py-1.5">
          <Search className="h-3.5 w-3.5 text-[var(--ink-muted)]" />
          <input
            value={q}
            onChange={(e) => setQ(e.target.value)}
            placeholder="搜索技能名或简介..."
            className="w-52 border-none bg-transparent text-[12.5px] text-[var(--ink)] outline-none"
          />
        </div>
      </div>

      <div className="grid min-h-0 flex-1 grid-cols-1 gap-4 lg:grid-cols-[340px_minmax(0,1fr)]">
        <div className="quiet-scroll rounded-2xl border border-[var(--border)] bg-[var(--bg-canvas)] p-2">
          {skills.map((s) => (
            <button
              key={s.name}
              type="button"
              onClick={() => preview(s.name)}
              className={`mb-1 block w-full rounded-xl px-3 py-2 text-left transition-colors ${
                selected?.name === s.name
                  ? "bg-[var(--accent-soft)] text-[var(--accent)]"
                  : "hover:bg-[var(--bg-subtle)]"
              }`}
            >
              <div className="flex items-center justify-between gap-2">
                <span className="truncate font-mono-code text-[12.5px] font-semibold">{s.name}</span>
                <span className="shrink-0 rounded bg-[var(--bg-subtle)] px-1.5 py-0.5 text-[10px] text-[var(--ink-muted)]">
                  {s.source_root}
                </span>
              </div>
              <div className="mt-0.5 truncate text-[11.5px] text-[var(--ink-muted)]">{s.description}</div>
            </button>
          ))}
        </div>

        <div className="flex min-h-0 flex-col rounded-2xl border border-[var(--border)] bg-[var(--bg-canvas)] p-4">
          <div className="mb-3 flex items-center justify-between gap-2 border-b border-[var(--border)] pb-2.5">
            <div className="min-w-0">
              <div className="truncate text-[14px] font-semibold text-[var(--ink)]">
                {selected ? selected.name : "点击左侧任意技能查看 SKILL.md"}
              </div>
              {selected && (
                <div className="truncate font-mono-code text-[11px] text-[var(--ink-muted)]">
                  {selected.skill_md_path}
                </div>
              )}
            </div>
            {selected && (
              <button
                type="button"
                onClick={() => onUseSkill(selected.name)}
                className="inline-flex h-8 shrink-0 items-center gap-1.5 rounded-lg bg-[var(--accent)] px-3 text-[12px] font-medium text-white hover:bg-[var(--accent-hover)]"
              >
                <Blocks strokeWidth={1.65} className="h-3.5 w-3.5" />
                <span>在对话中启用</span>
              </button>
            )}
          </div>
          <pre className="quiet-scroll m-0 flex-1 overflow-auto whitespace-pre-wrap break-words rounded-xl border border-[var(--border)] bg-[var(--bg-subtle)] p-4 font-mono-code text-[12px] leading-relaxed text-[var(--ink)]">
            {selected
              ? selected.content
              : "选择左侧任意本地技能可预览完整提示词与流程（严格只读，绝不改动原文件）。"}
          </pre>
        </div>
      </div>
    </div>
  );
};

/* ===================== 3. External Agent Plugins Hub ===================== */
export const PluginsPanel: React.FC<{
  plugins: ExternalPluginItem[];
  onRefresh: () => void;
  onUsePlugin: (pid: string) => void;
  onToast: (msg: string) => void;
}> = ({ plugins, onRefresh, onUsePlugin, onToast }) => {
  const [plId, setPlId] = useState("");
  const [plName, setPlName] = useState("");
  const [plKind, setPlKind] = useState<"cli" | "http_openai" | "mcp_bridge">("cli");
  const [plExe, setPlExe] = useState("");
  const [plArgs, setPlArgs] = useState("");
  const [plBaseUrl, setPlBaseUrl] = useState("");
  const [plModel, setPlModel] = useState("");
  const [plApiKey, setPlApiKey] = useState("");
  const [plApiEnv, setPlApiEnv] = useState("");
  const [plDesc, setPlDesc] = useState("");

  const [invId, setInvId] = useState("");
  const [invPrompt, setInvPrompt] = useState("");
  const [invOut, setInvOut] = useState("等待调用...");
  const [invBusy, setInvBusy] = useState(false);

  useEffect(() => {
    if (!invId && plugins.length) setInvId(plugins[0].plugin_id);
  }, [invId, plugins]);

  const fillForm = (p: ExternalPluginItem) => {
    setPlId(p.plugin_id);
    setPlName(p.display_name);
    setPlKind(p.kind);
    setPlExe(p.executable || "");
    setPlArgs((p.args_template || []).join(" "));
    setPlBaseUrl(p.base_url || "");
    setPlModel(p.model || "");
    setPlApiKey("");
    setPlApiEnv(p.api_key_env || "");
    setPlDesc(p.description || "");
  };

  const savePlugin = async () => {
    try {
      await api("/api/plugins", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          plugin_id: plId.trim(),
          display_name: plName.trim(),
          kind: plKind,
          executable: plExe.trim(),
          args_template: plArgs.trim() ? plArgs.trim().split(/\s+/) : [],
          base_url: plBaseUrl.trim(),
          model: plModel.trim(),
          api_key: plApiKey,
          api_key_env: plApiEnv.trim(),
          description: plDesc.trim(),
          enabled: true,
        }),
      });
      onToast("插件配置已保存");
      onRefresh();
    } catch (e: any) {
      onToast(`保存失败：${e.message}`);
    }
  };

  const runInvoke = async () => {
    if (!invId || !invPrompt.trim()) return;
    setInvBusy(true);
    setInvOut(`正在调用 ${invId}...`);
    try {
      const res = await api<{ result: any }>(`/api/plugins/${encodeURIComponent(invId)}/invoke`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ prompt: invPrompt.trim() }),
      });
      const r = res.result || {};
      setInvOut(
        r.ok
          ? `[OK, ${r.duration_sec}s]\n${r.output}`
          : `[FAIL, ${r.duration_sec}s]\n${r.error}\n${r.stderr || ""}`
      );
    } catch (e: any) {
      setInvOut(e.message);
    } finally {
      setInvBusy(false);
    }
  };

  return (
    <div className="quiet-scroll h-full bg-[var(--bg-app)] p-6">
      <div className="mx-auto max-w-[1060px] space-y-5">
        <div className="flex items-center justify-between">
          <div>
            <h2 className="m-0 text-[16px] font-semibold text-[var(--ink)]">外接 Agent 插件中心</h2>
            <p className="m-0 text-[12.5px] text-[var(--ink-muted)]">
              统一挂载 Codex / Qoder / 豆包工作 / Antigravity / DSH / Claude 与自定义工具
            </p>
          </div>
          <button
            type="button"
            onClick={onRefresh}
            className="inline-flex h-8 items-center gap-1.5 rounded-lg border border-[var(--border-strong)] bg-[var(--bg-canvas)] px-3 text-[12px] text-[var(--ink)] hover:bg-[var(--bg-subtle)]"
          >
            <RefreshCw className="h-3.5 w-3.5" /> 重新探测
          </button>
        </div>

        <div className="grid grid-cols-1 gap-3.5 md:grid-cols-2 lg:grid-cols-3">
          {plugins.map((p) => (
            <div
              key={p.plugin_id}
              className="flex flex-col justify-between rounded-2xl border border-[var(--border)] bg-[var(--bg-canvas)] p-4 shadow-[var(--shadow-card)]"
            >
              <div>
                <div className="mb-1.5 flex items-center justify-between gap-2">
                  <span className="font-semibold text-[var(--ink)]">
                    {p.display_name}{" "}
                    <span className="font-mono-code text-[11.5px] font-normal text-[var(--ink-muted)]">
                      ({p.plugin_id})
                    </span>
                  </span>
                  <span
                    className={`rounded-full px-2 py-0.5 text-[10.5px] font-medium ${
                      p.available
                        ? "bg-[var(--ok-soft)] text-[var(--ok)]"
                        : "bg-[var(--accent-soft)] text-[var(--accent)]"
                    }`}
                  >
                    {p.available ? "已就绪" : "待配置"}
                  </span>
                </div>
                <p className="m-0 mb-2 text-[12px] text-[var(--ink-secondary)]">{p.description}</p>
                <div className="truncate font-mono-code text-[11px] text-[var(--ink-muted)]">
                  {p.kind} · {p.status_note}
                </div>
              </div>
              <div className="mt-3 flex gap-1.5">
                <button
                  type="button"
                  onClick={() => fillForm(p)}
                  className="h-7 rounded-md border border-[var(--border-strong)] bg-[var(--bg-canvas)] px-2.5 text-[11.5px] hover:bg-[var(--bg-subtle)]"
                >
                  配置
                </button>
                <button
                  type="button"
                  onClick={() => onUsePlugin(p.plugin_id)}
                  className="h-7 rounded-md bg-[var(--accent)] px-2.5 text-[11.5px] font-medium text-white hover:bg-[var(--accent-hover)]"
                >
                  对话用 /plugin
                </button>
                <button
                  type="button"
                  onClick={async () => {
                    await api(`/api/plugins/${encodeURIComponent(p.plugin_id)}`, { method: "DELETE" });
                    onRefresh();
                    onToast("已移除插件");
                  }}
                  className="h-7 rounded-md border border-red-200 bg-[var(--danger-soft)] px-2 text-[11.5px] text-[var(--danger)]"
                >
                  删除
                </button>
              </div>
            </div>
          ))}
        </div>

        <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
          <div className="rounded-2xl border border-[var(--border)] bg-[var(--bg-canvas)] p-5 shadow-[var(--shadow-card)] space-y-3">
            <h3 className="m-0 flex items-center gap-2 text-[14px] font-semibold">
              <Plug className="h-4 w-4 text-[var(--accent)]" /> 新增 / 编辑插件
            </h3>
            <div className="grid grid-cols-2 gap-3">
              <input
                value={plId}
                onChange={(e) => setPlId(e.target.value)}
                placeholder="插件 ID (英文)"
                className="h-9 rounded-lg border border-[var(--border-strong)] px-3 text-[12.5px] font-mono-code"
              />
              <input
                value={plName}
                onChange={(e) => setPlName(e.target.value)}
                placeholder="展示名称"
                className="h-9 rounded-lg border border-[var(--border-strong)] px-3 text-[12.5px]"
              />
            </div>
            <div className="grid grid-cols-2 gap-3">
              <select
                value={plKind}
                onChange={(e) => setPlKind(e.target.value as any)}
                className="h-9 rounded-lg border border-[var(--border-strong)] px-2.5 text-[12.5px]"
              >
                <option value="cli">CLI 命令行工具</option>
                <option value="http_openai">HTTP OpenAI 兼容接口</option>
                <option value="mcp_bridge">MCP 桥接</option>
              </select>
              <input
                value={plExe}
                onChange={(e) => setPlExe(e.target.value)}
                placeholder="CLI 命令路径"
                className="h-9 rounded-lg border border-[var(--border-strong)] px-3 text-[12.5px] font-mono-code"
              />
            </div>
            <input
              value={plArgs}
              onChange={(e) => setPlArgs(e.target.value)}
              placeholder="CLI 参数模板，例如 -p {prompt}"
              className="h-9 w-full rounded-lg border border-[var(--border-strong)] px-3 text-[12.5px] font-mono-code"
            />
            <div className="grid grid-cols-2 gap-3">
              <input
                value={plBaseUrl}
                onChange={(e) => setPlBaseUrl(e.target.value)}
                placeholder="HTTP Base URL"
                className="h-9 rounded-lg border border-[var(--border-strong)] px-3 text-[12.5px] font-mono-code"
              />
              <input
                value={plModel}
                onChange={(e) => setPlModel(e.target.value)}
                placeholder="HTTP Model ID"
                className="h-9 rounded-lg border border-[var(--border-strong)] px-3 text-[12.5px] font-mono-code"
              />
            </div>
            <div className="grid grid-cols-2 gap-3">
              <input
                type="password"
                value={plApiKey}
                onChange={(e) => setPlApiKey(e.target.value)}
                placeholder="API Key (可选)"
                className="h-9 rounded-lg border border-[var(--border-strong)] px-3 text-[12.5px]"
              />
              <input
                value={plApiEnv}
                onChange={(e) => setPlApiEnv(e.target.value)}
                placeholder="或环境变量名"
                className="h-9 rounded-lg border border-[var(--border-strong)] px-3 text-[12.5px] font-mono-code"
              />
            </div>
            <input
              value={plDesc}
              onChange={(e) => setPlDesc(e.target.value)}
              placeholder="插件能力描述"
              className="h-9 w-full rounded-lg border border-[var(--border-strong)] px-3 text-[12.5px]"
            />
            <button
              type="button"
              onClick={savePlugin}
              className="h-9 rounded-lg bg-[var(--accent)] px-4 text-[13px] font-medium text-white hover:bg-[var(--accent-hover)]"
            >
              保存插件配置
            </button>
          </div>

          <div className="rounded-2xl border border-[var(--border)] bg-[var(--bg-canvas)] p-5 shadow-[var(--shadow-card)] space-y-3">
            <h3 className="m-0 flex items-center gap-2 text-[14px] font-semibold">
              <Play className="h-4 w-4 text-[var(--accent)]" /> 直接测试调用外接插件
            </h3>
            <select
              value={invId}
              onChange={(e) => setInvId(e.target.value)}
              className="h-9 w-full rounded-lg border border-[var(--border-strong)] px-3 text-[12.5px]"
            >
              {plugins.map((p) => (
                <option key={p.plugin_id} value={p.plugin_id}>
                  {p.display_name} ({p.available ? "就绪" : "待配置"})
                </option>
              ))}
            </select>
            <textarea
              rows={3}
              value={invPrompt}
              onChange={(e) => setInvPrompt(e.target.value)}
              placeholder="输入要委派给该外接 Agent 的任务指令..."
              className="w-full rounded-lg border border-[var(--border-strong)] p-3 text-[12.5px]"
            />
            <button
              type="button"
              disabled={invBusy || !invPrompt.trim()}
              onClick={runInvoke}
              className="h-9 rounded-lg bg-[var(--accent)] px-4 text-[13px] font-medium text-white hover:bg-[var(--accent-hover)] disabled:opacity-45"
            >
              {invBusy ? "调用中..." : "在当前项目目录调用"}
            </button>
            <pre className="quiet-scroll m-0 max-h-[200px] overflow-auto whitespace-pre-wrap rounded-xl border border-[var(--border)] bg-[var(--bg-subtle)] p-3 font-mono-code text-[12px] text-[var(--ink)]">
              {invOut}
            </pre>
          </div>
        </div>
      </div>
    </div>
  );
};
