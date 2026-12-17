import React, { useRef } from "react";
import {
  Blocks,
  Check,
  Cpu,
  Database,
  ImagePlus,
  Monitor,
  Moon,
  Palette,
  Plug,
  RotateCcw,
  Shield,
  SlidersHorizontal,
  Sun,
  Trash2,
  Type,
} from "lucide-react";
import { ModelsPanel, PluginsPanel, SkillsPanel } from "@/components/PanelsConfig";
import { SystemPanel } from "@/components/PanelsResearch";
import {
  ACCENT_PRESETS,
  BG_PRESETS,
  DEFAULT_APPEARANCE,
  type AppearanceSettings,
  type FontFamilyId,
  type LineHeightId,
  type ThemeMode,
} from "@/lib/appearance";
import type {
  ExecutionMode,
  ExternalPluginItem,
  KernelDefaultInfo,
  ModelConfigVO,
  ModelPreset,
  PermissionMode,
  SettingsSectionId,
  TargetAgentOption,
} from "@/types";

interface SettingsNavGroup {
  groupLabel: string;
  items: Array<{
    id: SettingsSectionId;
    label: string;
    shortDesc: string;
    icon: React.FC<{ className?: string; strokeWidth?: number }>;
  }>;
}

export const SETTINGS_NAV_GROUPS: SettingsNavGroup[] = [
  {
    groupLabel: "界面与偏好",
    items: [
      { id: "appearance", label: "外观与显示", shortDesc: "主题、背景、字号与排版", icon: Palette },
      { id: "preferences", label: "权限与偏好", shortDesc: "全局权限、默认模式与快捷键", icon: SlidersHorizontal },
    ],
  },
  {
    groupLabel: "模型与扩展",
    items: [
      { id: "models", label: "模型调配", shortDesc: "厂商 API、思考强度与上下文", icon: Cpu },
      { id: "skills", label: "本地技能", shortDesc: "170+ 本地科研技能规范", icon: Blocks },
      { id: "plugins", label: "外接插件", shortDesc: "Codex / Claude / DSH 协同", icon: Plug },
    ],
  },
  {
    groupLabel: "数据与系统",
    items: [
      { id: "system", label: "记忆·MCP·基准", shortDesc: "长期记忆、外部 MCP 与网关", icon: Database },
    ],
  },
];

const PERMISSION_OPTIONS: Array<{
  mode: PermissionMode;
  label: string;
  desc: string;
}> = [
  { mode: "request_review", label: "逐条审批", desc: "所有写文件与终端命令均先弹窗确认" },
  { mode: "default", label: "默认保护", desc: "只读自动放行，写操作、重算力与删库需审批" },
  { mode: "auto", label: "智能放行", desc: "常规编码、仿真与编译自动放行，仅拦截删除与极端高危" },
  { mode: "turbo", label: "极速无阻", desc: "仅保留不可逆系统破坏黑名单，其余全速执行" },
];

const SUBAGENT_DEFAULT_OPTIONS: Array<{ id: TargetAgentOption; label: string }> = [
  { id: "auto", label: "自动调度（Coordinator）" },
  { id: "Formulator", label: "Formulator · 理论建模" },
  { id: "Solver", label: "Solver · 数值求解" },
  { id: "Debugger", label: "Debugger · 物理排障" },
  { id: "Analyst", label: "Analyst · 数据分析" },
  { id: "Illustrator", label: "Illustrator · 学术绘图" },
  { id: "PaperWriter", label: "PaperWriter · 论文排版" },
  { id: "Reviewer", label: "Reviewer · 学术审查" },
];

export interface SettingsCenterProps {
  section: SettingsSectionId;
  onSelectSection: (sec: SettingsSectionId) => void;
  // Appearance
  appearance: AppearanceSettings;
  isDarkResolved: boolean;
  onChangeAppearance: (patch: Partial<AppearanceSettings>) => void;
  onResetAppearance: () => void;
  // Preferences & Global Permissions
  defaultPermissionMode: PermissionMode;
  onSetGlobalDefaultPermission: (mode: PermissionMode) => Promise<void> | void;
  hideProcess: boolean;
  onToggleHideProcess: () => void;
  runMode: "chat" | "solve";
  onChangeRunMode: (m: "chat" | "solve") => void;
  executionMode: ExecutionMode;
  onChangeExecutionMode: (m: ExecutionMode) => void;
  targetAgent: TargetAgentOption;
  onChangeTargetAgent: (ag: TargetAgentOption) => void;
  // Existing config panels
  models: ModelConfigVO[];
  modelPresets: ModelPreset[];
  kernelDefault: KernelDefaultInfo | null;
  onRefreshModels: () => void;
  onSelectActiveModel: (cid: string) => void;
  plugins: ExternalPluginItem[];
  onRefreshPlugins: () => void;
  onUseSkill: (name: string) => void;
  onUsePlugin: (pid: string) => void;
  dashboard: any;
  onRefreshDashboard: () => void;
  onToast: (msg: string) => void;
}

/** 将本地上传的背景图片在客户端柔和压缩为 DataURL，避免撑爆 localStorage 配额 */
async function compressImageToDataUrl(file: File, maxDim = 1600): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onerror = () => reject(new Error("读取图片失败"));
    reader.onload = () => {
      const img = new Image();
      img.onerror = () => reject(new Error("无效的图片文件"));
      img.onload = () => {
        const scale = Math.min(1, maxDim / Math.max(img.width, img.height, 1));
        const w = Math.max(1, Math.round(img.width * scale));
        const h = Math.max(1, Math.round(img.height * scale));
        const canvas = document.createElement("canvas");
        canvas.width = w;
        canvas.height = h;
        const ctx = canvas.getContext("2d");
        if (!ctx) {
          resolve(String(reader.result || ""));
          return;
        }
        ctx.drawImage(img, 0, 0, w, h);
        resolve(canvas.toDataURL("image/jpeg", 0.82));
      };
      img.src = String(reader.result || "");
    };
    reader.readAsDataURL(file);
  });
}

export const SettingsCenter: React.FC<SettingsCenterProps> = ({
  section,
  onSelectSection,
  appearance,
  isDarkResolved,
  onChangeAppearance,
  onResetAppearance,
  defaultPermissionMode,
  onSetGlobalDefaultPermission,
  hideProcess,
  onToggleHideProcess,
  runMode,
  onChangeRunMode,
  executionMode,
  onChangeExecutionMode,
  targetAgent,
  onChangeTargetAgent,
  models,
  modelPresets,
  kernelDefault,
  onRefreshModels,
  onSelectActiveModel,
  plugins,
  onRefreshPlugins,
  onUseSkill,
  onUsePlugin,
  dashboard,
  onRefreshDashboard,
  onToast,
}) => {
  const bgFileInputRef = useRef<HTMLInputElement>(null);

  const handleUploadCustomBg = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    e.target.value = "";
    if (!file) return;
    if (!file.type.startsWith("image/")) {
      onToast("请选择 PNG / JPG / WebP 图片作为背景");
      return;
    }
    try {
      const dataUrl = await compressImageToDataUrl(file);
      onChangeAppearance({ bgPreset: "custom", customBgUrl: dataUrl });
      onToast("已应用自定义背景图");
    } catch (err: any) {
      onToast(`加载背景失败：${err?.message || "未知错误"}`);
    }
  };

  const allItems = SETTINGS_NAV_GROUPS.flatMap((g) => g.items);

  return (
    <div id="settingsCenter" className="@container/settings h-full w-full overflow-hidden">
      <div className="flex h-full w-full flex-col overflow-hidden @min-[700px]/settings:flex-row">
        {/* Narrow Top Horizontal Tabs (< 700px container width) */}
        <div className="flex shrink-0 items-center gap-1 overflow-x-auto border-b border-[var(--border)] bg-[var(--bg-rail)] px-3 py-2 @min-[700px]/settings:hidden">
          {allItems.map((it) => {
            const Icon = it.icon;
            const active = section === it.id;
            return (
              <button
                key={it.id}
                type="button"
                onClick={() => onSelectSection(it.id)}
                className={`btn-press inline-flex h-8 shrink-0 items-center gap-1.5 whitespace-nowrap rounded-lg px-2.5 text-[12px] font-medium transition-colors ${
                  active
                    ? "bg-[var(--bg-canvas)] text-[var(--accent)] ring-1 ring-[var(--border-strong)]"
                    : "text-[var(--ink-secondary)] hover:bg-[var(--bg-hover)] hover:text-[var(--ink)]"
                }`}
              >
                <Icon strokeWidth={1.65} className="h-3.5 w-3.5 shrink-0" />
                <span>{it.label}</span>
              </button>
            );
          })}
        </div>

        {/* Main Content Canvas (Top-aligned, full height, left/main stage) */}
        <div className="h-full min-h-0 min-w-0 flex-1 overflow-hidden">
          {section === "appearance" && (
            <div className="quiet-scroll h-full overflow-y-auto bg-[var(--bg-app)] px-6 py-6">
            <div className="mx-auto max-w-[820px] space-y-6">
              {/* Header + Reset */}
              <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--border)] pb-4">
                <div>
                  <h3 className="text-[16px] font-semibold text-[var(--ink)]">外观与显示</h3>
                  <p className="mt-0.5 text-[12.5px] text-[var(--ink-muted)]">
                    自定义界面明暗主题、科研画布背景、强调色、字体大小与排版行距，修改即时生效并自动保存。
                  </p>
                </div>
                <button
                  type="button"
                  onClick={onResetAppearance}
                  className="btn-press inline-flex h-8 shrink-0 items-center gap-1.5 whitespace-nowrap rounded-lg border border-[var(--border-strong)] bg-[var(--bg-canvas)] px-3 text-[12px] font-medium text-[var(--ink-secondary)] hover:bg-[var(--bg-subtle)] hover:text-[var(--ink)]"
                >
                  <RotateCcw strokeWidth={1.65} className="h-3.5 w-3.5" />
                  <span>恢复默认外观</span>
                </button>
              </div>

              {/* Live Typography & Theme Preview Card */}
              <section className="surface-card rounded-xl p-4">
                <div className="mb-2.5 flex items-center justify-between">
                  <span className="text-[12px] font-medium text-[var(--ink-muted)]">实时效果预览</span>
                  <span className="font-mono-code text-[11px] text-[var(--ink-muted)]">
                    正文 {appearance.fontSize}px · 代码 {appearance.codeFontSize}px
                  </span>
                </div>
                <div className="space-y-2.5 rounded-lg border border-[var(--border)] bg-[var(--bg-rail)]/60 p-3.5">
                  <div className="flex justify-end">
                    <div
                      className="user-bubble max-w-[80%] rounded-xl px-3.5 py-2 text-[var(--ink)]"
                      style={{ fontSize: "var(--font-size-prose, 14px)" }}
                    >
                      请用 SymPy 推导 1D LQR 的伴随方程并核验 Riccati 边界条件。
                    </div>
                  </div>
                  <div className="dynopt-prose rounded-xl border border-[var(--border)] bg-[var(--bg-canvas)] p-3.5">
                    <p>
                      基于全局极小化约定，哈密顿量定义为 <code>H(x, λ, u) = L(x, u) + λᵀf(x, u)</code>，协态满足
                      <code>dλ/dt = -∂H/∂x</code>。当前字体大小、行距与强调色均已实时应用到科研对话正文。
                    </p>
                    <div className="mt-2 flex flex-wrap items-center gap-2">
                      <span className="btn-primary inline-flex h-7 items-center rounded-md px-2.5 text-[12px] font-medium">
                        主按钮强调色
                      </span>
                      <span className="inline-flex h-7 items-center rounded-md border border-[var(--accent-border)] bg-[var(--accent-soft)] px-2.5 text-[12px] font-medium text-[var(--accent)]">
                        激活徽章样式
                      </span>
                    </div>
                  </div>
                </div>
              </section>

              {/* Module 1: Theme Mode & Accent */}
              <section className="surface-card rounded-xl p-5 space-y-5">
                <div>
                  <div className="mb-2.5 flex items-center gap-2">
                    <Sun strokeWidth={1.65} className="h-4 w-4 text-[var(--accent)]" />
                    <h4 className="text-[13.5px] font-semibold text-[var(--ink)]">主题模式</h4>
                  </div>
                  <div className="grid grid-cols-3 gap-2.5">
                    {(
                      [
                        { id: "light", label: "浅色模式", desc: "高亮清晰画纸", icon: Sun },
                        { id: "dark", label: "深色模式", desc: "柔和护眼石墨", icon: Moon },
                        { id: "system", label: "跟随系统", desc: "随操作系统切换", icon: Monitor },
                      ] as Array<{ id: ThemeMode; label: string; desc: string; icon: React.FC<{ className?: string; strokeWidth?: number }> }>
                    ).map((opt) => {
                      const Icon = opt.icon;
                      const active = appearance.themeMode === opt.id;
                      return (
                        <button
                          key={opt.id}
                          type="button"
                          onClick={() => onChangeAppearance({ themeMode: opt.id })}
                          className={`btn-press flex items-center gap-2.5 rounded-xl border px-3 py-2.5 text-left transition-colors ${
                            active
                              ? "border-[var(--accent)] bg-[var(--accent-soft)] text-[var(--accent)]"
                              : "border-[var(--border-strong)] bg-[var(--bg-canvas)] text-[var(--ink)] hover:bg-[var(--bg-subtle)]"
                          }`}
                        >
                          <Icon strokeWidth={1.65} className="h-4 w-4 shrink-0" />
                          <span className="min-w-0">
                            <span className="block truncate text-[12.5px] font-medium">{opt.label}</span>
                            <span className="block truncate text-[11px] text-[var(--ink-muted)]">{opt.desc}</span>
                          </span>
                        </button>
                      );
                    })}
                  </div>
                </div>

                <div className="border-t border-[var(--border)] pt-4">
                  <div className="mb-2.5 flex items-center gap-2">
                    <Palette strokeWidth={1.65} className="h-4 w-4 text-[var(--accent)]" />
                    <h4 className="text-[13.5px] font-semibold text-[var(--ink)]">主题强调色</h4>
                  </div>
                  <div className="flex flex-wrap items-center gap-2">
                    {ACCENT_PRESETS.map((ac) => {
                      const active = appearance.accentPreset === ac.id;
                      const swatch = isDarkResolved ? ac.dark.main : ac.light.main;
                      return (
                        <button
                          key={ac.id}
                          type="button"
                          onClick={() => onChangeAppearance({ accentPreset: ac.id })}
                          className={`btn-press inline-flex items-center gap-2 rounded-lg border px-3 py-1.5 text-[12.5px] font-medium transition-colors ${
                            active
                              ? "border-[var(--accent)] bg-[var(--accent-soft)] text-[var(--accent)]"
                              : "border-[var(--border-strong)] bg-[var(--bg-canvas)] text-[var(--ink-secondary)] hover:bg-[var(--bg-subtle)] hover:text-[var(--ink)]"
                          }`}
                        >
                          <span
                            className="inline-flex h-4 w-4 items-center justify-center rounded-full text-white"
                            style={{ backgroundColor: swatch }}
                          >
                            {active && <Check strokeWidth={2.5} className="h-2.5 w-2.5" />}
                          </span>
                          <span>{ac.label}</span>
                        </button>
                      );
                    })}
                  </div>
                </div>
              </section>

              {/* Module 2: Background & Canvas Style */}
              <section className="surface-card rounded-xl p-5 space-y-4">
                <div className="flex items-center gap-2">
                  <ImagePlus strokeWidth={1.65} className="h-4 w-4 text-[var(--accent)]" />
                  <h4 className="text-[13.5px] font-semibold text-[var(--ink)]">工作台背景风格</h4>
                </div>
                <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-3">
                  {BG_PRESETS.map((preset) => {
                    const active = appearance.bgPreset === preset.id;
                    const bgStyle = isDarkResolved ? preset.darkSwatch : preset.lightSwatch;
                    return (
                      <button
                        key={preset.id}
                        type="button"
                        onClick={() => onChangeAppearance({ bgPreset: preset.id })}
                        className={`btn-press flex flex-col overflow-hidden rounded-xl border text-left transition-colors ${
                          active
                            ? "border-[var(--accent)] ring-1 ring-[var(--accent-border)]"
                            : "border-[var(--border-strong)] hover:border-[var(--ink-muted)]"
                        }`}
                      >
                        <div
                          className="relative h-12 w-full border-b border-[var(--border)]"
                          style={{
                            background: bgStyle,
                            backgroundSize: preset.id === "dot_grid" ? "12px 12px" : "cover",
                          }}
                        >
                          {active && (
                            <span className="absolute right-2 top-2 inline-flex h-5 w-5 items-center justify-center rounded-full bg-[var(--accent)] text-white">
                              <Check strokeWidth={2.4} className="h-3 w-3" />
                            </span>
                          )}
                        </div>
                        <div className="bg-[var(--bg-canvas)] px-2.5 py-2">
                          <div className="truncate text-[12.5px] font-medium text-[var(--ink)]">
                            {preset.label}
                          </div>
                          <div className="truncate text-[11px] text-[var(--ink-muted)]">{preset.desc}</div>
                        </div>
                      </button>
                    );
                  })}
                </div>

                {appearance.bgPreset === "custom" && (
                  <div className="space-y-3 rounded-xl border border-[var(--border-strong)] bg-[var(--bg-rail)] p-3.5">
                    <div className="flex flex-wrap items-center gap-2">
                      <input
                        ref={bgFileInputRef}
                        type="file"
                        accept="image/*"
                        onChange={handleUploadCustomBg}
                        className="hidden"
                      />
                      <button
                        type="button"
                        onClick={() => bgFileInputRef.current?.click()}
                        className="btn-primary inline-flex h-8 items-center gap-1.5 rounded-lg px-3 text-[12px] font-medium"
                      >
                        <ImagePlus strokeWidth={1.65} className="h-3.5 w-3.5" />
                        <span>上传本地背景图</span>
                      </button>
                      <input
                        type="text"
                        value={appearance.customBgUrl.startsWith("data:") ? "" : appearance.customBgUrl}
                        onChange={(e) => onChangeAppearance({ customBgUrl: e.target.value })}
                        placeholder="或粘贴图片 URL（https://...）"
                        className="h-8 min-w-[200px] flex-1 rounded-lg border border-[var(--border-strong)] bg-[var(--bg-canvas)] px-2.5 text-[12px] text-[var(--ink)] outline-none focus:border-[var(--accent)]"
                      />
                      {appearance.customBgUrl && (
                        <button
                          type="button"
                          onClick={() => onChangeAppearance({ customBgUrl: "", bgPreset: "default" })}
                          className="btn-press inline-flex h-8 items-center gap-1 rounded-lg border border-[var(--border-strong)] bg-[var(--bg-canvas)] px-2.5 text-[12px] text-[var(--danger)] hover:bg-[var(--danger-soft)]"
                        >
                          <Trash2 strokeWidth={1.65} className="h-3.5 w-3.5" />
                          <span>清除</span>
                        </button>
                      )}
                    </div>

                    <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
                      <label className="block space-y-1">
                        <div className="flex items-center justify-between text-[12px]">
                          <span className="text-[var(--ink-secondary)]">阅读遮罩保护（防止文字看不清）</span>
                          <span className="font-mono-code text-[var(--ink-muted)]">
                            {Math.round(appearance.bgOverlayOpacity * 100)}%
                          </span>
                        </div>
                        <input
                          type="range"
                          min={65}
                          max={96}
                          step={1}
                          value={Math.round(appearance.bgOverlayOpacity * 100)}
                          onChange={(e) =>
                            onChangeAppearance({ bgOverlayOpacity: Number(e.target.value) / 100 })
                          }
                          className="w-full accent-[var(--accent)]"
                        />
                      </label>
                      <label className="block space-y-1">
                        <div className="flex items-center justify-between text-[12px]">
                          <span className="text-[var(--ink-secondary)]">背景柔焦模糊</span>
                          <span className="font-mono-code text-[var(--ink-muted)]">{appearance.bgBlur} px</span>
                        </div>
                        <input
                          type="range"
                          min={0}
                          max={16}
                          step={1}
                          value={appearance.bgBlur}
                          onChange={(e) => onChangeAppearance({ bgBlur: Number(e.target.value) })}
                          className="w-full accent-[var(--accent)]"
                        />
                      </label>
                    </div>
                  </div>
                )}
              </section>

              {/* Module 3: Font Size, Code Size, Family & Line Height */}
              <section className="surface-card rounded-xl p-5 space-y-5">
                <div className="flex items-center gap-2">
                  <Type strokeWidth={1.65} className="h-4 w-4 text-[var(--accent)]" />
                  <h4 className="text-[13.5px] font-semibold text-[var(--ink)]">字体大小与阅读排版</h4>
                </div>

                {/* Prose & UI Font Size */}
                <div className="space-y-2">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div>
                      <div className="text-[12.5px] font-medium text-[var(--ink)]">正文与对话字号</div>
                      <div className="text-[11px] text-[var(--ink-muted)]">
                        同步调节对话内容、Markdown 正文、公式比例与输入框文字大小
                      </div>
                    </div>
                    <div className="flex items-center gap-1.5">
                      {[
                        { label: "紧凑", val: 13 },
                        { label: "标准", val: 14 },
                        { label: "舒适", val: 15 },
                        { label: "大号", val: 16 },
                      ].map((q) => (
                        <button
                          key={q.val}
                          type="button"
                          onClick={() => onChangeAppearance({ fontSize: q.val })}
                          className={`btn-press rounded-md border px-2 py-0.5 text-[11.5px] font-medium ${
                            appearance.fontSize === q.val
                              ? "border-[var(--accent)] bg-[var(--accent-soft)] text-[var(--accent)]"
                              : "border-[var(--border-strong)] bg-[var(--bg-canvas)] text-[var(--ink-secondary)] hover:bg-[var(--bg-subtle)]"
                          }`}
                        >
                          {q.label}
                        </button>
                      ))}
                      <span className="ml-1 min-w-[38px] text-right font-mono-code text-[12px] font-semibold text-[var(--accent)]">
                        {appearance.fontSize}px
                      </span>
                    </div>
                  </div>
                  <input
                    id="settingsFontSizeSlider"
                    type="range"
                    min={12}
                    max={18}
                    step={1}
                    value={appearance.fontSize}
                    onChange={(e) => onChangeAppearance({ fontSize: Number(e.target.value) })}
                    className="w-full accent-[var(--accent)]"
                  />
                </div>

                {/* Code Font Size */}
                <div className="space-y-2 border-t border-[var(--border)] pt-4">
                  <div className="flex items-center justify-between gap-2">
                    <div>
                      <div className="text-[12.5px] font-medium text-[var(--ink)]">代码块字号</div>
                      <div className="text-[11px] text-[var(--ink-muted)]">
                        调节对话代码块与等宽数值显示字号（11px – 16px）
                      </div>
                    </div>
                    <span className="font-mono-code text-[12px] font-semibold text-[var(--accent)]">
                      {appearance.codeFontSize}px
                    </span>
                  </div>
                  <input
                    id="settingsCodeFontSizeSlider"
                    type="range"
                    min={11}
                    max={16}
                    step={1}
                    value={appearance.codeFontSize}
                    onChange={(e) => onChangeAppearance({ codeFontSize: Number(e.target.value) })}
                    className="w-full accent-[var(--accent)]"
                  />
                </div>

                {/* Font Family & Line Height */}
                <div className="grid grid-cols-1 gap-4 border-t border-[var(--border)] pt-4 sm:grid-cols-2">
                  <div>
                    <div className="mb-2 text-[12.5px] font-medium text-[var(--ink)]">正文字体风格</div>
                    <div className="grid grid-cols-3 gap-1.5">
                      {(
                        [
                          { id: "sans", label: "现代无衬线" },
                          { id: "serif", label: "学术衬线" },
                          { id: "system", label: "系统原生" },
                        ] as Array<{ id: FontFamilyId; label: string }>
                      ).map((f) => (
                        <button
                          key={f.id}
                          type="button"
                          onClick={() => onChangeAppearance({ fontFamily: f.id })}
                          className={`btn-press rounded-lg border px-2 py-1.5 text-[12px] font-medium ${
                            appearance.fontFamily === f.id
                              ? "border-[var(--accent)] bg-[var(--accent-soft)] text-[var(--accent)]"
                              : "border-[var(--border-strong)] bg-[var(--bg-canvas)] text-[var(--ink-secondary)] hover:bg-[var(--bg-subtle)]"
                          }`}
                        >
                          {f.label}
                        </button>
                      ))}
                    </div>
                  </div>

                  <div>
                    <div className="mb-2 text-[12.5px] font-medium text-[var(--ink)]">阅读行距密度</div>
                    <div className="grid grid-cols-3 gap-1.5">
                      {(
                        [
                          { id: "compact", label: "紧凑 1.55" },
                          { id: "normal", label: "标准 1.70" },
                          { id: "relaxed", label: "宽松 1.88" },
                        ] as Array<{ id: LineHeightId; label: string }>
                      ).map((lh) => (
                        <button
                          key={lh.id}
                          type="button"
                          onClick={() => onChangeAppearance({ lineHeight: lh.id })}
                          className={`btn-press rounded-lg border px-2 py-1.5 text-[12px] font-medium ${
                            appearance.lineHeight === lh.id
                              ? "border-[var(--accent)] bg-[var(--accent-soft)] text-[var(--accent)]"
                              : "border-[var(--border-strong)] bg-[var(--bg-canvas)] text-[var(--ink-secondary)] hover:bg-[var(--bg-subtle)]"
                          }`}
                        >
                          {lh.label}
                        </button>
                      ))}
                    </div>
                  </div>
                </div>
              </section>
            </div>
          </div>
        )}

        {section === "preferences" && (
          <div className="quiet-scroll h-full overflow-y-auto bg-[var(--bg-app)] px-6 py-6">
            <div className="mx-auto max-w-[820px] space-y-6">
              <div className="border-b border-[var(--border)] pb-4">
                <h3 className="text-[16px] font-semibold text-[var(--ink)]">权限与偏好</h3>
                <p className="mt-0.5 text-[12.5px] text-[var(--ink-muted)]">
                  管理全局默认本地安全权限、科研对话运行习惯与工作台快捷键。
                </p>
              </div>

              {/* Global Default Local Permission */}
              <section className="surface-card rounded-xl p-5 space-y-3">
                <div className="flex items-center gap-2">
                  <Shield strokeWidth={1.65} className="h-4 w-4 text-[var(--accent)]" />
                  <h4 className="text-[13.5px] font-semibold text-[var(--ink)]">全局默认本地权限</h4>
                </div>
                <p className="text-[12px] text-[var(--ink-muted)]">
                  未单独指定权限的项目工作区将自动继承此档位；你仍可在输入框底部盾牌菜单中针对单个项目覆盖。
                </p>
                <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
                  {PERMISSION_OPTIONS.map((opt) => {
                    const active = defaultPermissionMode === opt.mode;
                    return (
                      <button
                        key={opt.mode}
                        type="button"
                        onClick={() => onSetGlobalDefaultPermission(opt.mode)}
                        className={`btn-press flex items-start justify-between gap-2 rounded-xl border px-3.5 py-2.5 text-left transition-colors ${
                          active
                            ? "border-[var(--accent)] bg-[var(--accent-soft)]"
                            : "border-[var(--border-strong)] bg-[var(--bg-canvas)] hover:bg-[var(--bg-subtle)]"
                        }`}
                      >
                        <span className="min-w-0">
                          <span
                            className={`block text-[12.5px] font-semibold ${
                              active ? "text-[var(--accent)]" : "text-[var(--ink)]"
                            }`}
                          >
                            {opt.label}
                          </span>
                          <span className="mt-0.5 block text-[11.5px] text-[var(--ink-muted)]">{opt.desc}</span>
                        </span>
                        {active && <Check strokeWidth={2.2} className="mt-0.5 h-4 w-4 shrink-0 text-[var(--accent)]" />}
                      </button>
                    );
                  })}
                </div>
              </section>

              {/* Dialogue & Agent Execution Defaults */}
              <section className="surface-card rounded-xl p-5 space-y-4">
                <h4 className="text-[13.5px] font-semibold text-[var(--ink)]">对话与运行偏好</h4>

                <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--border)] pb-3.5">
                  <div>
                    <div className="text-[12.5px] font-medium text-[var(--ink)]">默认对话运行模式</div>
                    <div className="text-[11.5px] text-[var(--ink-muted)]">自由对话或五阶段确定性科研闭环（/solve）</div>
                  </div>
                  <div className="inline-flex rounded-lg border border-[var(--border-strong)] bg-[var(--bg-rail)] p-0.5 text-[12px]">
                    <button
                      type="button"
                      onClick={() => onChangeRunMode("chat")}
                      className={`rounded-md px-3 py-1 font-medium ${
                        runMode === "chat"
                          ? "bg-[var(--bg-canvas)] text-[var(--ink)] shadow-2xs"
                          : "text-[var(--ink-muted)]"
                      }`}
                    >
                      自由对话
                    </button>
                    <button
                      type="button"
                      onClick={() => onChangeRunMode("solve")}
                      className={`rounded-md px-3 py-1 font-medium ${
                        runMode === "solve"
                          ? "bg-[var(--bg-canvas)] text-[var(--ink)] shadow-2xs"
                          : "text-[var(--ink-muted)]"
                      }`}
                    >
                      五阶段 (/solve)
                    </button>
                  </div>
                </div>

                <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--border)] pb-3.5">
                  <div>
                    <div className="text-[12.5px] font-medium text-[var(--ink)]">执行策略模式</div>
                    <div className="text-[11.5px] text-[var(--ink-muted)]">标准 / 计划模式（只读规划）/ 目标模式（320 步闭环）</div>
                  </div>
                  <div className="inline-flex rounded-lg border border-[var(--border-strong)] bg-[var(--bg-rail)] p-0.5 text-[12px]">
                    {(
                      [
                        { id: "standard", label: "标准" },
                        { id: "plan", label: "计划模式" },
                        { id: "goal", label: "目标模式" },
                      ] as Array<{ id: ExecutionMode; label: string }>
                    ).map((m) => (
                      <button
                        key={m.id}
                        type="button"
                        onClick={() => onChangeExecutionMode(m.id)}
                        className={`rounded-md px-2.5 py-1 font-medium ${
                          executionMode === m.id
                            ? "bg-[var(--bg-canvas)] text-[var(--ink)] shadow-2xs"
                            : "text-[var(--ink-muted)]"
                        }`}
                      >
                        {m.label}
                      </button>
                    ))}
                  </div>
                </div>

                <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--border)] pb-3.5">
                  <div>
                    <div className="text-[12.5px] font-medium text-[var(--ink)]">起始执行专员</div>
                    <div className="text-[11.5px] text-[var(--ink-muted)]">可由总控自动路由，或固定直连某位垂直专家</div>
                  </div>
                  <select
                    value={targetAgent}
                    onChange={(e) => onChangeTargetAgent(e.target.value as TargetAgentOption)}
                    className="h-8 rounded-lg border border-[var(--border-strong)] bg-[var(--bg-canvas)] px-2.5 text-[12px] text-[var(--ink)] outline-none focus:border-[var(--accent)]"
                  >
                    {SUBAGENT_DEFAULT_OPTIONS.map((opt) => (
                      <option key={opt.id} value={opt.id}>
                        {opt.label}
                      </option>
                    ))}
                  </select>
                </div>

                <div className="flex items-center justify-between gap-3">
                  <div>
                    <div className="text-[12.5px] font-medium text-[var(--ink)]">折叠隐藏思考与工具调用过程</div>
                    <div className="text-[11.5px] text-[var(--ink-muted)]">开启后对话区只保留最终科研结论与公式，仍保留人工审批提示</div>
                  </div>
                  <button
                    type="button"
                    onClick={onToggleHideProcess}
                    className={`btn-press inline-flex h-7 w-12 items-center rounded-full p-0.5 transition-colors ${
                      hideProcess ? "bg-[var(--accent)]" : "bg-[var(--border-strong)]"
                    }`}
                  >
                    <span
                      className={`h-6 w-6 rounded-full bg-white shadow transition-transform ${
                        hideProcess ? "translate-x-5" : "translate-x-0"
                      }`}
                    />
                  </button>
                </div>
              </section>

              {/* Keyboard Shortcuts Reference */}
              <section className="surface-card rounded-xl p-5 space-y-2.5">
                <h4 className="text-[13.5px] font-semibold text-[var(--ink)]">常用快捷键</h4>
                <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
                  {[
                    { desc: "打开全局命令面板", keys: ["Ctrl", "K"] },
                    { desc: "打开设置中心", keys: ["Ctrl", ","] },
                    { desc: "展开 / 收起左侧会话栏", keys: ["Ctrl", "B"] },
                    { desc: "展开 / 收起右侧项目工作区", keys: ["Ctrl", "Shift", "B"] },
                  ].map((sc) => (
                    <div
                      key={sc.desc}
                      className="flex items-center justify-between rounded-lg border border-[var(--border)] bg-[var(--bg-rail)] px-3 py-2 text-[12px]"
                    >
                      <span className="text-[var(--ink-secondary)]">{sc.desc}</span>
                      <span className="flex items-center gap-1">
                        {sc.keys.map((k) => (
                          <kbd key={k} className="keycap">
                            {k}
                          </kbd>
                        ))}
                      </span>
                    </div>
                  ))}
                </div>
              </section>
            </div>
          </div>
        )}

        {section === "models" && (
          <ModelsPanel
            models={models}
            presets={modelPresets}
            kernelDefault={kernelDefault}
            onRefresh={onRefreshModels}
            onSelectActiveModel={onSelectActiveModel}
            onToast={onToast}
          />
        )}

        {section === "skills" && <SkillsPanel onUseSkill={onUseSkill} />}

        {section === "plugins" && (
          <PluginsPanel
            plugins={plugins}
            onRefresh={onRefreshPlugins}
            onUsePlugin={onUsePlugin}
            onToast={onToast}
          />
        )}

          {section === "system" && (
            <SystemPanel data={dashboard} onRefresh={onRefreshDashboard} onToast={onToast} />
          )}
        </div>

        {/* Categorized Right Settings Sidebar (>= 700px container width) */}
        <aside className="quiet-scroll hidden h-full w-[224px] shrink-0 flex-col border-l border-[var(--border)] bg-[var(--bg-rail)] px-3 py-4 @min-[700px]/settings:flex">
          <div className="px-2 pb-3">
            <h2 className="text-[14px] font-semibold text-[var(--ink)]">设置中心</h2>
            <p className="mt-0.5 text-[11.5px] text-[var(--ink-muted)]">外观、权限、模型与系统扩展</p>
          </div>

          <div className="space-y-4">
            {SETTINGS_NAV_GROUPS.map((group) => (
              <div key={group.groupLabel}>
                <div className="px-2 pb-1.5 text-[11px] font-semibold tracking-wide text-[var(--ink-muted)]">
                  {group.groupLabel}
                </div>
                <div className="space-y-0.5">
                  {group.items.map((it) => {
                    const Icon = it.icon;
                    const active = section === it.id;
                    return (
                      <button
                        key={it.id}
                        id={`settingsTab_${it.id}`}
                        type="button"
                        onClick={() => onSelectSection(it.id)}
                        className={`btn-press relative flex w-full items-center gap-2.5 rounded-lg px-2.5 py-2 text-left transition-colors ${
                          active
                            ? "bg-[var(--bg-canvas)] text-[var(--accent)] shadow-2xs ring-1 ring-[var(--border-strong)]"
                            : "text-[var(--ink-secondary)] hover:bg-[var(--bg-hover)] hover:text-[var(--ink)]"
                        }`}
                      >
                        {active && (
                          <span className="absolute left-0 top-1/2 h-4 w-0.5 -translate-y-1/2 rounded-r bg-[var(--accent)]" />
                        )}
                        <Icon strokeWidth={1.65} className="h-4 w-4 shrink-0" />
                        <span className="min-w-0 flex-1">
                          <span className="block truncate text-[12.5px] font-medium leading-tight">
                            {it.label}
                          </span>
                          <span className="mt-0.5 block truncate text-[10.5px] text-[var(--ink-muted)]">
                            {it.shortDesc}
                          </span>
                        </span>
                      </button>
                    );
                  })}
                </div>
              </div>
            ))}
          </div>
        </aside>
      </div>
    </div>
  );
};

export { DEFAULT_APPEARANCE };
