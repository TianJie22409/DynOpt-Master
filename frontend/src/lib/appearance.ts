/**
 * DynOpt-Master 外观与显示偏好持久化与 DOM 变量引擎
 * 支持：主题模式（浅色/深色/跟随系统）、背景风格/点阵网格/自定义壁纸、
 * 强调色、正文与代码字号、字体族、行距密度，全部实时应用到 CSS 自定义属性。
 */

export type ThemeMode = "light" | "dark" | "system";
export type BgPresetId = "default" | "glacier" | "warm_paper" | "dot_grid" | "aurora" | "custom";
export type AccentPresetId = "cobalt" | "indigo" | "teal" | "emerald" | "amber";
export type FontFamilyId = "sans" | "serif" | "system";
export type LineHeightId = "compact" | "normal" | "relaxed";

export interface AppearanceSettings {
  themeMode: ThemeMode;
  bgPreset: BgPresetId;
  customBgUrl: string;
  bgOverlayOpacity: number; // 0.68 ~ 0.96，越大背景图越柔和、正文对比越高
  bgBlur: number; // 0 ~ 16 px
  accentPreset: AccentPresetId;
  fontSize: number; // 12 ~ 18 px
  codeFontSize: number; // 11 ~ 16 px
  fontFamily: FontFamilyId;
  lineHeight: LineHeightId;
}

export const APPEARANCE_STORAGE_KEY = "dynopt_appearance_v1";

export const DEFAULT_APPEARANCE: AppearanceSettings = {
  themeMode: "light",
  bgPreset: "default",
  customBgUrl: "",
  bgOverlayOpacity: 0.86,
  bgBlur: 4,
  accentPreset: "cobalt",
  fontSize: 14,
  codeFontSize: 13,
  fontFamily: "sans",
  lineHeight: "normal",
};

export interface BgPresetMeta {
  id: BgPresetId;
  label: string;
  desc: string;
  lightSwatch: string;
  darkSwatch: string;
}

export const BG_PRESETS: BgPresetMeta[] = [
  {
    id: "default",
    label: "极简画纸",
    desc: "经典高对比净白 / 午夜石墨",
    lightSwatch: "linear-gradient(135deg, #ffffff 0%, #f4f6f9 100%)",
    darkSwatch: "linear-gradient(135deg, #15181d 0%, #0d0f12 100%)",
  },
  {
    id: "glacier",
    label: "晴空冰川",
    desc: "微冷科研冰川蓝 / 深海钴夜",
    lightSwatch: "linear-gradient(135deg, #f3f8ff 0%, #e4effc 100%)",
    darkSwatch: "linear-gradient(135deg, #0f1726 0%, #0a101c 100%)",
  },
  {
    id: "warm_paper",
    label: "暖米护眼",
    desc: "低蓝光学术纸感 / 暖炭护眼",
    lightSwatch: "linear-gradient(135deg, #fbf8f1 0%, #f1eadc 100%)",
    darkSwatch: "linear-gradient(135deg, #1b1916 0%, #12110f 100%)",
  },
  {
    id: "dot_grid",
    label: "科研点阵",
    desc: "20px 精细工程坐标点阵底纹",
    lightSwatch: "radial-gradient(#cbd5e1 1.1px, #f8fafc 1.1px)",
    darkSwatch: "radial-gradient(#334155 1.1px, #11151c 1.1px)",
  },
  {
    id: "aurora",
    label: "柔和极光",
    desc: "双角低饱和氛围光晕背景",
    lightSwatch: "radial-gradient(circle at 15% 15%, #dbeafe 0%, #f8fafc 55%, #e0f2fe 100%)",
    darkSwatch: "radial-gradient(circle at 15% 15%, #172554 0%, #0f141e 55%, #0c2638 100%)",
  },
  {
    id: "custom",
    label: "自定义背景",
    desc: "本地上传或图片链接 + 遮罩模糊",
    lightSwatch: "linear-gradient(135deg, #e2e8f0 0%, #cbd5e1 100%)",
    darkSwatch: "linear-gradient(135deg, #1e293b 0%, #0f172a 100%)",
  },
];

export interface AccentPresetMeta {
  id: AccentPresetId;
  label: string;
  light: { main: string; hover: string; soft: string; soft2: string; border: string; focus: string };
  dark: { main: string; hover: string; soft: string; soft2: string; border: string; focus: string };
}

export const ACCENT_PRESETS: AccentPresetMeta[] = [
  {
    id: "cobalt",
    label: "科研钴蓝",
    light: {
      main: "#0066cc",
      hover: "#0052a3",
      soft: "rgba(0, 102, 204, 0.08)",
      soft2: "rgba(0, 102, 204, 0.14)",
      border: "rgba(0, 102, 204, 0.24)",
      focus: "0 0 0 2px rgba(0, 102, 204, 0.16)",
    },
    dark: {
      main: "#4c9eff",
      hover: "#70b2ff",
      soft: "rgba(76, 158, 255, 0.12)",
      soft2: "rgba(76, 158, 255, 0.20)",
      border: "rgba(76, 158, 255, 0.28)",
      focus: "0 0 0 2px rgba(76, 158, 255, 0.24)",
    },
  },
  {
    id: "indigo",
    label: "深邃靛蓝",
    light: {
      main: "#4f46e5",
      hover: "#4338ca",
      soft: "rgba(79, 70, 229, 0.08)",
      soft2: "rgba(79, 70, 229, 0.14)",
      border: "rgba(79, 70, 229, 0.24)",
      focus: "0 0 0 2px rgba(79, 70, 229, 0.16)",
    },
    dark: {
      main: "#818cf8",
      hover: "#a5b4fc",
      soft: "rgba(129, 140, 248, 0.13)",
      soft2: "rgba(129, 140, 248, 0.21)",
      border: "rgba(129, 140, 248, 0.30)",
      focus: "0 0 0 2px rgba(129, 140, 248, 0.24)",
    },
  },
  {
    id: "teal",
    label: "松石青蓝",
    light: {
      main: "#0d9488",
      hover: "#0f766e",
      soft: "rgba(13, 148, 136, 0.08)",
      soft2: "rgba(13, 148, 136, 0.15)",
      border: "rgba(13, 148, 136, 0.25)",
      focus: "0 0 0 2px rgba(13, 148, 136, 0.16)",
    },
    dark: {
      main: "#2dd4bf",
      hover: "#5eead4",
      soft: "rgba(45, 212, 191, 0.12)",
      soft2: "rgba(45, 212, 191, 0.20)",
      border: "rgba(45, 212, 191, 0.28)",
      focus: "0 0 0 2px rgba(45, 212, 191, 0.24)",
    },
  },
  {
    id: "emerald",
    label: "学术翠绿",
    light: {
      main: "#15803d",
      hover: "#166534",
      soft: "rgba(21, 128, 61, 0.08)",
      soft2: "rgba(21, 128, 61, 0.14)",
      border: "rgba(21, 128, 61, 0.25)",
      focus: "0 0 0 2px rgba(21, 128, 61, 0.16)",
    },
    dark: {
      main: "#4ade80",
      hover: "#86efac",
      soft: "rgba(74, 222, 128, 0.12)",
      soft2: "rgba(74, 222, 128, 0.20)",
      border: "rgba(74, 222, 128, 0.28)",
      focus: "0 0 0 2px rgba(74, 222, 128, 0.24)",
    },
  },
  {
    id: "amber",
    label: "沉稳琥珀",
    light: {
      main: "#b45309",
      hover: "#92400e",
      soft: "rgba(180, 83, 9, 0.08)",
      soft2: "rgba(180, 83, 9, 0.15)",
      border: "rgba(180, 83, 9, 0.26)",
      focus: "0 0 0 2px rgba(180, 83, 9, 0.16)",
    },
    dark: {
      main: "#f59e0b",
      hover: "#fbbf24",
      soft: "rgba(245, 158, 11, 0.13)",
      soft2: "rgba(245, 158, 11, 0.22)",
      border: "rgba(245, 158, 11, 0.30)",
      focus: "0 0 0 2px rgba(245, 158, 11, 0.24)",
    },
  },
];

const FONT_STACKS: Record<FontFamilyId, string> = {
  sans: '"Noto Sans SC", "HarmonyOS Sans SC", "PingFang SC", "Hiragino Sans GB", "Microsoft YaHei", system-ui, -apple-system, sans-serif',
  serif: '"Source Han Serif SC", "Noto Serif SC", "Songti SC", Georgia, "Times New Roman", serif',
  system: 'system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", "Microsoft YaHei", sans-serif',
};

const LINE_HEIGHT_VALUES: Record<LineHeightId, string> = {
  compact: "1.55",
  normal: "1.7",
  relaxed: "1.88",
};

export function resolveIsDark(themeMode: ThemeMode): boolean {
  if (themeMode === "dark") return true;
  if (themeMode === "light") return false;
  try {
    return window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches;
  } catch {
    return false;
  }
}

export function loadAppearanceSettings(): AppearanceSettings {
  try {
    const raw = localStorage.getItem(APPEARANCE_STORAGE_KEY);
    if (raw) {
      const parsed = JSON.parse(raw);
      return {
        themeMode:
          parsed.themeMode === "light" || parsed.themeMode === "dark" || parsed.themeMode === "system"
            ? parsed.themeMode
            : DEFAULT_APPEARANCE.themeMode,
        bgPreset: BG_PRESETS.some((b) => b.id === parsed.bgPreset)
          ? parsed.bgPreset
          : DEFAULT_APPEARANCE.bgPreset,
        customBgUrl: typeof parsed.customBgUrl === "string" ? parsed.customBgUrl : "",
        bgOverlayOpacity:
          typeof parsed.bgOverlayOpacity === "number"
            ? Math.min(0.96, Math.max(0.65, parsed.bgOverlayOpacity))
            : DEFAULT_APPEARANCE.bgOverlayOpacity,
        bgBlur:
          typeof parsed.bgBlur === "number"
            ? Math.min(16, Math.max(0, parsed.bgBlur))
            : DEFAULT_APPEARANCE.bgBlur,
        accentPreset: ACCENT_PRESETS.some((a) => a.id === parsed.accentPreset)
          ? parsed.accentPreset
          : DEFAULT_APPEARANCE.accentPreset,
        fontSize:
          typeof parsed.fontSize === "number"
            ? Math.min(18, Math.max(12, Math.round(parsed.fontSize)))
            : DEFAULT_APPEARANCE.fontSize,
        codeFontSize:
          typeof parsed.codeFontSize === "number"
            ? Math.min(16, Math.max(11, Math.round(parsed.codeFontSize)))
            : DEFAULT_APPEARANCE.codeFontSize,
        fontFamily:
          parsed.fontFamily === "sans" || parsed.fontFamily === "serif" || parsed.fontFamily === "system"
            ? parsed.fontFamily
            : DEFAULT_APPEARANCE.fontFamily,
        lineHeight:
          parsed.lineHeight === "compact" || parsed.lineHeight === "normal" || parsed.lineHeight === "relaxed"
            ? parsed.lineHeight
            : DEFAULT_APPEARANCE.lineHeight,
      };
    }
    // 兼容旧版明暗主题开关键名
    const legacyDark = localStorage.getItem("dynopt_dark_theme") === "1";
    return { ...DEFAULT_APPEARANCE, themeMode: legacyDark ? "dark" : "light" };
  } catch {
    return { ...DEFAULT_APPEARANCE };
  }
}

export function saveAppearanceSettings(settings: AppearanceSettings): void {
  try {
    localStorage.setItem(APPEARANCE_STORAGE_KEY, JSON.stringify(settings));
    localStorage.setItem("dynopt_dark_theme", resolveIsDark(settings.themeMode) ? "1" : "0");
  } catch {}
}

export function applyAppearanceToDocument(settings: AppearanceSettings): boolean {
  const isDark = resolveIsDark(settings.themeMode);
  const root = document.documentElement;
  root.classList.toggle("dark", isDark);
  root.dataset.bgPreset = settings.bgPreset;

  // 1. 强调色
  const accentSpec = ACCENT_PRESETS.find((a) => a.id === settings.accentPreset) || ACCENT_PRESETS[0];
  const ac = isDark ? accentSpec.dark : accentSpec.light;
  root.style.setProperty("--accent", ac.main);
  root.style.setProperty("--accent-hover", ac.hover);
  root.style.setProperty("--accent-soft", ac.soft);
  root.style.setProperty("--accent-soft-2", ac.soft2);
  root.style.setProperty("--accent-border", ac.border);
  root.style.setProperty("--shadow-composer-focus", ac.focus);

  // 2. 字体与行距
  root.style.setProperty("--sans", FONT_STACKS[settings.fontFamily]);
  root.style.setProperty("--font-size-base", `${settings.fontSize}px`);
  root.style.setProperty("--font-size-prose", `${settings.fontSize}px`);
  root.style.setProperty("--font-size-code", `${settings.codeFontSize}px`);
  root.style.setProperty("--line-height-prose", LINE_HEIGHT_VALUES[settings.lineHeight]);
  root.style.setProperty("--katex-scale", `${(settings.fontSize / 14 * 1.04).toFixed(3)}em`);

  // 3. 自定义背景图变量
  const cleanUrl = settings.customBgUrl.trim();
  if (settings.bgPreset === "custom" && cleanUrl) {
    const safeUrl = cleanUrl.replace(/"/g, '\\"');
    root.style.setProperty("--custom-bg-image", `url("${safeUrl}")`);
    root.style.setProperty("--custom-bg-blur", `${settings.bgBlur}px`);
    root.style.setProperty(
      "--custom-bg-overlay",
      isDark
        ? `rgba(13, 16, 22, ${settings.bgOverlayOpacity})`
        : `rgba(255, 255, 255, ${settings.bgOverlayOpacity})`
    );
  } else {
    root.style.removeProperty("--custom-bg-image");
    root.style.removeProperty("--custom-bg-blur");
    root.style.removeProperty("--custom-bg-overlay");
  }

  return isDark;
}
