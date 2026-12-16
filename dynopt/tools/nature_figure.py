"""内置 Nature-Figure 科研数据可视化技能包（渐进式 L1/L2/L3 按需加载 + L4 确定性脚本审计）。

架构定位（与 PaperWriter 八类写作规范技能包同构，极省 Token 且零外部路径依赖）：
    - 技能包资产位于 `templates/figures/nature_figure/`：
      * `SKILL.md`           -> L2 核心正文（五点图契约、Python 非协商性可编辑 SVG/PDF 规则、双套色板与四道 QA 门禁）
      * `core/*.md`          -> 契约/立场/Python/R 原始碎片
      * `references/*.md`    -> L3 深度参考库（api / multipanel / common-patterns / chart-types / design-theory / qa-contract 等，按需加载）
      * `scripts/*.py`       -> L4 可执行代码与审计器（figure_safety / audit_panel_alignment / validate_figure / audit_pdf_text / audit_figure_collisions / plot_templates）
    - 系统提示词仅注入 ~500 字的 L1 极简索引，绝不把几十万字参考塞进常驻上下文；
    - 暴露 3 个遵守 MiniMax 兼容铁律的工具（`strict_mode=False` + 纯英文 ASCII）：
      1. `list_nature_figure_resources`
      2. `load_nature_figure_guide`
      3. `audit_nature_figure`
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Optional

from agents import RunContextWrapper, function_tool

from dynopt.config import get_settings
from dynopt.tools.local_files import resolve_local_readable_path

# Nature-Figure 官方语义对比色板（同步供 control_plots.py 与自定义 Matplotlib 脚本复用）
NATURE_FIGURE_PALETTE: dict[str, str] = {
    "blue_main": "#0F4D92",
    "blue_secondary": "#3775BA",
    "green_1": "#DDF3DE",
    "green_2": "#AADCA9",
    "green_3": "#8BCF8B",
    "red_1": "#F6CFCB",
    "red_2": "#E9A6A1",
    "red_strong": "#B64342",
    "neutral_light": "#CFCECE",
    "neutral_mid": "#767676",
    "neutral_dark": "#4D4D4D",
    "neutral_black": "#272727",
    "gold": "#FFD700",
    "teal": "#42949E",
    "violet": "#9A4D8E",
    "magenta": "#EA84DD",
}

NATURE_FIGURE_DEFAULT_COLORS: list[str] = [
    NATURE_FIGURE_PALETTE["blue_main"],
    NATURE_FIGURE_PALETTE["red_strong"],
    NATURE_FIGURE_PALETTE["teal"],
    NATURE_FIGURE_PALETTE["green_3"],
    NATURE_FIGURE_PALETTE["violet"],
    NATURE_FIGURE_PALETTE["blue_secondary"],
    NATURE_FIGURE_PALETTE["neutral_dark"],
]

NATURE_FIGURE_NMI_PASTEL: dict[str, str] = {
    "baseline_dark": "#484878",
    "baseline_mid": "#7884B4",
    "baseline_soft": "#B4C0E4",
    "ours_tiny": "#E4E4F0",
    "ours_base": "#E4CCD8",
    "ours_large": "#F0C0CC",
    "bg_lilac": "#E0E0F0",
    "bg_aqua": "#E0F0F0",
    "bg_peach": "#F0E0D0",
    "neutral_light": "#D8D8D8",
    "neutral_mid": "#A8A8A8",
    "neutral_dark": "#606060",
    "delta_up": "#2E9E44",
    "delta_down": "#E53935",
}

# L3 按需参考目录（有序清单 + 别名映射）
NATURE_FIGURE_REF_CATALOG: list[dict[str, Any]] = [
    {
        "ref_id": "skill",
        "rel_path": "SKILL.md",
        "layer": "L2_core",
        "summary": "Nature-Figure 核心正文：五点图契约、Python 非协商性字体/SVG/PDF 铁律、色板与四道 QA 门禁",
        "aliases": ["overview", "main", "正文", "core_skill", "nature-figure"],
    },
    {
        "ref_id": "api",
        "rel_path": "references/api.md",
        "layer": "L3_reference",
        "summary": "完整 Python 调色板、apply_publication_style、grouped bar/trend/forest/heatmap 与安全辅助函数代码",
        "aliases": ["palette", "colors", "helpers", "色板", "函数"],
    },
    {
        "ref_id": "multipanel",
        "rel_path": "references/multipanel-evidence-architecture.md",
        "layer": "L3_reference",
        "summary": "多面板证据链架构：Hero Panel + 辅证子图分工、主图与 Extended Data 拆分原则",
        "aliases": ["multipanel-evidence-architecture", "architecture", "多面板", "子图架构"],
    },
    {
        "ref_id": "figure-contract",
        "rel_path": "references/figure-contract.md",
        "layer": "L3_reference",
        "summary": "五点图契约完整方法：核心结论提炼、证据层级映射与审稿人质疑排雷",
        "aliases": ["contract_detail", "五点契约", "图契约"],
    },
    {
        "ref_id": "design-theory",
        "rel_path": "references/design-theory.md",
        "layer": "L3_reference",
        "summary": "Nature 色彩理论、字体层级、5 pt 底线、89/183 mm 栏宽与矢量导出原理",
        "aliases": ["typography", "color-theory", "设计原理", "配色"],
    },
    {
        "ref_id": "common-patterns",
        "rel_path": "references/common-patterns.md",
        "layer": "L3_reference",
        "summary": "高频版式配方：Hero 面板、独立图例轴、深色成像板与非对称网格布局",
        "aliases": ["patterns", "layout", "布局", "版式"],
    },
    {
        "ref_id": "chart-types",
        "rel_path": "references/chart-types.md",
        "layer": "L3_reference",
        "summary": "进阶图型配方：雷达图、3D 球面/轨迹、fill_between 误差带、散点、消融折线与流形图",
        "aliases": ["charts", "radar", "ablation", "图型"],
    },
    {
        "ref_id": "qa-contract",
        "rel_path": "references/qa-contract.md",
        "layer": "L3_reference",
        "summary": "交付前 QA 契约：多面板 1.5 pt 对齐门禁、PDF 字号与碰撞审计及逐面板视觉自查",
        "aliases": ["qa", "audit", "质检", "验收"],
    },
    {
        "ref_id": "figure-legend-conventions",
        "rel_path": "references/figure-legend-conventions.md",
        "layer": "L3_reference",
        "summary": "Nature 图注（Fig. N | 标题）英文写法、样本量 n、误差棒定义与 Source Data 标注规范",
        "aliases": ["legend", "caption", "图注"],
    },
    {
        "ref_id": "nature-2026-observations",
        "rel_path": "references/nature-2026-observations.md",
        "layer": "L3_reference",
        "summary": "Nature 2026 实刊版面原型观察：Schematic-led 复合图、深色板与非对称主图案例",
        "aliases": ["nature-2026", "archetypes", "实刊版式"],
    },
    {
        "ref_id": "nature-article-requirements",
        "rel_path": "references/nature-article-requirements.md",
        "layer": "L3_reference",
        "summary": "旗舰 Nature 初审与终稿（Main / Extended Data）硬性尺寸、DPI 与图注字数限制",
        "aliases": ["nature-article", "flagship", "旗舰规范"],
    },
    {
        "ref_id": "template-catalog",
        "rel_path": "references/template-catalog.md",
        "layer": "L3_reference",
        "summary": "内置 CSV 驱动 Python 模板目录（火山图 / ROC / 点图 / 边际密度 / 配对图，对应 scripts/plot_templates.py）",
        "aliases": ["templates", "csv-templates", "模板目录"],
    },
    {
        "ref_id": "tutorials",
        "rel_path": "references/tutorials.md",
        "layer": "L3_reference",
        "summary": "分组柱状图、趋势线与热图的端到端完整实战代码教程",
        "aliases": ["examples", "教程"],
    },
    {
        "ref_id": "asset-adaptation",
        "rel_path": "references/asset-adaptation.md",
        "layer": "L3_reference",
        "summary": "安全复用/改编已有绘图脚本与示例模板到新数据的标准流程",
        "aliases": ["adapt", "脚本改编"],
    },
    {
        "ref_id": "r-workflow",
        "rel_path": "references/r-workflow.md",
        "layer": "L3_reference",
        "summary": "R 语言 ggplot2 + patchwork + ComplexHeatmap 专属流程（仅用户明确要求 R 时加载）",
        "aliases": ["r", "ggplot2"],
    },
    {
        "ref_id": "core-contract",
        "rel_path": "core/contract.md",
        "layer": "L3_core_raw",
        "summary": "原始英文 Figure Contract 细则（数据完整性门禁、后端排他性规则）",
        "aliases": ["contract"],
    },
    {
        "ref_id": "core-stance",
        "rel_path": "core/stance.md",
        "layer": "L3_core_raw",
        "summary": "原始英文 Default Operating Stance（配色与层级原则、隐私边界）",
        "aliases": ["stance"],
    },
    {
        "ref_id": "core-python",
        "rel_path": "core/python.md",
        "layer": "L3_core_raw",
        "summary": "原始英文 Python Quick-Start 碎片（rcParams 与 save_pub_py）",
        "aliases": ["python"],
    },
]

_DEFAULT_NATURE_FIGURE_ROOT: Optional[Path] = None


def set_default_nature_figure_root(root: Optional[Path]) -> None:
    """供测试隔离覆写内置 Nature-Figure 技能包目录。"""
    global _DEFAULT_NATURE_FIGURE_ROOT
    _DEFAULT_NATURE_FIGURE_ROOT = root.resolve() if root is not None else None


def get_nature_figure_root() -> Path:
    if _DEFAULT_NATURE_FIGURE_ROOT is not None:
        return _DEFAULT_NATURE_FIGURE_ROOT
    return (get_settings().project_root / "templates" / "figures" / "nature_figure").resolve()


def get_nature_figure_scripts_dir() -> Path:
    return (get_nature_figure_root() / "scripts").resolve()


def render_illustrator_nature_figure_l1_block(
    loaded_refs: Optional[list[str]] = None,
) -> str:
    """生成注入 Illustrator 系统提示词的 L1 极简 Nature-Figure 索引块（严格轻量低 Token）。"""
    loaded_set = {str(x).strip() for x in (loaded_refs or []) if str(x).strip()}
    quick_refs = [
        ("skill", "核心正文/五点契约/QA"),
        ("api", "色板与绘图函数"),
        ("multipanel", "多面板证据链"),
        ("common-patterns", "Hero/非对称布局"),
        ("chart-types", "雷达/消融/3D/误差带"),
        ("qa-contract", "对齐与碰撞QA细则"),
        ("figure-legend-conventions", "英文图注规范"),
    ]
    ref_tags = "、".join(
        f"`{rid}`({desc}){'[已读]' if rid in loaded_set else ''}"
        for rid, desc in quick_refs
    )
    return (
        "【内置 Nature-Figure 数据可视化技能包（L1 极简索引 · 默认全程生效）】\n"
        "- 默认风格铁律：一切数据可视化默认采用 Nature-Figure 风格（无衬线 Arial/Helvetica/DejaVu Sans、"
        "`svg.fonttype='none'`、`pdf.fonttype=42`、隐去上右脊线、无框图例、最低字形 >= 5 pt、Nature 语义色板 `#0F4D92`/`#B64342`/`#42949E`/`#8BCF8B` 或 NMI 柔和色系、同步输出 `.svg`+`.pdf`+300 DPI `.png`）。\n"
        "- L2/L3 按需加载（省 Token 零冗余）：画复杂/自定义图前先调 `load_nature_figure_guide(section='skill')`，"
        f"再按需只读所需参考：{ref_tags}（完整目录用 `list_nature_figure_resources` 查看）。\n"
        "- L4 可执行脚本与强制 QA：沙盒已自动注入 `scripts/` 路径（可直接 `from figure_safety import interp_monotone, label_y_above` 与 "
        "`from audit_panel_alignment import require_matplotlib_panel_alignment`）；成图导出 PDF 后必须调 `audit_nature_figure(pdf_path=..., source_py_path=...)` 跑源码预检 + 5 pt 字号审计 + PyMuPDF 几何碰撞审计，零 FAIL 后交付。"
    )


def _resolve_ref_entry(section: str) -> Optional[dict[str, Any]]:
    raw = (section or "skill").strip().lower()
    raw_stem = raw[:-3] if raw.endswith(".md") else raw
    for entry in NATURE_FIGURE_REF_CATALOG:
        rid = str(entry["ref_id"]).lower()
        rel_stem = Path(str(entry["rel_path"])).stem.lower()
        aliases = [str(a).lower() for a in entry.get("aliases") or []]
        if raw in (rid, rel_stem) or raw_stem in (rid, rel_stem) or raw in aliases:
            return entry
    # 二次模糊子串匹配（支持中文关键词如“色板”、“多面板”、“图注”）
    for entry in NATURE_FIGURE_REF_CATALOG:
        hay = " ".join(
            [str(entry["ref_id"]), str(entry["summary"])] + [str(a) for a in entry.get("aliases") or []]
        ).lower()
        if raw and raw in hay:
            return entry
    return None


def read_nature_figure_section(
    section: str = "skill",
    *,
    start_line: int = 1,
    end_line: Optional[int] = None,
    max_chars: int = 16000,
) -> dict[str, Any]:
    """按需读取内置 Nature-Figure 技能包的 L2 正文或指定 L3 参考文档片段。"""
    root = get_nature_figure_root()
    entry = _resolve_ref_entry(section)
    if entry is None:
        return {
            "status": "not_found",
            "requested": section,
            "available_sections": [e["ref_id"] for e in NATURE_FIGURE_REF_CATALOG],
            "message": f"未找到 Nature-Figure 参考章节 `{section}`，请从 available_sections 中选择。",
        }
    target = (root / str(entry["rel_path"])).resolve()
    if not target.is_file():
        return {
            "status": "error",
            "ref_id": entry["ref_id"],
            "message": f"内置参考文件缺失：{target}",
        }
    lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
    total_lines = len(lines)
    s_idx = max(1, int(start_line))
    e_idx = min(total_lines, int(end_line)) if end_line is not None else total_lines
    sliced = "\n".join(lines[s_idx - 1 : e_idx])
    truncated = False
    if len(sliced) > max_chars:
        sliced = sliced[:max_chars] + "\n\n...（内容已按预算截断，可用 start_line/end_line 分段继续读取）"
        truncated = True
    return {
        "status": "ok",
        "ref_id": entry["ref_id"],
        "layer": entry["layer"],
        "rel_path": entry["rel_path"],
        "scripts_dir": str(get_nature_figure_scripts_dir()),
        "start_line": s_idx,
        "end_line": e_idx,
        "total_lines": total_lines,
        "truncated": truncated,
        "content": sliced,
    }


def _run_json_script(script_path: Path, args: list[str], *, timeout: float = 30.0) -> tuple[int, dict[str, Any]]:
    """以本机科学计算 Python 独立子进程执行内置 Nature-Figure 审计脚本并解析 JSON 报告。"""
    py_bin = str(get_settings().science_python or sys.executable)
    if not Path(py_bin).is_file():
        py_bin = sys.executable
    proc = subprocess.run(
        [py_bin, "-B", str(script_path), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        check=False,
    )
    stdout = (proc.stdout or "").strip()
    parsed: dict[str, Any] = {}
    if stdout:
        try:
            parsed = json.loads(stdout)
        except Exception:
            # 某些环境下可能混入前缀输出，尝试截取最后一个 JSON 对象
            brace = stdout.find("{")
            if brace >= 0:
                try:
                    parsed = json.loads(stdout[brace:])
                except Exception:
                    parsed = {"raw_stdout": stdout[:1000]}
            else:
                parsed = {"raw_stdout": stdout[:1000]}
    if proc.stderr and not parsed:
        parsed["stderr"] = proc.stderr.strip()[:1000]
    parsed.setdefault("returncode", proc.returncode)
    return proc.returncode, parsed


def run_nature_figure_audit(
    *,
    pdf_path: str = "",
    source_py_path: str = "",
    minimum_pt: float = 5.0,
    strict_collisions: bool = False,
) -> dict[str, Any]:
    """L4 确定性 Nature-Figure 成图质量门禁：联动执行源码预检、PDF 字号底线审计与 PyMuPDF 几何碰撞审计。"""
    scripts_dir = get_nature_figure_scripts_dir()
    blocking_issues: list[str] = []
    warnings: list[str] = []
    source_report: Optional[dict[str, Any]] = None
    pdf_text_report: Optional[dict[str, Any]] = None
    collision_report: Optional[dict[str, Any]] = None

    if not pdf_path.strip() and not source_py_path.strip():
        return {
            "status": "error",
            "overall_passed": False,
            "message": "请至少提供 exported pdf_path 或 source_py_path 之一进行 Nature-Figure 审计。",
        }

    # 1. 静态源码预检（validate_figure.py）
    if source_py_path.strip():
        resolved_src = resolve_local_readable_path(source_py_path.strip())
        if not resolved_src.is_file():
            blocking_issues.append(f"绘图源码文件不存在：{source_py_path}")
        else:
            rc, rep = _run_json_script(
                scripts_dir / "validate_figure.py",
                [str(resolved_src), "--json"],
            )
            source_report = rep
            counts = rep.get("counts") if isinstance(rep.get("counts"), dict) else {}
            fail_n = int(counts.get("FAIL", 0) or 0)
            warn_n = int(counts.get("WARN", 0) or 0)
            if fail_n > 0 or rc == 1:
                for item in rep.get("findings") or []:
                    if isinstance(item, dict) and item.get("level") == "FAIL":
                        blocking_issues.append(f"[源码预检 FAIL] {item.get('check_id')}: {item.get('message')}")
                if not any("[源码预检 FAIL]" in b for b in blocking_issues):
                    blocking_issues.append(f"[源码预检 FAIL] validate_figure 返回码 {rc}，存在 {fail_n} 项阻塞问题。")
            if warn_n > 0:
                for item in rep.get("findings") or []:
                    if isinstance(item, dict) and item.get("level") == "WARN":
                        warnings.append(f"[源码预检 WARN] {item.get('check_id')}: {item.get('message')}")

    # 2. PDF 渲染字号底线（audit_pdf_text.py）+ PyMuPDF 几何碰撞审计（audit_figure_collisions.py）
    if pdf_path.strip():
        resolved_pdf = resolve_local_readable_path(pdf_path.strip())
        if not resolved_pdf.is_file():
            blocking_issues.append(f"导出 PDF 文件不存在：{pdf_path}")
        else:
            min_pt = max(1.0, float(minimum_pt))
            rc_t, rep_t = _run_json_script(
                scripts_dir / "audit_pdf_text.py",
                [str(resolved_pdf), "--min-pt", f"{min_pt:.2f}", "--json"],
            )
            pdf_text_report = rep_t
            below_cnt = int(rep_t.get("below_minimum_count", 0) or 0)
            min_found = rep_t.get("minimum_found_pt")
            if below_cnt > 0 or rc_t == 1:
                blocking_issues.append(
                    f"[PDF 字号底线 FAIL] 检测到 {below_cnt} 处文本字号低于 {min_pt:.1f} pt（最小实测 {min_found} pt），"
                    "请放大坐标轴标签、图例或上下标字号后重导。"
                )
            elif rep_t.get("auditable") is False:
                warnings.append("[PDF 字号底线 WARN] 未在 PDF 内容流中检测到可审计的 Tf 文本操作符（可能文本被转为了路径，请确认 pdf.fonttype=42）。")

            col_args = [str(resolved_pdf), "--json"]
            if strict_collisions:
                col_args.append("--strict")
            rc_c, rep_c = _run_json_script(
                scripts_dir / "audit_figure_collisions.py",
                col_args,
            )
            collision_report = rep_c
            c_counts = rep_c.get("counts") if isinstance(rep_c.get("counts"), dict) else {}
            c_fail = int(c_counts.get("FAIL", 0) or 0)
            c_warn = int(c_counts.get("WARN", 0) or 0)
            c_verdict = str(rep_c.get("verdict") or "")
            if c_fail > 0 or rc_c == 1 or c_verdict == "FIX BEFORE DELIVERY":
                for f_item in (rep_c.get("findings") or [])[:8]:
                    if isinstance(f_item, dict) and f_item.get("severity") == "FAIL":
                        blocking_issues.append(
                            f"[几何碰撞 FAIL] {f_item.get('kind')}: {f_item.get('message')}"
                        )
                if not any("[几何碰撞 FAIL]" in b for b in blocking_issues):
                    blocking_issues.append(f"[几何碰撞 FAIL] 检测到 {c_fail} 处文本重叠/穿线/裁切问题，需修复后重导。")
            elif rc_c == 2 or c_verdict == "NOT AUDITABLE":
                warnings.append(f"[几何碰撞 WARN] 碰撞审计未完成（{rep_c.get('error') or 'NOT AUDITABLE'}）。")
            if c_warn > 0:
                warnings.append(f"[几何碰撞 WARN] 发现 {c_warn} 处文本与填充块/栅格部分重叠，请在最终尺寸下目视确认是否属合理标注。")

    overall_passed = len(blocking_issues) == 0
    return {
        "status": "ok",
        "overall_passed": overall_passed,
        "verdict": "PASS" if overall_passed else "FIX BEFORE DELIVERY",
        "blocking_issues": blocking_issues,
        "warnings": warnings,
        "source_preflight": source_report,
        "pdf_text_audit": pdf_text_report,
        "collision_audit": collision_report,
        "scripts_dir": str(scripts_dir),
    }


@function_tool(strict_mode=False)
def list_nature_figure_resources() -> str:
    """查看内置 Nature-Figure 科研数据可视化技能包的全部正文、按需 references 参考文档与可执行 scripts 清单。"""
    root = get_nature_figure_root()
    scripts_dir = get_nature_figure_scripts_dir()
    scripts = sorted(p.name for p in scripts_dir.iterdir() if p.is_file()) if scripts_dir.is_dir() else []
    refs = [
        {
            "ref_id": e["ref_id"],
            "layer": e["layer"],
            "rel_path": e["rel_path"],
            "summary": e["summary"],
            "exists": (root / str(e["rel_path"])).is_file(),
        }
        for e in NATURE_FIGURE_REF_CATALOG
    ]
    return json.dumps(
        {
            "status": "ok",
            "skill_root": str(root),
            "scripts_dir": str(scripts_dir),
            "default_palette": NATURE_FIGURE_PALETTE,
            "references": refs,
            "scripts": scripts,
        },
        ensure_ascii=False,
        indent=2,
    )


@function_tool(strict_mode=False)
def load_nature_figure_guide(
    ctx: RunContextWrapper[Any],
    section: str = "skill",
    start_line: int = 1,
    end_line: Optional[int] = None,
) -> str:
    """按需加载内置 Nature-Figure 技能包的 L2 正文（section='skill'）或指定 L3 参考细则（如 'api'/'multipanel'/'common-patterns'/'chart-types'/'qa-contract'/'figure-legend-conventions'）。

    Args:
        section: 要读取的章节或参考名称（默认 'skill'；可传 api、multipanel、figure-contract、design-theory、common-patterns、chart-types、qa-contract、legend、template-catalog、tutorials、r-workflow 等）。
        start_line: 可选起始行号（1-indexed，用于超长文档分段阅读）。
        end_line: 可选结束行号（含）。
    """
    res = read_nature_figure_section(section, start_line=start_line, end_line=end_line)
    state = getattr(ctx, "context", None) if ctx is not None else None
    if state is not None and res.get("status") == "ok":
        rid = str(res["ref_id"])
        loaded = list(getattr(state, "loaded_nature_figure_refs", []) or [])
        if rid not in loaded:
            loaded.append(rid)
            state.loaded_nature_figure_refs = loaded
    return json.dumps(res, ensure_ascii=False, indent=2)


@function_tool(strict_mode=False)
def audit_nature_figure(
    pdf_path: str = "",
    source_py_path: str = "",
    minimum_pt: float = 5.0,
    strict_collisions: bool = False,
) -> str:
    """运行 Nature-Figure 四道确定性成图质量门禁：源码静态预检（validate_figure）+ PDF 渲染字号底线（>= 5 pt）+ PyMuPDF 几何碰撞检测（文字重叠/曲线穿字/裁切）。

    Args:
        pdf_path: 已导出的矢量 PDF 科研图件路径。
        source_py_path: 可选绘图 Python 源码路径（用于同步检查 svg.fonttype='none'、pdf.fonttype=42、无衬线字体等源码规范）。
        minimum_pt: PDF 最低允许渲染字号（pt，默认 5.0 pt，严守 Nature 期刊底线）。
        strict_collisions: 若为 True，把碰撞 WARN 也视为阻塞项。
    """
    res = run_nature_figure_audit(
        pdf_path=pdf_path,
        source_py_path=source_py_path,
        minimum_pt=minimum_pt,
        strict_collisions=strict_collisions,
    )
    return json.dumps(res, ensure_ascii=False, indent=2)
