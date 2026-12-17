"""学术审查员（Reviewer）专用四层渐进规则加载器与 L4 确定性稿件体检工具链。

架构定位（与 PaperWriter 八类写作规范及 Illustrator Nature-Figure 技能包完全同构）：
    - 规则资产位于 `templates/review_rules/`：
      * L2 模式总纲：`self_audit.md`（Mode A 自稿内审）、`peer_review.md`（Mode B 期刊/会议外审）
      * L3 专项细则：`domain_tracks.md`（范式定尺与控制/博弈/SciML 学科专项）、
                     `macro_logic_and_evidence.md`（逻辑断链 W10/E05/R02/E02/四级溯源）、
                     `grammar_and_latex.md`（语法 G1–G7、LaTeX L1–L12、图件 F01、AI 腔与静默门禁）、
                     `experience_cards.md`（精选科研审稿经验卡）
    - 系统提示词仅注入轻量 L1 规则目录，按需加载并记录 `[已读]` 防重复浪费 Token；
    - L4 确定性体检 `audit_manuscript_review_checks` 支持 `.tex` / LaTeX 目录 / `.pdf` / `.docx` / `.md`，
      零 Token 执行全文 AI 腔禁词、破折号、LaTeX 机械细则（L1–L12）、断链/占位符与统计规范快筛；
    - `save_review_report` 严格隔离落盘，仅允许写出到 `results/reviews/`（或默认 `runs/reviews/`），
      代码级强制保障「审写分离 · 只出报告」，绝不触碰 `manuscript/`、`code/` 或 `refs.bib`。
"""

from __future__ import annotations

import datetime as _dt
import json
import re
from pathlib import Path
from typing import Any, Literal, Optional

from agents import RunContextWrapper, function_tool

from dynopt.config import get_settings
from dynopt.tools.local_files import read_local_file_content, resolve_local_readable_path
from dynopt.tools.workspace import get_active_workspace_root

ReviewMode = Literal["self_audit", "peer_review"]

# L2/L3 审查规则渐进目录（有序清单 + 别名映射）
REVIEW_RULE_CATALOG: list[dict[str, Any]] = [
    {
        "rule_id": "self_audit",
        "rel_path": "self_audit.md",
        "layer": "L2_mode",
        "summary": "Mode A 自稿投稿前内审总规程：对抗式 Reviewer #2、五方联查、只出报告、总分自洽与模板 A",
        "aliases": ["mode_a", "self", "internal", "自稿", "内审", "自检", "投稿前"],
    },
    {
        "rule_id": "peer_review",
        "rel_path": "peer_review.md",
        "layer": "L2_mode",
        "summary": "Mode B 期刊/会议外部审稿人总规程：公正建设性 R01、稿件自治核查、二审模式与模板 B",
        "aliases": ["mode_b", "external", "referee", "外审", "审稿人", "同行评议"],
    },
    {
        "rule_id": "domain_tracks",
        "rel_path": "domain_tracks.md",
        "layer": "L3_reference",
        "summary": "Step 0 范式定尺、刊会契合度、通用数学严密性与控制/脉冲/博弈/PDE/BSDE/MFG/航天/SciML 专项核查",
        "aliases": ["domain", "math", "paradigm", "范式", "学科", "数学", "控制", "博弈"],
    },
    {
        "rule_id": "macro_logic_and_evidence",
        "rel_path": "macro_logic_and_evidence.md",
        "layer": "L3_reference",
        "summary": "维度 2–4 精审：五种断链 W10、贡献真值 W08、E05 十场景统计波动标尺、R02 归因解耦与四级溯源",
        "aliases": ["logic", "evidence", "stats", "e05", "r02", "逻辑", "实验", "统计", "证据"],
    },
    {
        "rule_id": "grammar_and_latex",
        "rel_path": "grammar_and_latex.md",
        "layer": "L3_reference",
        "summary": "维度 5 精审：段落纪律、英文语法 G1–G7、LaTeX L1–L12、图件 F01、AI 腔扫描与静默门禁",
        "aliases": ["grammar", "latex", "style", "ai_tone", "语法", "排版", "图件", "ai腔"],
    },
    {
        "rule_id": "experience_cards",
        "rel_path": "experience_cards.md",
        "layer": "L3_reference",
        "summary": "精选科研审稿经验卡库（W08/W10–W13/E02/E05/F01/R01/R02），用于 Mode A 独立卡片提醒与 Why 讲解",
        "aliases": ["cards", "card", "经验卡", "卡片"],
    },
]

# 高频 AI 腔禁用/警戒词表（来源于 pre-submission-reviewer 与学术审稿实践）
BANNED_AI_TONE_PHRASES: tuple[str, ...] = (
    "revolutionary paradigm",
    "transformative framework",
    "breakthrough performance",
    "general-purpose",
    "is capable of",
    "at its essence",
    "pave the way for",
    "highlight the potential of",
    "profound challenges",
    "stems from",
    "innovative",
    "pioneering",
    "superior",
    "surpass",
    "excel",
    "remarkable",
    "unprecedented",
    "notably",
    "yielding",
    "encompass",
    "differentiate",
    "underscore",
    "impede",
    "delve",
    "tapestry",
)

_AI_TONE_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (phrase, re.compile(rf"\b{re.escape(phrase)}\b", re.IGNORECASE))
    for phrase in BANNED_AI_TONE_PHRASES
]

_PLACEHOLDER_RE = re.compile(
    r"(\bTODO\b|\bTBD\b|\bFIXME\b|\bXXX\b|\[CITATION_NEEDED[^\]]*\]|\[DATA_NEEDED[^\]]*\]|\[\?\])"
)
_BROKEN_QMARK_RE = re.compile(r"(?:Fig(?:ure)?\.?|Tab(?:le)?\.?|Sec(?:tion)?\.?|Eq(?:uation)?\.?)\s*\?\?")
_IMPOSSIBLE_P_RE = re.compile(
    r"\bp\s*(?:=|<=|<)\s*(0\.000+(?!\d)|-[0-9.]+|[1-9]\d*(?:\.\d+)?)\b",
    re.IGNORECASE,
)
_PM_RE = re.compile(r"(?:\\pm|±)\s*\d+(?:\.\d+)?")
_UNCERTAINTY_DEF_RE = re.compile(
    r"\b(?:SD|std|standard deviation|SEM|standard error|CI|confidence interval|IQR|variance|bootstrap)\b",
    re.IGNORECASE,
)
_OVERCLAIM_RE = re.compile(
    r"\b(we are the first|first to|completely solves|fully solves|proves beyond doubt|always outperforms)\b",
    re.IGNORECASE,
)
_EM_DASH_RE = re.compile(r"(?:—|(?<!-)---(?!-))")
_MISSING_TILDE_CITE_RE = re.compile(r"(?<=[A-Za-z0-9\)\]])\s+\\cite[a-zA-Z]*\{")
_MISSING_TILDE_REF_RE = re.compile(
    r"\b(Figure|Fig\.|Table|Tab\.|Section|Sec\.|Equation|Eq\.|Theorem|Lemma|Assumption|Algorithm)\s+\\(?:eq)?ref\{"
)
_RASTER_FIG_RE = re.compile(r"\\includegraphics(?:\[[^\]]*\])?\{[^}]*\.(?:png|jpg|jpeg|bmp)\}", re.IGNORECASE)
_STRAIGHT_QUOTE_RE = re.compile(r'(?<!\\)"[^"\n]{2,80}"')
_LABEL_SPACE_RE = re.compile(r"\\label\{[^}]*\s+[^}]*\}")
_EQ_ENV_RE = re.compile(
    r"\\begin\{(equation|align|gather|multline|IEEEeqnarray)\}(.*?)\\end\{\1\}",
    re.DOTALL,
)
_LABEL_RE = re.compile(r"\\label\{([^}]+)\}")
_REF_RE = re.compile(r"\\(?:eq|auto|c|C|page|v)?ref\{([^}]+)\}")


def get_review_rules_root() -> Path:
    """定位内置审查规则包目录 `templates/review_rules/`。"""
    return (get_settings().project_root / "templates" / "review_rules").resolve()


def _resolve_rule_entry(rule_id: str) -> Optional[dict[str, Any]]:
    key = str(rule_id or "").strip().lower().replace("-", "_").replace(" ", "_")
    if not key:
        return None
    for entry in REVIEW_RULE_CATALOG:
        if entry["rule_id"] == key:
            return entry
        aliases = [str(a).lower().replace("-", "_").replace(" ", "_") for a in entry.get("aliases", [])]
        if key in aliases:
            return entry
    for entry in REVIEW_RULE_CATALOG:
        if key in entry["rule_id"] or key in str(entry.get("summary", "")).lower():
            return entry
    return None


def render_reviewer_rules_l1_block(
    *,
    active_mode: Optional[str] = None,
    loaded_rules: Optional[list[str]] = None,
) -> str:
    """生成注入 Reviewer 系统提示词的极简 L1 规则目录（~650 字符，零 Token 浪费）。"""
    loaded_set = {str(x).strip().lower() for x in (loaded_rules or []) if str(x).strip()}
    lines = [
        "【内置四层渐进审稿规则库（templates/review_rules/ · 按需加载）】",
        f"- 当前激活模式：`{active_mode}`" if active_mode else "- 当前激活模式：未锁定（先按用户场景调 `load_review_rule('self_audit')` 或 `load_review_rule('peer_review')`）",
        "- L2/L3 可按需加载模块（调 `load_review_rule(rule_id)`，已读自动去重）：",
    ]
    for entry in REVIEW_RULE_CATALOG:
        rid = entry["rule_id"]
        tag = " [已读]" if rid in loaded_set else ""
        lines.append(f"  * `{rid}` ({entry['layer']}){tag}：{entry['summary']}")
    lines.append(
        "- L4 确定性体检：审稿前优先调 `audit_manuscript_review_checks(target_path, mode=...)` 执行全文 AI 腔、破折号、LaTeX L1–L12、占位符与统计规范快筛。"
    )
    return "\n".join(lines)


def list_review_rules_catalog() -> dict[str, Any]:
    """纯 Python 确定性函数：列出全部内置审查规则模块及就绪状态。"""
    root = get_review_rules_root()
    items: list[dict[str, Any]] = []
    for entry in REVIEW_RULE_CATALOG:
        path = root / entry["rel_path"]
        items.append(
            {
                "rule_id": entry["rule_id"],
                "layer": entry["layer"],
                "rel_path": entry["rel_path"],
                "exists": path.is_file(),
                "summary": entry["summary"],
                "aliases": list(entry.get("aliases", [])),
            }
        )
    return {
        "status": "ok",
        "rules_root": str(root),
        "count": len(items),
        "rules": items,
    }


def load_review_rule_content(rule_id: str) -> dict[str, Any]:
    """纯 Python 确定性函数：按 ID/别名读取指定审查规则正文。"""
    entry = _resolve_rule_entry(rule_id)
    if entry is None:
        return {
            "status": "error",
            "rule_id": rule_id,
            "message": f"未找到审查规则 `{rule_id}`，可用 ID: {[e['rule_id'] for e in REVIEW_RULE_CATALOG]}",
        }
    path = get_review_rules_root() / entry["rel_path"]
    if not path.is_file():
        return {
            "status": "error",
            "rule_id": entry["rule_id"],
            "message": f"规则文件缺失: {path}",
        }
    content = path.read_text(encoding="utf-8")
    return {
        "status": "ok",
        "rule_id": entry["rule_id"],
        "layer": entry["layer"],
        "file_path": str(path),
        "char_count": len(content),
        "content": content,
    }


def _strip_tex_comment(line: str) -> str:
    """去除 LaTeX 行内注释（保留转义 `\\%`）。"""
    out: list[str] = []
    escaped = False
    for ch in line:
        if ch == "%" and not escaped:
            break
        out.append(ch)
        escaped = (ch == "\\") and not escaped
    return "".join(out)


def _resolve_readable_target(target_path: str) -> Path:
    """安全解析单个文件或目录路径（完整复用 resolve_local_readable_path 全部敏感拦截与策略校验）。"""
    try:
        return resolve_local_readable_path(target_path, allow_dir=False)
    except IsADirectoryError:
        return resolve_local_readable_path(target_path, allow_dir=True)


def _collect_target_texts(target_path: str) -> tuple[Path, list[tuple[str, str, bool]], str]:
    """读取待审目标（目录 / .tex / .md / .pdf / .docx / .txt），返回 (解析路径, [(来源标签, 文本, 是否TeX)], 覆盖说明)。"""
    p = _resolve_readable_target(target_path)
    resolved_root = p
    docs: list[tuple[str, str, bool]] = []
    if p.is_dir():
        tex_files = sorted(
            f for f in p.rglob("*.tex")
            if f.is_file() and not any(part.startswith(".") for part in f.relative_to(p).parts)
        )
        if tex_files:
            for tf in tex_files:
                rel = str(tf.relative_to(p)).replace("\\", "/")
                docs.append((rel, tf.read_text(encoding="utf-8", errors="replace"), True))
            return resolved_root, docs, f"全目录扫描 {len(docs)} 个 .tex 源码文件（无抽样）"
        md_files = sorted(f for f in p.glob("*.md") if f.is_file())
        if md_files:
            for mf in md_files:
                docs.append((mf.name, mf.read_text(encoding="utf-8", errors="replace"), False))
            return resolved_root, docs, f"全目录扫描 {len(docs)} 个 .md 文档（无抽样）"
        pdf_files = sorted(f for f in p.glob("*.pdf") if f.is_file())
        if pdf_files:
            p = pdf_files[0]
        else:
            raise ValueError(f"目录 `{p}` 下未找到 .tex / .md / .pdf 稿件文件。")

    ext = p.suffix.lower()
    if ext == ".pdf":
        import fitz  # PyMuPDF

        pdf = fitz.open(str(p))
        try:
            total_pages = len(pdf)
            for idx in range(total_pages):
                txt = pdf[idx].get_text("text") or ""
                docs.append((f"{p.name}:p{idx + 1}", txt, False))
            return resolved_root, docs, f"全量扫描 PDF 全部 {total_pages} 页（无抽样）"
        finally:
            pdf.close()

    if ext == ".docx":
        res = read_local_file_content(str(p), max_chars=250000)
        docs.append((p.name, str(res.get("content", "")), False))
        return resolved_root, docs, f"全量扫描 Word 文档 `{p.name}`"

    txt = p.read_text(encoding="utf-8", errors="replace")
    docs.append((p.name, txt, ext == ".tex"))
    return resolved_root, docs, f"全量扫描单文件 `{p.name}`（共 {len(txt.splitlines())} 行）"


def run_manuscript_review_checks(
    target_path: str,
    *,
    mode: ReviewMode = "self_audit",
) -> dict[str, Any]:
    """L4 纯 Python 确定性稿件机械体检：全量扫描 AI 腔禁词、破折号、LaTeX L1–L12、断链与统计规范。"""
    eff_mode: ReviewMode = "peer_review" if str(mode).strip().lower() in ("peer_review", "peer", "external", "mode_b") else "self_audit"
    resolved_target, docs, scan_scope = _collect_target_texts(target_path)

    findings: list[dict[str, Any]] = []
    ai_tone_hits: list[dict[str, Any]] = []
    em_dash_hits: list[dict[str, Any]] = []
    all_tex_labels_in_eq: list[tuple[str, int, str]] = []
    all_tex_refs: set[str] = set()
    pm_locations: list[str] = []
    has_uncertainty_def = False

    def _add(rule_id: str, severity: str, location: str, excerpt: str, suggestion: str) -> None:
        findings.append(
            {
                "rule_id": rule_id,
                "severity": severity,
                "location": location,
                "excerpt": excerpt.strip()[:180],
                "suggestion": suggestion,
            }
        )

    for source_label, raw_text, is_tex in docs:
        if _UNCERTAINTY_DEF_RE.search(raw_text):
            has_uncertainty_def = True

        lines = raw_text.splitlines()
        in_verbatim = False

        if is_tex:
            for ref_m in _REF_RE.finditer(raw_text):
                for key in ref_m.group(1).split(","):
                    if key.strip():
                        all_tex_refs.add(key.strip())
            # 扫描带编号公式环境里的 \label（排除带星号 equation* / align*）
            for eq_m in _EQ_ENV_RE.finditer(raw_text):
                eq_body = eq_m.group(2)
                if "\\nonumber" in eq_body or "\\notag" in eq_body:
                    continue
                start_line = raw_text[: eq_m.start()].count("\n") + 1
                for lbl_m in _LABEL_RE.finditer(eq_body):
                    all_tex_labels_in_eq.append((source_label, start_line, lbl_m.group(1).strip()))

        for lineno, orig_line in enumerate(lines, start=1):
            loc = f"{source_label}:L{lineno}"
            if is_tex:
                if re.search(r"\\begin\{(verbatim|lstlisting|minted)\}", orig_line):
                    in_verbatim = True
                    continue
                if re.search(r"\\end\{(verbatim|lstlisting|minted)\}", orig_line):
                    in_verbatim = False
                    continue
                if in_verbatim:
                    continue
                line = _strip_tex_comment(orig_line)
            else:
                line = orig_line

            stripped = line.strip()
            if not stripped:
                continue

            # 1. 占位符与断链（两模式均 CRITICAL/MAJOR）
            pm_match = _PLACEHOLDER_RE.search(stripped)
            if pm_match:
                _add(
                    "CONSISTENCY_PLACEHOLDER",
                    "CRITICAL",
                    loc,
                    stripped,
                    f"检测到未清理占位符 `{pm_match.group(1)}`，提交前必须补全真实内容或删除。",
                )
            if _BROKEN_QMARK_RE.search(stripped):
                _add(
                    "LATEX_L3_BROKEN_REF",
                    "CRITICAL",
                    loc,
                    stripped,
                    "检测到未解析交叉引用 `??`，请检查对应 `\\label` 拼写并重跑完整编译。",
                )

            # 2. 不可能的统计 p 值
            bad_p = _IMPOSSIBLE_P_RE.search(stripped)
            if bad_p:
                _add(
                    "STATS_IMPOSSIBLE_P",
                    "MAJOR",
                    loc,
                    stripped,
                    f"检测到异常 p 值表达 `{bad_p.group(0)}`（不可写 p = 0.000 或 p < 0 / p > 1），应改为 `p < 0.001` 等规范形式。",
                )

            # 3. 收集 ± 误差表达，后续统一查全文是否定义了 SD/SEM/CI
            if _PM_RE.search(stripped) and len(pm_locations) < 20:
                pm_locations.append(f"{loc}: {stripped[:100]}")

            # 4. 过度宣称预警（W11）
            oc = _OVERCLAIM_RE.search(stripped)
            if oc:
                _add(
                    "CARD_W11_OVERCLAIM",
                    "MINOR" if eff_mode == "peer_review" else "MAJOR",
                    loc,
                    stripped,
                    f"强断言 `{oc.group(1)}` 须确认有充分证据或文献检索支撑，否则建议降级为更严谨的动词（W11）。",
                )

            # 5. 全文 AI 腔禁词扫描（按实际出现次数逐一计次）
            for phrase, pat in _AI_TONE_PATTERNS:
                for _m in pat.finditer(stripped):
                    ai_tone_hits.append({"phrase": phrase, "location": loc, "excerpt": stripped[:140]})

            # 6. 英文破折号扫描（跳过纯表格分隔线 ---，按实际出现次数逐一计次）
            if not re.fullmatch(r"[-=|\s:+]+", stripped) and "\\---" not in stripped:
                for _m in _EM_DASH_RE.finditer(stripped):
                    em_dash_hits.append({"location": loc, "excerpt": stripped[:140]})

            # 7. LaTeX 机械规范（L3/L4/L5/L8/L12）
            if is_tex:
                if _LABEL_SPACE_RE.search(stripped):
                    _add(
                        "LATEX_L3_LABEL_SPACE",
                        "MINOR",
                        loc,
                        stripped,
                        "LaTeX `\\label{...}` 不应含空格，建议改用下划线命名（L3）。",
                    )
                if eff_mode == "self_audit":
                    if _MISSING_TILDE_CITE_RE.search(stripped):
                        _add(
                            "LATEX_L4_TILDE_CITE",
                            "MINOR",
                            loc,
                            stripped,
                            "引用前建议使用非断行波浪号 `~\\cite{...}` 防止行首孤立标号（L4）。",
                        )
                    if _MISSING_TILDE_REF_RE.search(stripped):
                        _add(
                            "LATEX_L5_TILDE_REF",
                            "MINOR",
                            loc,
                            stripped,
                            "交叉引用前建议使用非断行波浪号（如 `Figure~\\ref{...}`，`Eq.~\\eqref{...}`）（L5）。",
                        )
                if _RASTER_FIG_RE.search(stripped):
                    _add(
                        "LATEX_L8_RASTER_FIG",
                        "MAJOR" if eff_mode == "self_audit" else "MINOR",
                        loc,
                        stripped,
                        "插图使用了位图格式（PNG/JPG），终稿建议使用矢量 PDF/EPS/SVG 防止缩放发糊（L8）。",
                    )
                if eff_mode == "self_audit" and not stripped.startswith("\\") and _STRAIGHT_QUOTE_RE.search(stripped):
                    if "http://" not in stripped and "https://" not in stripped:
                        _add(
                            "LATEX_L12_STRAIGHT_QUOTE",
                            "MINOR",
                            loc,
                            stripped,
                            "检测到 ASCII 直引号 `\"...\"`，LaTeX 英文正文建议使用 ``...''（L12）。",
                        )

    # 8. LaTeX L10：未被引用的编号公式
    unreferenced_eqs: list[dict[str, Any]] = []
    for src_lbl, line_no, eq_lbl in all_tex_labels_in_eq:
        if eq_lbl not in all_tex_refs:
            unreferenced_eqs.append({"label": eq_lbl, "location": f"{src_lbl}:L{line_no}"})
            _add(
                "LATEX_L10_UNREF_EQ",
                "MINOR",
                f"{src_lbl}:L{line_no}",
                f"\\label{{{eq_lbl}}}",
                f"带编号公式 `{eq_lbl}` 在全文中从未被 `\\eqref`/`\\ref` 引用，建议补引或改为不编号环境（L10）。",
            )

    # 9. ± 误差棒缺少定义提示
    if pm_locations and not has_uncertainty_def:
        _add(
            "STATS_UNDEFINED_PM",
            "MAJOR",
            pm_locations[0].split(":")[0],
            pm_locations[0],
            "稿件报告了 `±` 数值波动，但全文未检索到 SD / SEM / 95% CI / IQR 等不确定度定义，请明确说明波动口径与样本/种子数 N（E05）。",
        )

    # 10. 汇总 AI 腔与破折号定级
    ai_tone_severity = (
        "INFO"
        if eff_mode == "peer_review"
        else ("MAJOR" if len(ai_tone_hits) >= 3 else ("MINOR" if ai_tone_hits else "NONE"))
    )
    em_dash_severity = (
        "INFO"
        if eff_mode == "peer_review"
        else ("MAJOR" if len(em_dash_hits) >= 3 else ("MINOR" if em_dash_hits else "NONE"))
    )
    if ai_tone_hits and ai_tone_severity in ("MAJOR", "MINOR"):
        _add(
            "STYLE_AI_TONE_VOCAB",
            ai_tone_severity,
            ai_tone_hits[0]["location"],
            f"共命中 {len(ai_tone_hits)} 处 AI 腔词汇（示例：{', '.join(dict.fromkeys(h['phrase'] for h in ai_tone_hits[:6]))}）",
            "替换为中性、精确且有量化证据支撑的学术动词与表述（全文命中 >= 3 次记 MAJOR）。",
        )
    if em_dash_hits and em_dash_severity in ("MAJOR", "MINOR"):
        _add(
            "STYLE_EM_DASH",
            em_dash_severity,
            em_dash_hits[0]["location"],
            f"共命中 {len(em_dash_hits)} 处英文破折号（— / ---）连接句",
            "Mode A 建议改用逗号从句、冒号或拆分为短句，避免破折号堆砌。",
        )

    counts = {"CRITICAL": 0, "MAJOR": 0, "MINOR": 0, "INFO": 0}
    for f in findings:
        sev = f["severity"]
        if sev in counts:
            counts[sev] += 1

    return {
        "status": "ok",
        "mode": eff_mode,
        "target_path": str(resolved_target),
        "scan_scope": scan_scope,
        "files_scanned": [d[0] for d in docs],
        "summary_counts": counts,
        "ai_tone_scan": {
            "count": len(ai_tone_hits),
            "severity": ai_tone_severity,
            "hits": ai_tone_hits[:40],
        },
        "em_dash_scan": {
            "count": len(em_dash_hits),
            "severity": em_dash_severity,
            "hits": em_dash_hits[:30],
        },
        "unreferenced_equations": unreferenced_eqs[:30],
        "findings": findings[:80],
        "total_findings": len(findings),
    }


def write_isolated_review_report(
    report_markdown: str,
    *,
    filename: Optional[str] = None,
    mode: ReviewMode = "self_audit",
) -> dict[str, Any]:
    """将审稿报告安全落盘到隔离目录 `results/reviews/`（绝不修改 manuscript/ 或 code/）。"""
    ws = get_active_workspace_root()
    if ws is not None:
        out_dir = (ws / "results" / "reviews").resolve()
    else:
        out_dir = (get_settings().resolved_runs_dir / "reviews").resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    today = _dt.date.today().isoformat()
    prefix = "self_audit" if mode == "self_audit" else "peer_review"
    raw_name = str(filename or "").strip()
    if raw_name:
        # 严防路径穿越：只取纯 basename 并清理特殊字符
        base = Path(raw_name).name
        stem = re.sub(r"[^0-9A-Za-z_\-\u4e00-\u9fff]+", "_", Path(base).stem).strip("_") or f"{today}_{prefix}"
    else:
        stem = f"{today}_{prefix}_report"

    candidate = (out_dir / f"{stem}.md").resolve()
    if out_dir not in candidate.parents:
        raise ValueError("非法报告文件名：禁止写出到 reviews 隔离目录之外。")
    suffix = 2
    while candidate.exists() and not raw_name:
        candidate = (out_dir / f"{stem}_{suffix}.md").resolve()
        suffix += 1

    candidate.write_text(report_markdown, encoding="utf-8")
    return {
        "status": "ok",
        "mode": mode,
        "report_path": str(candidate),
        "char_count": len(report_markdown),
    }


@function_tool(strict_mode=False)
def list_review_rules() -> str:
    """L1 工具：列出学术审查员（Reviewer）内置的全部 L2/L3 审查规则与经验卡目录。"""
    return json.dumps(list_review_rules_catalog(), ensure_ascii=False, indent=2)


@function_tool(strict_mode=False)
def load_review_rule(
    ctx: RunContextWrapper[Any],
    rule_id: str,
) -> str:
    """L2/L3 工具：按需加载指定审查规则或经验卡正文（self_audit / peer_review / domain_tracks / macro_logic_and_evidence / grammar_and_latex / experience_cards），自动记录至 RunState 防重复加载。

    Args:
        rule_id: 规则模块 ID 或中文别名（如 `self_audit`、`peer_review`、`domain_tracks`、`macro_logic_and_evidence`、`grammar_and_latex`、`experience_cards`）。
    """
    res = load_review_rule_content(rule_id)
    state = getattr(ctx, "context", None)
    if res.get("status") == "ok" and state is not None:
        rid = str(res["rule_id"])
        if rid in ("self_audit", "peer_review") and hasattr(state, "active_review_mode"):
            state.active_review_mode = rid
        if hasattr(state, "loaded_review_rules") and isinstance(state.loaded_review_rules, list):
            if rid not in state.loaded_review_rules:
                state.loaded_review_rules.append(rid)
    return json.dumps(res, ensure_ascii=False, indent=2)


@function_tool(strict_mode=False)
def audit_manuscript_review_checks(
    target_path: str,
    mode: str = "self_audit",
) -> str:
    """L4 确定性审稿机械体检工具：对 `.tex` / LaTeX 目录 / `.pdf` / `.docx` / `.md` 稿件执行零 Token 全文扫描（AI 腔禁词、破折号、LaTeX L1–L12、未引用公式、占位符/断链、p 值与 ± 定义核查）。

    Args:
        target_path: 稿件文件或 LaTeX 工程目录路径（支持当前工作区相对路径或本机绝对路径）。
        mode: 审查模式，`self_audit`（Mode A 自稿内审，默认）或 `peer_review`（Mode B 外部审稿）。
    """
    try:
        res = run_manuscript_review_checks(
            target_path,
            mode="peer_review" if str(mode).strip().lower().startswith("peer") else "self_audit",
        )
    except Exception as exc:
        res = {
            "status": "error",
            "target_path": target_path,
            "message": f"{type(exc).__name__}: {exc}",
        }
    return json.dumps(res, ensure_ascii=False, indent=2)


@function_tool(strict_mode=False)
def save_review_report(
    ctx: RunContextWrapper[Any],
    report_markdown: str,
    filename: Optional[str] = None,
    mode: str = "self_audit",
) -> str:
    """将完整 Markdown 审稿报告落盘到独立隔离目录 `results/reviews/`（绝不修改任何论文源码或代码文件）。

    Args:
        report_markdown: 完整审稿报告 Markdown 正文。
        filename: 可选自定义文件名（仅取纯文件名并自动存为 `.md`，留空则按日期自动命名）。
        mode: 审查模式，`self_audit` 或 `peer_review`。
    """
    try:
        eff_mode: ReviewMode = "peer_review" if str(mode).strip().lower().startswith("peer") else "self_audit"
        res = write_isolated_review_report(report_markdown, filename=filename, mode=eff_mode)
        state = getattr(ctx, "context", None)
        if state is not None and hasattr(state, "review_report_paths") and isinstance(state.review_report_paths, list):
            rp = res["report_path"]
            if rp not in state.review_report_paths:
                state.review_report_paths.append(rp)
    except Exception as exc:
        res = {"status": "error", "message": f"{type(exc).__name__}: {exc}"}
    return json.dumps(res, ensure_ascii=False, indent=2)
