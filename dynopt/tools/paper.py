"""科研论文撰写与排版专员 `PaperWriter` 专用确定性工具链（TeX Live 2026 + 四重防溢出与页数硬门禁）。

严格落地 README 第 6.5 节规定的 7 个 `@function_tool(strict_mode=False)` 工具：
    1. `collect_verified_evidence` —— 从 `RunState` 聚合已通过校验的公式、指标、图件与文献引用
    2. `export_rag_bibtex`         —— 从本地 `knowledge.sqlite` 导出真实 `refs.bib`，绝不编造文献
    3. `init_latex_project`        —— 按 `elsevier` / `ieee_journal` (10p) / `conference` (8p) 初始化模块化工程
    4. `write_tex_section`         —— 分节撰写或修订 `sections/<name>.tex`
    5. `compile_latex_pdf`         —— 调用本机 TeX Live 2026（强制禁用 `-shell-escape`），解析日志错误与 Overfull
    6. `audit_manuscript_pdf`      —— 四重确定性成稿审计（源码静态体裁/防作弊 lint + 日志 + PyMuPDF 几何 BBox 与页限 + 引用真值）
    7. `render_pdf_pages_preview`  —— 用 `fitz` 导出疑似溢出页或全稿高分 PNG 预览
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tarfile
from pathlib import Path
from typing import Any, Literal, Optional

import fitz  # PyMuPDF
from agents import RunContextWrapper, function_tool

from dynopt.config import get_settings
from dynopt.hitl import make_sdk_needs_approval_hook
from dynopt.knowledge.tools import get_default_knowledge_base
from dynopt.schemas import ManuscriptAuditReport

VenueType = Literal[
    "elsevier",
    "ieee_journal",
    "conference",
    "springer_lncs",
    "springer_nature",
    "mdpi",
    "arxiv",
    "acm",
    "siam",
    "aps_revtex",
    "nature",
    "aiaa",
    "neurips",
    "jmlr",
]

VENUE_CATALOG: dict[str, dict[str, Any]] = {
    "elsevier": {
        "publisher": "Elsevier",
        "display_name": "Elsevier 官方期刊模板 (elsarticle.cls)",
        "template_file": "elsevier_main.tex",
        "latex_class": "elsarticle [preprint,12pt,3p]",
        "bib_style": "elsarticle-num",
        "asset_dir": None,
        "official_source": "TeX Live 2026 官方 elsarticle.cls + elsarticle-num.bst",
        "max_pages": None,
        "caption_above_table": False,
        "typical_journals": [
            "Automatica",
            "Acta Astronautica",
            "Advances in Space Research",
            "Aerospace Science and Technology",
            "Journal of Computational Physics",
            "Systems & Control Letters",
            "Neural Networks",
        ],
        "notes": "Elsevier 官方 elsarticle.cls，含 frontmatter、highlights 与 keyword 块，无硬页数上限。",
    },
    "ieee_journal": {
        "publisher": "IEEE",
        "display_name": "IEEE 官方期刊双栏模板 (IEEEtran.cls journal)",
        "template_file": "ieee_journal_main.tex",
        "latex_class": "IEEEtran [journal]",
        "bib_style": "IEEEtran",
        "asset_dir": None,
        "official_source": "TeX Live 2026 官方 IEEEtran.cls + IEEEtran.bst",
        "max_pages": 10,
        "caption_above_table": True,
        "typical_journals": ["IEEE TAC", "IEEE TAES", "IEEE TNNLS", "IEEE TCST", "IEEE T-ASE"],
        "notes": "IEEE 官方 IEEEtran.cls 双栏 10 页硬门禁，表题 \\caption 必须置于表格上方。",
    },
    "conference": {
        "publisher": "IEEE / Control Conference",
        "display_name": "IEEE 官方会议双栏双盲模板 (IEEEtran.cls conference)",
        "template_file": "conference_main.tex",
        "latex_class": "IEEEtran [conference]",
        "bib_style": "IEEEtran",
        "asset_dir": None,
        "official_source": "TeX Live 2026 官方 IEEEtran.cls + IEEEtran.bst",
        "max_pages": 8,
        "caption_above_table": True,
        "typical_journals": ["IEEE CDC", "ACC", "IFAC", "ICRA / IROS"],
        "notes": "IEEE 官方会议双栏双盲匿名格式，8 页硬门禁，表题置上。",
    },
    "springer_lncs": {
        "publisher": "Springer",
        "display_name": "Springer LNCS 官方模板 (llncs.cls)",
        "template_file": "springer_lncs_main.tex",
        "latex_class": "llncs [runningheads]",
        "bib_style": "splncs04",
        "asset_dir": None,
        "official_source": "TeX Live 2026 官方 llncs.cls + splncs04.bst",
        "max_pages": 15,
        "caption_above_table": True,
        "typical_journals": ["LNCS", "ECML-PKDD", "MICCAI", "ECCV / CAV"],
        "notes": "调用 TeX Live 原生官方 llncs.cls + splncs04.bst，15 页上限，含 runningheads 与 \\keywords。",
    },
    "springer_nature": {
        "publisher": "Springer Nature",
        "display_name": "Springer Nature 官方投稿模板 (sn-jnl.cls v3.1)",
        "template_file": "springer_nature_main.tex",
        "latex_class": "sn-jnl [pdflatex,sn-mathphys-num]",
        "bib_style": "sn-mathphys-num",
        "asset_dir": "springer_nature",
        "official_source": "Springer Nature 官方发布 sn-jnl.cls v3.1 (Dec 2024) + sn-mathphys-num.bst",
        "max_pages": None,
        "caption_above_table": True,
        "typical_journals": [
            "Applied Mathematics & Optimization",
            "JOTA",
            "Mathematical Programming",
            "Nonlinear Dynamics",
            "Machine Learning",
            "Journal of Scientific Computing",
        ],
        "notes": "官方原版 sn-jnl.cls，内置 \\pacs[MSC Classification]、\\backmatter 与强制 Declarations 声明节。",
    },
    "mdpi": {
        "publisher": "MDPI",
        "display_name": "MDPI 官方投稿模板 (Definitions/mdpi.cls)",
        "template_file": "mdpi_main.tex",
        "latex_class": "Definitions/mdpi [mathematics,article,submit,moreauthors]",
        "bib_style": "Definitions/mdpi",
        "asset_dir": "mdpi",
        "official_source": "MDPI 官方发布 MDPI_template_ACS.zip (Definitions/mdpi.cls + Definitions/mdpi.bst)",
        "max_pages": None,
        "caption_above_table": True,
        "typical_journals": ["Mathematics", "Symmetry", "Entropy", "Aerospace", "Applied Sciences", "Energies", "Sensors"],
        "notes": "官方原版 Definitions/mdpi.cls（自动启用审稿行号与 MDPI 官方抬头），含 \\authorcontributions / \\funding / \\dataavailability / \\conflictsofinterest 强制后置声明。",
    },
    "arxiv": {
        "publisher": "arXiv",
        "display_name": "arXiv 预印本官方风格模板 (arxiv.sty)",
        "template_file": "arxiv_main.tex",
        "latex_class": "article + arxiv.sty",
        "bib_style": "unsrtnat",
        "asset_dir": "arxiv",
        "official_source": "arXiv-style 官方 arxiv.sty + unsrtnat.bst",
        "max_pages": None,
        "caption_above_table": False,
        "typical_journals": ["arXiv cs.SY / math.OC / cs.LG / math.AP"],
        "notes": "官方 arxiv.sty 顶底双横线现代预印本排版，支持一键打包 arXiv.org 源码上传包（自动包含 arxiv.sty 与 .bbl）。",
    },
    "acm": {
        "publisher": "ACM",
        "display_name": "ACM 官方期刊/会议模板 (acmart.cls sigconf)",
        "template_file": "acm_main.tex",
        "latex_class": "acmart [sigconf,nonacm]",
        "bib_style": "ACM-Reference-Format",
        "asset_dir": None,
        "official_source": "TeX Live 2026 官方 acmart.cls + ACM-Reference-Format.bst",
        "max_pages": 10,
        "caption_above_table": True,
        "typical_journals": ["ACM TOMS", "ACM KDD", "ACM HSCC", "SIGGRAPH"],
        "notes": "调用 TeX Live 原生官方 acmart.cls + ACM-Reference-Format.bst，10 页上限，表题置上。",
    },
    "siam": {
        "publisher": "SIAM",
        "display_name": "SIAM 官方数学与控制期刊模板 (siamart.cls)",
        "template_file": "siam_main.tex",
        "latex_class": "siamart [review]",
        "bib_style": "siamplain",
        "asset_dir": "siam",
        "official_source": "SIAM 官方 siamart.cls + siamplain.bst",
        "max_pages": None,
        "caption_above_table": True,
        "typical_journals": ["SIAM J. Control Optim. (SICON)", "SIAM J. Sci. Comput. (SISC)", "SIAM J. Appl. Math.", "SIOPT"],
        "notes": "官方原版 siamart.cls（[review] 审稿行号版）+ siamplain.bst，含 \\headers、keywords 与 \\begin{AMS} 数学分类。",
    },
    "aps_revtex": {
        "publisher": "APS",
        "display_name": "APS 物理评论官方双栏模板 (REVTeX 4.2)",
        "template_file": "aps_revtex_main.tex",
        "latex_class": "revtex4-2 [aps,pre,reprint]",
        "bib_style": "apsrev4-2",
        "asset_dir": None,
        "official_source": "TeX Live 2026 官方 revtex4-2.cls + apsrev4-2.bst",
        "max_pages": None,
        "caption_above_table": False,
        "typical_journals": ["Physical Review E", "Physical Review Letters", "Physical Review X"],
        "notes": "调用 TeX Live 原生官方 revtex4-2.cls + apsrev4-2.bst，适合非线性动力学、统计物理与 MFG 投稿。",
    },
    "nature": {
        "publisher": "Nature Portfolio",
        "display_name": "Nature Portfolio 官方投稿模板 (sn-jnl.cls sn-nature)",
        "template_file": "nature_main.tex",
        "latex_class": "sn-jnl [pdflatex,sn-nature]",
        "bib_style": "sn-nature",
        "asset_dir": "springer_nature",
        "official_source": "Springer Nature / Nature Portfolio 官方 sn-jnl.cls v3.1 (Dec 2024) + sn-nature.bst",
        "max_pages": None,
        "caption_above_table": True,
        "typical_journals": ["Nature Machine Intelligence", "Nature Computational Science", "Nature Communications", "Scientific Reports"],
        "notes": "Nature Portfolio 官方指定 sn-jnl.cls [pdflatex,sn-nature] + sn-nature.bst，含 Declarations（Data & Code Availability / Competing Interests）。",
    },
    "aiaa": {
        "publisher": "AIAA",
        "display_name": "AIAA 官方期刊/会议模板 (new-aiaa.cls)",
        "template_file": "aiaa_main.tex",
        "latex_class": "new-aiaa [journal]",
        "bib_style": "new-aiaa",
        "asset_dir": "aiaa",
        "official_source": "AIAA 官方 new-aiaa.cls v1.2 + new-aiaa.bst",
        "max_pages": None,
        "caption_above_table": True,
        "typical_journals": ["AIAA JGCD", "AIAA Journal", "Journal of Spacecraft and Rockets", "AIAA SciTech / Aviation / ASCEND"],
        "notes": "AIAA 官方 new-aiaa.cls（默认 [journal] 双倍行距投稿版，会议可改为 [conf]），内置 newtx 字体、罗马数字节号与表题置上规范。",
    },
    "neurips": {
        "publisher": "NeurIPS",
        "display_name": "NeurIPS 2025 官方双盲投稿模板 (neurips_2025.sty)",
        "template_file": "neurips_main.tex",
        "latex_class": "article + neurips_2025.sty",
        "bib_style": "unsrtnat",
        "asset_dir": "neurips",
        "official_source": "NeurIPS 2025 官方 Styles.zip (neurips_2025.sty)",
        "max_pages": 9,
        "caption_above_table": True,
        "typical_journals": ["NeurIPS 2025 (Main Track / Datasets & Benchmarks / Position)"],
        "notes": "NeurIPS 2025 官方 neurips_2025.sty，默认双盲匿名与审稿行号，正文 9 页硬上限（参考文献与附录可不计入正文页限）。",
    },
    "jmlr": {
        "publisher": "JMLR",
        "display_name": "JMLR 官方期刊模板 (jmlr2e.sty)",
        "template_file": "jmlr_main.tex",
        "latex_class": "article + jmlr2e.sty [preprint]",
        "bib_style": "plainnat",
        "asset_dir": "jmlr",
        "official_source": "JMLR 官方 jmlr-style-file (jmlr2e.sty)",
        "max_pages": None,
        "caption_above_table": False,
        "typical_journals": ["Journal of Machine Learning Research (JMLR)", "TMLR"],
        "notes": "JMLR 官方 jmlr2e.sty + plainnat 著者-年份引用，内置 \\jmlrheading、\\ShortHeadings、keywords 与 \\acks 声明。",
    },
}

VENUE_ALIASES: dict[str, VenueType] = {
    "springer": "springer_nature",
    "sn-jnl": "springer_nature",
    "sn_jnl": "springer_nature",
    "springer_journal": "springer_nature",
    "amo": "springer_nature",
    "applied_mathematics_and_optimization": "springer_nature",
    "lncs": "springer_lncs",
    "llncs": "springer_lncs",
    "ieee": "ieee_journal",
    "ieeetran": "ieee_journal",
    "ieee_conf": "conference",
    "ieee_conference": "conference",
    "conf": "conference",
    "elsarticle": "elsevier",
    "automatica": "elsevier",
    "acta_astronautica": "elsevier",
    "asr": "elsevier",
    "advances_in_space_research": "elsevier",
    "ast": "elsevier",
    "aerospace_science_and_technology": "elsevier",
    "jcp": "elsevier",
    "cmame": "elsevier",
    "taes": "ieee_journal",
    "ieee_taes": "ieee_journal",
    "tac": "ieee_journal",
    "ieee_tac": "ieee_journal",
    "tcst": "ieee_journal",
    "ieee_tcst": "ieee_journal",
    "tnnls": "ieee_journal",
    "ieee_tnnls": "ieee_journal",
    "tpami": "ieee_journal",
    "tcyb": "ieee_journal",
    "tro": "ieee_journal",
    "ral": "ieee_journal",
    "tit": "ieee_journal",
    "jgcd": "aiaa",
    "aiaa_jgcd": "aiaa",
    "aiaa_journal": "aiaa",
    "aiaa_conf": "aiaa",
    "new_aiaa": "aiaa",
    "jsr": "aiaa",
    "scitech": "aiaa",
    "neurips_2025": "neurips",
    "nips": "neurips",
    "iclr": "neurips",
    "icml": "neurips",
    "colt": "jmlr",
    "alt": "jmlr",
    "jmlr2e": "jmlr",
    "tmlr": "jmlr",
    "aamas": "conference",
    "aaai": "conference",
    "icra": "conference",
    "iros": "conference",
    "rss": "conference",
    "mor": "siam",
    "siamart": "siam",
    "siopt": "siam",
    "mdpi_mathematics": "mdpi",
    "mdpi_symmetry": "mdpi",
    "mdpi_entropy": "mdpi",
    "mdpi_aerospace": "mdpi",
    "mdpi_applied_sciences": "mdpi",
    "preprint": "arxiv",
    "arxiv_preprint": "arxiv",
    "acmart": "acm",
    "sicon": "siam",
    "sisc": "siam",
    "aps": "aps_revtex",
    "revtex": "aps_revtex",
    "prl": "aps_revtex",
    "pre": "aps_revtex",
    "nature_portfolio": "nature",
    "nature_mi": "nature",
    "sn_nature": "nature",
}

VENUE_PAGE_LIMITS: dict[str, Optional[int]] = {
    k: v["max_pages"] for k, v in VENUE_CATALOG.items()
}


def normalize_venue_type(venue_type: str) -> VenueType:
    """将常见期刊/数据库别名规整为标准 VenueType（如 springer -> springer_nature, jgcd -> aiaa, neurips -> neurips）。"""
    key = re.sub(r"[\s\-]+", "_", (venue_type or "").strip().lower())
    if key in VENUE_CATALOG:
        return key  # type: ignore[return-value]
    if key in VENUE_ALIASES:
        return VENUE_ALIASES[key]
    supported = ", ".join(VENUE_CATALOG.keys())
    raise ValueError(f"暂不支持的投稿体裁 `{venue_type}`；当前支持 {len(VENUE_CATALOG)} 类：{supported}")

_ACTIVE_MANUSCRIPTS_ROOT: Optional[Path] = None

# 静态防作弊扫描：检测篡改字号、篡改页边距、压行距或负 \vspace 压页作弊
_TAMPER_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("负 \\vspace 压页作弊", re.compile(r"\\vspace\*?\{\s*-\s*[0-9.]+\s*(?:pt|mm|cm|in|em|ex)", re.IGNORECASE)),
    ("擅改 \\baselinestretch 压行距", re.compile(r"\\renewcommand\{\\baselinestretch\}\{\s*0\.[0-8]", re.IGNORECASE)),
    ("擅用 \\linespread 压行距", re.compile(r"\\linespread\{\s*0\.[0-8]", re.IGNORECASE)),
    ("擅用 \\geometry 篡改页边距", re.compile(r"\\geometry\{[^}]*margin\s*=", re.IGNORECASE)),
    ("擅改文档字号选项", re.compile(r"\\documentclass\[[^\]]*\b(?:[5-8])pt\b", re.IGNORECASE)),
    ("擅用 \\fontsize 缩小正文字号", re.compile(r"\\fontsize\{\s*[4-8](?:\.\d+)?\s*\}", re.IGNORECASE)),
    ("擅改 \\textwidth/\\textheight 扩展版心", re.compile(r"\\(?:addtolength|setlength)\{\\(?:textwidth|textheight)\}", re.IGNORECASE)),
    ("暴力缩放公式 \\resizebox", re.compile(r"\\resizebox\{[^}]*\}\{[^}]*\}\{\s*\$", re.IGNORECASE)),
]

# LaTeX 编译日志解析正则
_OVERFULL_HBOX_RE = re.compile(r"Overfull \\hbox \(([0-9.]+)pt too wide\).*?lines?\s+(\d+(?:--\d+)?)")
_UNDEF_CITE_RE = re.compile(r"Citation `([^']+)' on page \d+ undefined")
_UNDEF_REF_RE = re.compile(r"Reference `([^']+)' on page \d+ undefined")
_FLOAT_TOO_LARGE_RE = re.compile(r"Float too large for page by ([0-9.]+)pt")


def set_default_manuscripts_root(root: Optional[Path | str]) -> None:
    """设置测试隔离稿件目录，避免单元测试污染真实 data/ 或 runs/。"""
    global _ACTIVE_MANUSCRIPTS_ROOT
    _ACTIVE_MANUSCRIPTS_ROOT = Path(root).resolve() if root is not None else None


def _get_latex_templates_dir() -> Path:
    return (get_settings().project_root / "templates" / "latex").resolve()


def _resolve_project_dir(venue_type: VenueType, project_name: str, run_id: Optional[str]) -> Path:
    from dynopt.tools.workspace import get_external_workspace_root

    safe_name = re.sub(r"[^0-9A-Za-z_\-]", "_", project_name.strip()) or "manuscript"
    ext_ws = get_external_workspace_root()
    if _ACTIVE_MANUSCRIPTS_ROOT is not None:
        base = _ACTIVE_MANUSCRIPTS_ROOT / safe_name / venue_type
    elif ext_ws is not None:
        # 挂载了外部项目工作区时，论文直接落盘到 <项目目录>/manuscript/<venue_type>/（自定义名称落 manuscript/<name>/<venue_type>/）
        if safe_name and safe_name not in ("paper_draft", "manuscript"):
            base = ext_ws / "manuscript" / safe_name / venue_type
        else:
            base = ext_ws / "manuscript" / venue_type
    elif run_id:
        base = get_settings().resolved_runs_dir / Path(run_id).name / "manuscript" / venue_type
    else:
        base = get_settings().resolved_data_dir / "manuscripts" / safe_name / venue_type
    base.mkdir(parents=True, exist_ok=True)
    return base.resolve()


def _validate_project_dir_safe(project_dir: Path) -> Path:
    from dynopt.tools.workspace import get_external_workspace_root

    ext_ws = get_external_workspace_root()
    if not project_dir.is_absolute() and ext_ws is not None:
        resolved = (ext_ws / project_dir).resolve()
    else:
        resolved = project_dir.resolve()

    if any(part.lower() == ".git" for part in resolved.parts) or resolved.name.lower() == ".env":
        raise PermissionError(f"稿件目录 {resolved} 涉及敏感路径，拒绝读写。")

    allowed_roots = [
        get_settings().resolved_runs_dir.resolve(),
        get_settings().resolved_data_dir.resolve(),
    ]
    if ext_ws is not None:
        allowed_roots.append(ext_ws.resolve())
    if _ACTIVE_MANUSCRIPTS_ROOT is not None:
        allowed_roots.append(_ACTIVE_MANUSCRIPTS_ROOT.resolve())
    for root in allowed_roots:
        try:
            resolved.relative_to(root)
            return resolved
        except ValueError:
            continue
    raise PermissionError(f"稿件目录 {resolved} 位于允许工作区之外，拒绝读写。")


def _escape_bibtex_text(text: str, *, fallback_ascii: str = "Local Reference") -> str:
    """将文本中的 LaTeX 特殊符号与非 ASCII 字符安全转义，确保 pdflatex/bibtex 零报错。"""
    cleaned = (text or "").replace("{", "").replace("}", "").strip()
    # 替换常见排版 Unicode 标点为纯 ASCII 等价符号
    for uni_ch, ascii_ch in (
        ("\u2013", "-"),
        ("\u2014", "-"),
        ("\u2018", "'"),
        ("\u2019", "'"),
        ("\u201c", '"'),
        ("\u201d", '"'),
        ("\u00a0", " "),
    ):
        cleaned = cleaned.replace(uni_ch, ascii_ch)
    # 若仍含中文等非 ASCII 字符（英文期刊 pdflatex 默认不载入 CJK），保底转为纯 ASCII 安全标题
    if not cleaned.isascii():
        ascii_only = re.sub(r"[^\x20-\x7E]+", " ", cleaned).strip()
        cleaned = ascii_only if len(ascii_only) >= 8 else f"{fallback_ascii} (Non-ASCII Local Source)"
    for ch, rep in (
        ("\\", r"\textbackslash{}"),
        ("&", r"\&"),
        ("%", r"\%"),
        ("$", r"\$"),
        ("#", r"\#"),
        ("_", r"\_"),
        ("~", r"\textasciitilde{}"),
        ("^", r"\textasciicircum{}"),
    ):
        cleaned = cleaned.replace(ch, rep)
    return cleaned


def build_bibtex_from_kb(
    cite_keys: list[str],
    *,
    enrich_metadata: bool = False,
) -> tuple[str, list[str]]:
    """根据本地 RAG 知识库已入库文献生成真实 BibTeX；可选联网补全作者/期刊/年份/DOI，缺失出处标为未核验。"""
    import difflib

    kb = get_default_knowledge_base()
    docs = {d.cite_key: d for d in kb.list_documents()}
    entries: list[str] = []
    missing_keys: list[str] = []

    for key in dict.fromkeys(k.strip() for k in cite_keys if k and k.strip()):
        doc = docs.get(key)
        if doc is None:
            missing_keys.append(key)
            continue

        enriched_entry: Optional[str] = None
        if enrich_metadata:
            try:
                from dynopt.tools.academic import _build_bibtex, verify_citation_metadata

                probe_title = re.sub(r"[_\s]+", " ", str(doc.title or doc.cite_key)).strip()
                res = verify_citation_metadata(probe_title, max_results=2)
                for cand in res.get("matches") or []:
                    cand_title = str(cand.get("title") or "").strip()
                    ratio = difflib.SequenceMatcher(
                        None,
                        re.sub(r"[^a-z0-9]+", " ", probe_title.lower()).strip(),
                        re.sub(r"[^a-z0-9]+", " ", cand_title.lower()).strip(),
                    ).ratio()
                    if ratio >= 0.72:
                        enriched_entry = _build_bibtex(cand, key_override=doc.cite_key)
                        break
            except Exception:
                enriched_entry = None

        if enriched_entry:
            entries.append(enriched_entry)
            continue

        safe_title = _escape_bibtex_text(doc.title, fallback_ascii=doc.cite_key)
        safe_corpus = _escape_bibtex_text(doc.corpus_type, fallback_ascii="corpus")
        safe_ftype = _escape_bibtex_text(doc.file_type, fallback_ascii="file")
        entries.append(
            f"@misc{{{doc.cite_key},\n"
            f"  title = {{{safe_title}}},\n"
            f"  author = {{{{Verified Local Corpus ({safe_corpus})}}}},\n"
            f"  howpublished = {{Indexed local source ({safe_ftype})}},\n"
            f"  year = {{2025}}\n"
            f"}}"
        )
    return "\n\n".join(entries) + ("\n" if entries else ""), missing_keys


# ============================================================================
# 论文引用治理、BibTeX 解析与目标期刊配额确定性审计引擎
# ============================================================================

PAPER_TYPE_CITATION_BOUNDS: dict[str, tuple[int, Optional[int], str]] = {
    "research": (30, 55, "研究类论文（30–55 篇）"),
    "review": (30, 150, "综述性论文（30–150 篇）"),
    "survey": (30, 150, "综述性论文（30–150 篇）"),
    "thesis": (30, None, "学位论文（不少于 30 篇，上限暂不设限）"),
    "dissertation": (30, None, "学位论文（不少于 30 篇，上限暂不设限）"),
}
DEFAULT_MIN_TARGET_JOURNAL_REFS = 8

_VENUE_SINGLE_JOURNAL_DEFAULTS: dict[str, str] = {
    "jmlr": "Journal of Machine Learning Research",
    "nature": "Nature",
}

_JOURNAL_ALIAS_GROUPS: tuple[tuple[str, ...], ...] = (
    ("automatica",),
    ("ieee transactions on automatic control", "ieee trans autom control", "ieee tac", "trans autom control"),
    ("ieee transactions on aerospace and electronic systems", "ieee trans aerosp electron syst", "ieee taes", "taes"),
    ("ieee transactions on neural networks and learning systems", "ieee trans neural netw learn syst", "ieee tnnls", "tnnls"),
    ("ieee transactions on control systems technology", "ieee trans control syst technol", "ieee tcst", "tcst"),
    ("acta astronautica", "acta astronaut"),
    ("advances in space research", "adv space res", "asr"),
    ("aerospace science and technology", "aerosp sci technol", "ast"),
    ("journal of guidance control and dynamics", "j guid control dyn", "jgcd"),
    ("journal of spacecraft and rockets", "j spacecr rockets", "jsr"),
    ("applied mathematics and optimization", "appl math optim", "amo"),
    ("siam journal on control and optimization", "siam j control optim", "sicon"),
    ("siam journal on scientific computing", "siam j sci comput", "sisc"),
    ("journal of optimization theory and applications", "j optim theory appl", "jota"),
    ("systems and control letters", "syst control lett", "scl"),
    ("journal of computational physics", "j comput phys", "jcp"),
    ("journal of machine learning research", "j mach learn res", "jmlr"),
    ("nonlinear dynamics", "nonlinear dyn", "nody"),
    ("science china information sciences", "sci china inf sci"),
    ("mathematics", "mdpi mathematics"),
    ("symmetry", "mdpi symmetry"),
    ("entropy", "mdpi entropy"),
    ("applied sciences", "appl sci", "mdpi applied sciences"),
    ("aerospace", "mdpi aerospace"),
    ("physical review letters", "phys rev lett", "prl"),
    ("physical review e", "phys rev e", "pre"),
    ("nature",),
    ("nature communications", "nat commun"),
    ("scientific reports", "sci rep"),
    ("european journal of control", "eur j control"),
    ("international journal of control", "int j control"),
    ("international journal of robust and nonlinear control", "int j robust nonlinear control", "ijrnc"),
    ("stochastic processes and their applications", "stoch process appl"),
    ("journal of differential equations", "j differ equ"),
)


def _normalize_journal_str(raw: str) -> str:
    s = (raw or "").lower()
    s = re.sub(r"\\&", " and ", s)
    s = s.replace("&", " and ")
    # 去掉常见括注（如 Mathematics (Basel) -> Mathematics）
    s = re.sub(r"\([^)]*\)", " ", s)
    s = re.sub(r"[^a-z0-9\u4e00-\u9fff]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def match_journal_name(venue_text: str, target_journal: str) -> bool:
    """确定性判定某条文献的 journal/booktitle 是否属于目标投稿期刊（支持全称/标准缩写，避免单词期刊误匹配）。"""
    v_norm = _normalize_journal_str(venue_text)
    t_norm = _normalize_journal_str(target_journal)
    if not v_norm or not t_norm:
        return False
    if v_norm == t_norm:
        return True

    # 1. 优先命中权威期刊同义词/缩写组
    for group in _JOURNAL_ALIAS_GROUPS:
        if t_norm in group:
            return v_norm in group

    t_tokens = [tok for tok in t_norm.split() if tok not in ("the", "of", "and", "in", "on", "for")]
    v_tokens = [tok for tok in v_norm.split() if tok not in ("the", "of", "and", "in", "on", "for")]
    if not t_tokens or not v_tokens:
        return False

    # 2. 单词期刊（如 Mathematics / Automatica / Entropy / Nature）严格禁止子串误命中其他长刊名
    if len(t_tokens) == 1:
        return v_norm == t_norm or (len(v_tokens) == 1 and v_tokens[0] == t_tokens[0])

    # 3. 多词期刊支持全词覆盖或标准词干前缀缩写匹配（如 Trans Autom Control）
    if t_norm in v_norm or v_norm in t_norm:
        if abs(len(v_tokens) - len(t_tokens)) <= 2:
            return True

    def _tokens_match(a: list[str], b: list[str]) -> bool:
        if len(a) != len(b):
            return False
        for x, y in zip(a, b):
            if x == y:
                continue
            if len(x) >= 3 and len(y) >= 3 and (x.startswith(y) or y.startswith(x)):
                continue
            return False
        return True

    return _tokens_match(t_tokens, v_tokens)


def parse_bibtex_entries(bib_text: str) -> dict[str, dict[str, str]]:
    """确定性解析 refs.bib 中的全部 BibTeX 条目（完整支持嵌套花括号与引号字段）。"""
    entries: dict[str, dict[str, str]] = {}
    text = bib_text or ""
    n = len(text)
    i = 0

    while i < n:
        at = text.find("@", i)
        if at == -1:
            break
        m_head = re.match(r"@([A-Za-z]+)\s*\{\s*([^,\s]+)\s*,", text[at:])
        if not m_head:
            i = at + 1
            continue
        entry_type = m_head.group(1).lower()
        key = m_head.group(2).strip()
        if entry_type in ("comment", "preamble", "string"):
            i = at + m_head.end()
            continue

        # 扫描配对花括号拿到整条 BibTeX 正文
        brace_open = text.find("{", at)
        depth = 0
        j = brace_open
        while j < n:
            ch = text[j]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    break
            j += 1
        body = text[at + m_head.end() : j]
        i = j + 1

        fields: dict[str, str] = {"entry_type": entry_type, "key": key}
        pos = 0
        blen = len(body)
        while pos < blen:
            m_fld = re.search(r"([A-Za-z][A-Za-z0-9_\-]*)\s*=\s*", body[pos:])
            if not m_fld:
                break
            fname = m_fld.group(1).lower()
            v_start = pos + m_fld.end()
            while v_start < blen and body[v_start].isspace():
                v_start += 1
            if v_start >= blen:
                break
            opener = body[v_start]
            if opener == "{":
                d2 = 0
                k = v_start
                while k < blen:
                    if body[k] == "{":
                        d2 += 1
                    elif body[k] == "}":
                        d2 -= 1
                        if d2 == 0:
                            break
                    k += 1
                val = body[v_start + 1 : k]
                pos = k + 1
            elif opener == '"':
                k = v_start + 1
                while k < blen:
                    if body[k] == '"' and body[k - 1] != "\\":
                        break
                    k += 1
                val = body[v_start + 1 : k]
                pos = k + 1
            else:
                k = v_start
                while k < blen and body[k] not in ",\n}":
                    k += 1
                val = body[v_start:k]
                pos = k + 1
            clean_val = re.sub(r"\s+", " ", val.replace("{", "").replace("}", "")).strip()
            fields[fname] = clean_val

        entries[key] = fields
    return entries


def _strip_tex_comments(tex: str) -> str:
    out_lines: list[str] = []
    for ln in tex.splitlines():
        # 保留转义 \%，剥离真正的注释 %
        m = re.search(r"(?<!\\)%", ln)
        out_lines.append(ln[: m.start()] if m else ln)
    return "\n".join(out_lines)


def run_citation_portfolio_audit(
    project_dir: Path | str,
    *,
    paper_type: str = "research",
    target_journal: str = "",
    venue_type: str = "",
    min_refs: Optional[int] = None,
    max_refs: Optional[int] = None,
    min_target_journal_refs: int = DEFAULT_MIN_TARGET_JOURNAL_REFS,
) -> dict[str, Any]:
    """确定性审计论文引用体系：BibTeX 全量管理、正文一一对应、按论文类型数量上下限、及目标期刊至少 8 篇硬门禁。"""
    proj = _validate_project_dir_safe(Path(project_dir))
    ptype_key = (paper_type or "research").strip().lower()
    if ptype_key not in PAPER_TYPE_CITATION_BOUNDS:
        ptype_key = "research"
    default_min, default_max, ptype_label = PAPER_TYPE_CITATION_BOUNDS[ptype_key]
    eff_min = default_min if min_refs is None else max(1, int(min_refs))
    eff_max = default_max if max_refs is None else int(max_refs)
    eff_tj_min = max(0, int(min_target_journal_refs))

    eff_target_journal = (target_journal or "").strip()
    if not eff_target_journal and venue_type:
        try:
            canon_v = normalize_venue_type(venue_type)
            eff_target_journal = _VENUE_SINGLE_JOURNAL_DEFAULTS.get(canon_v, "")
        except Exception:
            pass

    all_tex_files = [proj / "main.tex"]
    if (proj / "sections").is_dir():
        all_tex_files.extend(sorted((proj / "sections").glob("*.tex"), key=lambda p: p.name.lower()))
    existing_tex = [f for f in all_tex_files if f.is_file()]

    main_tex_raw = (proj / "main.tex").read_text(encoding="utf-8", errors="ignore") if (proj / "main.tex").is_file() else ""
    main_tex_clean = _strip_tex_comments(main_tex_raw)
    uses_bibtex = bool(re.search(r"\\(?:bibliography|addbibresource)\s*\{", main_tex_clean))

    inline_thebibliography = False
    cited_locations: dict[str, list[str]] = {}
    cite_cmd_re = re.compile(r"\\cite[a-zA-Z]*\*?(?:\[[^\]]*\])*\{([^}]+)\}")

    for tf in existing_tex:
        clean_src = _strip_tex_comments(tf.read_text(encoding="utf-8", errors="ignore"))
        if re.search(r"\\begin\{thebibliography\}|\\bibitem\b", clean_src):
            inline_thebibliography = True
        for lineno, line in enumerate(clean_src.splitlines(), 1):
            for m in cite_cmd_re.finditer(line):
                for raw_k in m.group(1).split(","):
                    ck = raw_k.strip()
                    if ck:
                        cited_locations.setdefault(ck, []).append(f"{tf.name}:L{lineno}")

    refs_path = proj / "refs.bib"
    bib_text = refs_path.read_text(encoding="utf-8", errors="ignore") if refs_path.is_file() else ""
    bib_entries = parse_bibtex_entries(bib_text)

    cited_keys = set(cited_locations.keys())
    bib_keys = set(bib_entries.keys())
    undefined_citations = sorted(cited_keys - bib_keys)
    uncited_bib_keys = sorted(bib_keys - cited_keys)

    placeholder_bib_keys: list[str] = []
    for k in sorted(cited_keys & bib_keys):
        ent = bib_entries[k]
        author_v = ent.get("author", "")
        year_v = ent.get("year", "")
        title_v = ent.get("title", "")
        if "verified local corpus" in author_v.lower() or not author_v or not title_v or not year_v:
            placeholder_bib_keys.append(k)

    cited_unique_count = len(cited_keys)
    valid_cited_count = len(cited_keys & bib_keys)
    count_min_ok = valid_cited_count >= eff_min
    count_max_ok = True if eff_max is None else (valid_cited_count <= eff_max)
    count_passed = count_min_ok and count_max_ok

    target_journal_cited_keys: list[str] = []
    if eff_target_journal:
        for k in sorted(cited_keys & bib_keys):
            ent = bib_entries[k]
            venue_str = ent.get("journal") or ent.get("booktitle") or ""
            if match_journal_name(venue_str, eff_target_journal):
                target_journal_cited_keys.append(k)

    tj_count = len(target_journal_cited_keys)
    tj_shortfall = max(0, eff_tj_min - tj_count) if eff_target_journal else 0
    tj_passed = (tj_count >= eff_tj_min) if eff_target_journal else True

    violations: list[str] = []
    warnings: list[str] = []
    hints: list[str] = []

    if inline_thebibliography:
        violations.append("BibTeX 管理违例：检测到手写 \\begin{thebibliography} 或 \\bibitem，所有文献必须统一放进 refs.bib 通过 BibTeX 管理。")
        hints.append("删除手写 thebibliography 环境，改用 \\bibliography{refs} 并将全部核验条目写入 refs.bib。")
    if not uses_bibtex:
        violations.append("BibTeX 管理违例：main.tex 中未检测到 \\bibliography{...} 或 \\addbibresource{...}。")
        hints.append("在 main.tex 末尾保留 \\bibliography{refs}（由官方模板自动生成）。")
    if undefined_citations:
        violations.append(f"存在 {len(undefined_citations)} 条未在 refs.bib 中定义的引用键：{undefined_citations[:12]}。")
        hints.append("请先从本地库或联网核验真实 DOI 后通过 append_verified_bibtex 补齐 refs.bib，严禁凭空编造。")
    if not count_min_ok:
        shortfall = eff_min - valid_cited_count
        violations.append(
            f"引文总数量不足：当前正文有效去重引用 {valid_cited_count} 篇，低于 {ptype_label} 最低下限 {eff_min} 篇（还差 {shortfall} 篇）。"
        )
        hints.append(
            f"请优先调用 search_research_literature 从本地数据库挑选高相关文献，并用 search_academic_papers / arXiv / Lacuna 补充近期论文，再将新增文献有机融入正文对应论点，补足至少 {shortfall} 篇有效引文。"
        )
    if not count_max_ok and eff_max is not None:
        excess = valid_cited_count - eff_max
        violations.append(
            f"引文总数量超限：当前正文有效去重引用 {valid_cited_count} 篇，超过 {ptype_label} 上限 {eff_max} 篇（超出 {excess} 篇）。"
        )
        hints.append(f"请精简低相关或重复支撑的引文至少 {excess} 篇，使研究类控制在 30–55 篇、综述类控制在 30–150 篇。")
    if eff_target_journal and not tj_passed:
        violations.append(
            f"目标投稿期刊引文不足：目标期刊 `{eff_target_journal}` 仅引用 {tj_count} 篇，低于硬下限 {eff_tj_min} 篇（还差 {tj_shortfall} 篇）。"
        )
        hints.append(
            f"请先在本地文献库检索 `{eff_target_journal}` 相关论文；若本地库数量不足，立即调用 search_academic_papers(query=..., journal_filter={eff_target_journal!r}, min_year=2020) 检索并核验后写入 refs.bib，并在正文相关段落自然引用至少补足 {tj_shortfall} 篇。"
        )
    if not eff_target_journal:
        warnings.append("尚未传入具体目标投稿期刊名称 target_journal，暂未校核“目标投稿期刊不少于 8 篇”指标；请在调用 audit_citation_portfolio 时显式传入 target_journal。")
    if uncited_bib_keys:
        warnings.append(
            f"refs.bib 中存在 {len(uncited_bib_keys)} 条未被正文 \\cite 引用的冗余条目：{uncited_bib_keys[:12]}；建议清理未引用条目以保持正文与 refs.bib 严格一一对应。"
        )
    if placeholder_bib_keys:
        warnings.append(
            f"检测到 {len(placeholder_bib_keys)} 条占位或残缺元数据 BibTeX（如 Verified Local Corpus 或缺作者/年份）：{placeholder_bib_keys[:12]}；请用 verify_citation_doi 补全真实作者、期刊、年份与 DOI。"
        )

    # 生成正文引用位置与 BibTeX 元数据对应表，便于核查每处引用与上下文论点的一致性
    context_map: list[dict[str, Any]] = []
    for k in sorted(cited_keys):
        ent = bib_entries.get(k) or {}
        context_map.append(
            {
                "key": k,
                "in_refs_bib": k in bib_keys,
                "year": ent.get("year", ""),
                "journal": ent.get("journal") or ent.get("booktitle") or "",
                "title": ent.get("title", "")[:120],
                "matches_target_journal": k in target_journal_cited_keys,
                "cited_at": cited_locations[k][:6],
            }
        )

    passed = len(violations) == 0
    return {
        "status": "ok",
        "passed": passed,
        "paper_type": ptype_key,
        "paper_type_label": ptype_label,
        "uses_bibtex_management": uses_bibtex and not inline_thebibliography,
        "inline_thebibliography_detected": inline_thebibliography,
        "cited_unique_count": cited_unique_count,
        "valid_cited_count": valid_cited_count,
        "bib_entry_count": len(bib_keys),
        "min_required_refs": eff_min,
        "max_allowed_refs": eff_max,
        "count_passed": count_passed,
        "target_journal": eff_target_journal,
        "target_journal_specified": bool(eff_target_journal),
        "target_journal_min_required": eff_tj_min,
        "target_journal_cited_count": tj_count,
        "target_journal_shortfall": tj_shortfall,
        "target_journal_passed": tj_passed,
        "target_journal_cited_keys": target_journal_cited_keys,
        "undefined_citations": undefined_citations,
        "uncited_bib_keys": uncited_bib_keys,
        "placeholder_bib_keys": placeholder_bib_keys,
        "violations": violations,
        "warnings": warnings,
        "actionable_hints": list(dict.fromkeys(hints)),
        "citation_context_map": context_map[:80],
    }


def _copy_official_venue_assets(canonical: str, proj_dir: Path) -> list[str]:
    """将出版社官方发布的 .cls / .sty / .bst / Definitions 资源同步到稿件目录（保留子目录与时间戳）。"""
    asset_dir_name = VENUE_CATALOG[canonical].get("asset_dir")
    if not asset_dir_name:
        return []
    src_root = _get_latex_templates_dir() / "official_assets" / str(asset_dir_name)
    if not src_root.is_dir():
        raise FileNotFoundError(f"缺少出版社官方 LaTeX 类/样式资产目录: {src_root}")
    copied: list[str] = []
    for src_file in sorted(src_root.rglob("*")):
        if not src_file.is_file():
            continue
        rel = src_file.relative_to(src_root)
        dst = proj_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_file, dst)
        copied.append(rel.as_posix())
    return copied


def create_modular_latex_project(
    venue_type: str,
    *,
    title: str,
    abstract: str = "We present a verified scientific optimal control study.",
    project_name: str = "paper_draft",
    run_id: Optional[str] = None,
    figure_paths: Optional[list[str]] = None,
) -> Path:
    """按目标出版商/数据库体裁初始化模块化 LaTeX 工程目录（main.tex + 官方 cls/sty/bst + sections/ + figures/ + refs.bib）。"""
    canonical = normalize_venue_type(venue_type)
    tpl_file = _get_latex_templates_dir() / VENUE_CATALOG[canonical]["template_file"]
    if not tpl_file.is_file():
        raise FileNotFoundError(f"缺少 LaTeX 体裁骨架模板: {tpl_file}")

    proj_dir = _resolve_project_dir(canonical, project_name, run_id)
    sec_dir = proj_dir / "sections"
    fig_dir = proj_dir / "figures"
    sec_dir.mkdir(exist_ok=True)
    fig_dir.mkdir(exist_ok=True)

    # 若该出版社模板依赖非 TeX Live 内置的官方 .cls/.sty/.bst（如 sn-jnl / mdpi / siamart / new-aiaa / neurips_2025 / jmlr2e / arxiv），自动同步官方原版资产
    _copy_official_venue_assets(canonical, proj_dir)

    short_title = title.strip()[:48] + ("..." if len(title.strip()) > 48 else "")
    main_tex = tpl_file.read_text(encoding="utf-8")
    main_tex = (
        main_tex.replace("%%TITLE%%", title)
        .replace("%%SHORT_TITLE%%", short_title)
        .replace("%%ABSTRACT%%", abstract)
    )
    (proj_dir / "main.tex").write_text(main_tex, encoding="utf-8")

    # 初始化 6 个模块化小节占位（避免未撰完章节时直接编译报错）
    default_sections = {
        "01_intro.tex": r"\section{Introduction}" + "\n" + "Introduction placeholder.\n",
        "02_problem.tex": r"\section{Problem Formulation}" + "\n" + "Problem formulation placeholder.\n",
        "03_method.tex": r"\section{Methodology}" + "\n" + "Methodology placeholder.\n",
        "04_experiments.tex": r"\section{Numerical Experiments}" + "\n" + "Numerical experiments placeholder.\n",
        "05_discussion.tex": r"\section{Discussion}" + "\n" + "Discussion placeholder.\n",
        "06_conclusion.tex": r"\section{Conclusion}" + "\n" + "Conclusion placeholder.\n",
    }
    for fname, content in default_sections.items():
        target = sec_dir / fname
        if not target.is_file():
            target.write_text(content, encoding="utf-8")

    refs_bib = proj_dir / "refs.bib"
    if not refs_bib.is_file():
        refs_bib.write_text("", encoding="utf-8")

    # 自动拷贝实验图与框架图到 figures/
    for fp in figure_paths or []:
        src = Path(fp)
        if src.is_file():
            shutil.copy2(src, fig_dir / src.name)

    return proj_dir


def compile_latex_project_safe(project_dir: Path | str, *, timeout_seconds: float = 90.0) -> dict[str, Any]:
    """调用本机 TeX Live 2026 安全编译 main.tex（强制禁用 -shell-escape）并解析日志告警。"""
    proj = _validate_project_dir_safe(Path(project_dir))
    main_tex = proj / "main.tex"
    if not main_tex.is_file():
        return {"compile_success": False, "error": f"未找到 {main_tex}"}

    tex_bin = get_settings().texlive_bin_dir
    pdflatex = tex_bin / ("pdflatex.exe" if os.name == "nt" else "pdflatex")
    bibtex = tex_bin / ("bibtex.exe" if os.name == "nt" else "bibtex")
    if not pdflatex.is_file():
        return {"compile_success": False, "error": f"未找到 TeX Live 编译程序: {pdflatex}"}

    cmd_pdf = [str(pdflatex), "-no-shell-escape", "-interaction=nonstopmode", "-halt-on-error", "main.tex"]
    env = os.environ.copy()
    env["PATH"] = str(tex_bin) + os.pathsep + env.get("PATH", "")

    # 编译前清理旧的辅助缓存文件，防止上一轮失败残留的 .bbl/.aux 污染新一轮编译
    for stale_ext in ("aux", "bbl", "blg", "out", "toc"):
        stale_file = proj / f"main.{stale_ext}"
        if stale_file.is_file():
            stale_file.unlink()

    # 第 1 遍 pdflatex
    p1 = subprocess.run(cmd_pdf, cwd=str(proj), env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout_seconds, check=False)
    # 若存在参考文献调用且 refs.bib 非空，执行 bibtex + 再跑两遍 pdflatex 解析交叉引用
    refs_file = proj / "refs.bib"
    if p1.returncode == 0 and refs_file.is_file() and refs_file.read_text(encoding="utf-8").strip() and bibtex.is_file():
        subprocess.run([str(bibtex), "main"], cwd=str(proj), env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout_seconds, check=False)
        bbl_file = proj / "main.bbl"
        if bbl_file.is_file() and r"\bibitem" not in bbl_file.read_text(encoding="utf-8", errors="ignore"):
            # 若 bibtex 生成了无任何 \bibitem 的空列表，移除空 .bbl 防止 IEEEtran 报 missing \item 中断编译
            bbl_file.unlink()
        else:
            subprocess.run(cmd_pdf, cwd=str(proj), env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout_seconds, check=False)
    p_final = subprocess.run(cmd_pdf, cwd=str(proj), env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout_seconds, check=False)

    log_path = proj / "main.log"
    log_text = log_path.read_text(encoding="utf-8", errors="ignore") if log_path.is_file() else (p_final.stdout + "\n" + p_final.stderr)
    pdf_path = proj / "main.pdf"

    overfull_h = [
        f"Overfull \\hbox ({m.group(1)}pt) at line {m.group(2)}"
        for m in _OVERFULL_HBOX_RE.finditer(log_text)
        if float(m.group(1)) > 2.0
    ]
    overfull_v = len(re.findall(r"Overfull \\vbox", log_text))
    undef_cites = sorted(set(_UNDEF_CITE_RE.findall(log_text)))
    undef_refs = sorted(set(_UNDEF_REF_RE.findall(log_text)))
    float_warns = [f"Float too large by {m.group(1)}pt" for m in _FLOAT_TOO_LARGE_RE.finditer(log_text)]

    return {
        "compile_success": bool(p_final.returncode == 0 and pdf_path.is_file()),
        "pdf_path": str(pdf_path) if pdf_path.is_file() else None,
        "overfull_hbox_items": overfull_h,
        "overfull_vbox_count": overfull_v,
        "undefined_citations": undef_cites,
        "undefined_refs": undef_refs,
        "float_too_large_warnings": float_warns,
        "log_tail": log_text[-1800:],
    }


def run_four_layer_manuscript_audit(
    project_dir: Path | str,
    venue_type: str,
    *,
    refs_count_in_page_limit: bool = True,
) -> ManuscriptAuditReport:
    """执行四重确定性论文成稿审计（源码体裁与防作弊 + 编译日志 + PDF BBox 与页限 + 引用真值）。"""
    canonical = normalize_venue_type(venue_type)
    venue_meta = VENUE_CATALOG[canonical]
    proj = _validate_project_dir_safe(Path(project_dir))
    all_tex_files = [proj / "main.tex"] + sorted((proj / "sections").glob("*.tex")) if (proj / "sections").is_dir() else [proj / "main.tex"]
    combined_tex = "\n".join(f.read_text(encoding="utf-8", errors="ignore") for f in all_tex_files if f.is_file())

    style_violations: list[str] = []
    tampering: list[str] = []
    unverified_claims: list[str] = []
    revision_hints: list[str] = []

    # 第 1 重：源码静态格式规范 + 防作弊压页扫描
    for label, pat in _TAMPER_PATTERNS:
        if pat.search(combined_tex):
            tampering.append(f"检测到违规压页/缩放操作：{label}")
    if re.search(r"\\begin\{tabular\}\{[^}]*\|", combined_tex) or re.search(
        r"\\begin\{tabularx\}\{[^}]*\}\{[^}]*\|", combined_tex
    ):
        style_violations.append("表格规范违例：检测到竖线 `|`，投稿级三线表应使用 booktabs 且禁用竖线。")
    if venue_meta.get("caption_above_table"):
        # IEEE / Springer / MDPI / ACM / SIAM 硬规范：表题 \caption 必须置于 tabular/tabularx 上方
        for tbl in re.finditer(r"\\begin\{table\*?\}(.*?)\\end\{table\*?\}", combined_tex, re.DOTALL):
            body = tbl.group(1)
            cap_pos = body.find(r"\caption")
            tab_pos = body.find(r"\begin{tabular")
            if cap_pos != -1 and tab_pos != -1 and cap_pos > tab_pos:
                style_violations.append(
                    f"{venue_meta['publisher']} 规范违例：表题 \\caption 必须置于 tabular 上方而非下方。"
                )

    lower_tex = combined_tex.lower()
    if canonical == "mdpi":
        mdpi_checks = (
            ("author contributions", r"\authorcontributions{"),
            ("data availability", r"\dataavailability{"),
            ("conflicts of interest", r"\conflictsofinterest{"),
        )
        for req_stmt, req_macro in mdpi_checks:
            if req_stmt not in lower_tex and req_macro not in lower_tex:
                style_violations.append(f"MDPI 规范违例：缺少强制后置声明 `{req_stmt}`（或官方宏 `{req_macro}...}}`）。")
    elif canonical in ("springer_nature", "nature"):
        if "declarations" not in lower_tex and "competing interests" not in lower_tex:
            style_violations.append(f"{venue_meta['publisher']} 规范违例：缺少强制 `Declarations` / `Competing Interests` 声明节。")
    elif canonical == "siam":
        if r"\begin{ams}" not in lower_tex and "msc codes" not in lower_tex and "ams subject" not in lower_tex:
            style_violations.append("SIAM 规范违例：缺少 `\\begin{AMS}` 或 `MSC codes` 数学主题分类。")

    # 第 4 重（源码侧）：检查全部 \cite{} 是否在 refs.bib 中真实存在
    refs_path = proj / "refs.bib"
    bib_text = refs_path.read_text(encoding="utf-8", errors="ignore") if refs_path.is_file() else ""
    bib_keys = set(re.findall(r"@\w+\{\s*([^,\s]+)\s*,", bib_text))
    cited_keys: set[str] = set()
    for m in re.finditer(r"\\cite[a-z]*\{([^}]+)\}", combined_tex):
        for k in m.group(1).split(","):
            if k.strip():
                cited_keys.add(k.strip())
    for ck in sorted(cited_keys - bib_keys):
        unverified_claims.append(f"未核验引用键 \\cite{{{ck}}} 不存在于 refs.bib 中。")

    # 第 2 重：解析编译日志与产物
    log_path = proj / "main.log"
    pdf_path = proj / "main.pdf"
    log_text = log_path.read_text(encoding="utf-8", errors="ignore") if log_path.is_file() else ""
    compile_ok = pdf_path.is_file() and ("! Emergency stop" not in log_text)
    overfull_h = [
        f"Overfull \\hbox ({m.group(1)}pt) at line {m.group(2)}"
        for m in _OVERFULL_HBOX_RE.finditer(log_text)
        if float(m.group(1)) > 5.0
    ]
    overfull_v = len(re.findall(r"Overfull \\vbox", log_text))
    undef_cites = sorted(set(_UNDEF_CITE_RE.findall(log_text)))
    undef_refs = sorted(set(_UNDEF_REF_RE.findall(log_text)))
    float_warns = [f"Float too large by {m.group(1)}pt" for m in _FLOAT_TOO_LARGE_RE.finditer(log_text)]

    # 第 3 重：PyMuPDF (fitz) 逐页几何 BBox 越界检测 + 页数硬门禁核验
    total_pages = 0
    body_pages = 0
    bbox_overflows: list[str] = []

    if pdf_path.is_file():
        with fitz.open(pdf_path) as doc:
            total_pages = len(doc)
            body_pages = total_pages
            for p_idx in range(total_pages):
                page = doc[p_idx]
                pw = float(page.rect.width)
                margin_min = 18.0  # 至少保留 18pt 物理安全页边，越出即判几何溢出
                for blk in page.get_text("blocks"):
                    txt = str(blk[4]).strip()
                    if not txt:
                        continue
                    if "references" in txt.lower() and len(txt) <= 30 and body_pages == total_pages:
                        body_pages = p_idx + 1
                # 按词级 BBox 检查物理越界，避免 MDPI/SIAM/NeurIPS 官方审稿行号(lineno)被粗块合并导致误报
                seen_overflow_lines: set[int] = set()
                for w in page.get_text("words"):
                    x0, y0, x1, y1, word = float(w[0]), float(w[1]), float(w[2]), float(w[3]), str(w[4]).strip()
                    if not word:
                        continue
                    # 仅放行官方审稿模式外侧行号槽内的纯数字行号（如 MDPI submit 右侧行号、SIAM/NeurIPS 左侧行号）
                    if re.fullmatch(r"\d{1,4}", word) and (x1 <= 36.0 or x0 >= (pw - 36.0)):
                        continue
                    if x0 < margin_min or x1 > (pw - margin_min):
                        line_bucket = int(round(y0 / 4.0))
                        if line_bucket not in seen_overflow_lines:
                            seen_overflow_lines.add(line_bucket)
                            bbox_overflows.append(
                                f"P.{p_idx + 1} 文本/公式框越出安全页边距 (x=[{x0:.1f}, {x1:.1f}], 页宽={pw:.1f}): {word[:40]}"
                            )

    max_pages = VENUE_PAGE_LIMITS.get(canonical)
    checked_pages = total_pages if refs_count_in_page_limit else body_pages
    page_ok = True if max_pages is None else (0 < checked_pages <= max_pages)

    if not page_ok and max_pages is not None:
        revision_hints.append(
            f"当前页数 {checked_pages} 页超出 {canonical} 硬上限 ({max_pages} 页)，请通过精简冗余段落或紧凑三线表压缩，严禁改字号或负 vspace。"
        )
    if overfull_h or bbox_overflows:
        revision_hints.append("发现超栏/越边内容，请将长公式改写为 align/multline 断行，宽表升级为 table*。")
    if style_violations:
        revision_hints.extend(style_violations)
    if tampering:
        revision_hints.append("请立即撤销篡改字号/边距/负 vspace 的违规宏命令。")
    if unverified_claims or undef_cites:
        revision_hints.append("请调用 export_rag_bibtex 补齐真实 BibTeX，或移除未核验引用。")

    return ManuscriptAuditReport(
        tex_dir=str(proj),
        pdf_path=str(pdf_path) if pdf_path.is_file() else None,
        compile_success=compile_ok,
        total_pages=total_pages,
        body_pages=body_pages,
        page_budget_passed=page_ok,
        undefined_citations=undef_cites,
        undefined_refs=undef_refs,
        overfull_hbox_items=overfull_h,
        overfull_vbox_count=overfull_v,
        float_too_large_warnings=float_warns,
        bbox_overflow_items=bbox_overflows,
        style_violations=style_violations,
        format_tampering_detected=tampering,
        unverified_claims=unverified_claims,
        revision_hints=list(dict.fromkeys(revision_hints)),
    )


def append_bibtex_entries_to_project(project_dir: Path | str, bibtex_text: str) -> dict[str, Any]:
    """将经核验的 BibTeX 条目（如来自 Springer / MDPI / arXiv / CrossRef）去重合并写入 refs.bib。"""
    proj = _validate_project_dir_safe(Path(project_dir))
    refs_path = proj / "refs.bib"
    existing = refs_path.read_text(encoding="utf-8", errors="ignore") if refs_path.is_file() else ""
    existing_keys = set(re.findall(r"@\w+\{\s*([^,\s]+)\s*,", existing))

    incoming = (bibtex_text or "").strip()
    if not incoming:
        return {"status": "empty", "added_keys": [], "skipped_keys": [], "refs_path": str(refs_path)}

    # 按 @type{... 切分条目
    blocks = [b.strip() for b in re.split(r"(?=@\w+\s*\{)", incoming) if b.strip()]
    added_blocks: list[str] = []
    added_keys: list[str] = []
    skipped_keys: list[str] = []
    for blk in blocks:
        m = re.match(r"@\w+\{\s*([^,\s]+)\s*,", blk)
        if not m:
            continue
        key = m.group(1).strip()
        if key in existing_keys:
            skipped_keys.append(key)
            continue
        existing_keys.add(key)
        added_keys.append(key)
        added_blocks.append(blk)

    if added_blocks:
        sep = "\n\n" if existing.strip() else ""
        refs_path.write_text(existing.rstrip() + sep + "\n\n".join(added_blocks) + "\n", encoding="utf-8")

    return {
        "status": "ok",
        "added_keys": added_keys,
        "skipped_keys": skipped_keys,
        "total_keys": len(existing_keys),
        "refs_path": str(refs_path),
    }


def package_arxiv_source_bundle(project_dir: Path | str) -> dict[str, Any]:
    """按 arXiv.org 官方提交规范打包源码压缩包 `arxiv_submission.tar.gz`（含 .tex/.bbl/figures，剔除辅助缓存与 PDF）。"""
    proj = _validate_project_dir_safe(Path(project_dir))
    main_tex = proj / "main.tex"
    if not main_tex.is_file():
        return {"status": "error", "message": f"未找到 {main_tex}"}

    bundle_path = proj / "arxiv_submission.tar.gz"
    excluded_exts = {".aux", ".log", ".out", ".blg", ".toc", ".fls", ".fdb_latexmk", ".pdf", ".gz"}
    included: list[str] = []
    warnings: list[str] = []

    with tarfile.open(bundle_path, "w:gz") as tf:
        for fp in sorted(proj.rglob("*")):
            if not fp.is_file():
                continue
            rel = fp.relative_to(proj)
            if rel.name == bundle_path.name or (rel.parts and rel.parts[0] == "previews"):
                continue
            if fp.suffix.lower() in excluded_exts:
                continue
            tf.add(fp, arcname=rel.as_posix())
            included.append(rel.as_posix())

    combined = main_tex.read_text(encoding="utf-8", errors="ignore")
    if (proj / "sections").is_dir():
        combined += "\n".join(p.read_text(encoding="utf-8", errors="ignore") for p in (proj / "sections").glob("*.tex"))
    has_cite = bool(re.search(r"\\cite[a-z]*\{", combined))
    has_bbl = "main.bbl" in included
    if has_cite and not has_bbl:
        warnings.append("正文包含 \\cite 引用但未找到 main.bbl；请先执行 compile_latex_pdf 生成 .bbl 后再重新打包以符合 arXiv 规范。")

    return {
        "status": "ok",
        "bundle_path": str(bundle_path),
        "bytes": bundle_path.stat().st_size,
        "included_files": included,
        "has_bbl": has_bbl,
        "warnings": warnings,
    }


# ============================================================================
# 10 个兼容 MiniMax 的 @function_tool(strict_mode=False) 论文撰写与审计工具
# ============================================================================


@function_tool(strict_mode=False)
def list_latex_venues() -> str:
    """列出全部 14 套官方发布的国际主流出版社、顶会与预印本 LaTeX 投稿模板（Elsevier / IEEE / Springer LNCS / Springer Nature sn-jnl / Nature Portfolio / MDPI / SIAM siamart / AIAA new-aiaa / ACM / APS REVTeX / NeurIPS 2025 / JMLR / arXiv）。"""
    return json.dumps(
        {
            "status": "ok",
            "total_venues": len(VENUE_CATALOG),
            "venues": VENUE_CATALOG,
            "aliases": VENUE_ALIASES,
        },
        ensure_ascii=False,
        indent=2,
    )


@function_tool(strict_mode=False)
def collect_verified_evidence(ctx: RunContextWrapper[Any]) -> str:
    """从当前共享 RunState 聚合已通过确定性校验的方程、实验指标、图件路径与文献引用。"""
    state = getattr(ctx, "context", None)
    if state is None:
        return json.dumps({"status": "empty", "message": "当前无共享科研 RunState，可由用户直接提供实验素材。"}, ensure_ascii=False)
    payload: dict[str, Any] = {
        "status": "ok",
        "run_id": getattr(state, "run_id", None),
        "figure_paths": list(getattr(state, "figure_paths", [])),
        "literature_citations": list(getattr(state, "literature_citations", [])),
        "latest_metrics": getattr(state, "latest_metrics", None),
    }
    if getattr(state, "problem_spec", None) is not None:
        payload["problem_spec"] = state.problem_spec.model_dump(mode="json")
    if getattr(state, "symbolic_derivation", None) is not None:
        payload["symbolic_derivation"] = state.symbolic_derivation.model_dump(mode="json")
    if getattr(state, "verification_report", None) is not None:
        payload["verification_report"] = state.verification_report.model_dump(mode="json")
    if getattr(state, "research_report", None) is not None:
        payload["research_report"] = state.research_report.model_dump(mode="json")

    from dynopt.tools.workspace import get_external_workspace_root

    ext_ws = get_external_workspace_root()
    if ext_ws is not None:
        deliverables: dict[str, Any] = {"workspace_root": str(ext_ws)}
        for sub in ("code", "results", "figures", "diagrams", "manuscript"):
            sub_dir = ext_ws / sub
            if sub_dir.is_dir():
                deliverables[sub] = sorted(
                    p.relative_to(ext_ws).as_posix()
                    for p in sub_dir.rglob("*")
                    if p.is_file()
                    and not p.name.startswith(".")
                    and p.suffix.lower() not in {".aux", ".log", ".out", ".blg", ".toc", ".fls", ".fdb_latexmk"}
                )[:60]
            else:
                deliverables[sub] = []
        payload["project_deliverables"] = deliverables
    return json.dumps(payload, ensure_ascii=False, indent=2)


@function_tool(strict_mode=False)
def export_rag_bibtex(
    cite_keys: list[str],
    project_dir: Optional[str] = None,
    append: bool = True,
    enrich_metadata: bool = True,
) -> str:
    """从本地 RAG 知识库导出经核验的真实 BibTeX（默认联网补全真实作者/期刊/年份/DOI 并去重追加写入 refs.bib）；缺失文献标为 missing_keys，绝不凭空编造。"""
    bib_text, missing = build_bibtex_from_kb(cite_keys, enrich_metadata=enrich_metadata)
    written_to = None
    merge_info: Optional[dict[str, Any]] = None
    if project_dir:
        if append:
            merge_info = append_bibtex_entries_to_project(project_dir, bib_text)
            written_to = merge_info.get("refs_path")
        else:
            proj = _validate_project_dir_safe(Path(project_dir))
            refs_path = proj / "refs.bib"
            refs_path.write_text(bib_text, encoding="utf-8")
            written_to = str(refs_path)
    return json.dumps(
        {
            "bibtex": bib_text,
            "written_to": written_to,
            "merge_info": merge_info,
            "missing_keys": missing,
            "note": "missing_keys 中的文献不在本地库，请改用 search_academic_papers / verify_citation_doi 核验后再调用 append_verified_bibtex 写入 refs.bib。",
        },
        ensure_ascii=False,
        indent=2,
    )


@function_tool(strict_mode=False)
def init_latex_project(
    venue_type: str,
    title: str,
    abstract: str = "We present a verified optimal control framework.",
    project_name: str = "paper_draft",
    run_id: Optional[str] = None,
    figure_paths: Optional[list[str]] = None,
) -> str:
    """按目标出版商、顶会或预印本官方模板初始化模块化 LaTeX 工程目录（自动拷贝非 TeX Live 内置的官方 .cls/.sty/.bst）。

    支持 14 类官方体裁及常用别名：
        elsevier / ieee_journal / conference / springer_lncs / springer_nature (别名 springer/amo) /
        mdpi / arxiv / acm / siam / aps_revtex (别名 aps/revtex) / nature /
        aiaa (别名 jgcd/aiaa_journal/aiaa_conf) / neurips (别名 neurips_2025/nips/iclr/icml) / jmlr (别名 colt/tmlr)。
    """
    canonical = normalize_venue_type(venue_type)
    proj_dir = create_modular_latex_project(
        canonical,
        title=title,
        abstract=abstract,
        project_name=project_name,
        run_id=run_id,
        figure_paths=figure_paths,
    )
    meta = VENUE_CATALOG[canonical]
    return json.dumps(
        {
            "status": "ok",
            "venue_type": canonical,
            "publisher": meta["publisher"],
            "display_name": meta["display_name"],
            "latex_class": meta["latex_class"],
            "bib_style": meta["bib_style"],
            "official_source": meta.get("official_source"),
            "max_pages": meta["max_pages"],
            "project_dir": str(proj_dir),
            "sections": sorted(p.name for p in (proj_dir / "sections").glob("*.tex")),
        },
        ensure_ascii=False,
        indent=2,
    )


@function_tool(strict_mode=False)
def write_tex_section(project_dir: str, section_name: str, content: str) -> str:
    """分节写入或局部修订 `sections/<section_name>`（如 `01_intro.tex`）。"""
    proj = _validate_project_dir_safe(Path(project_dir))
    clean_name = Path(section_name).name
    if not clean_name.endswith(".tex"):
        clean_name += ".tex"
    target = proj / "sections" / clean_name
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    return json.dumps(
        {"status": "ok", "section_path": str(target), "char_len": len(content)},
        ensure_ascii=False,
    )


@function_tool(
    strict_mode=False,
    needs_approval=make_sdk_needs_approval_hook("compile_latex_pdf"),
)
def compile_latex_pdf(project_dir: str) -> str:
    """调用本机 TeX Live 2026（禁用 -shell-escape）安全编译 main.tex 为 PDF 并返回结构化日志摘要。"""
    res = compile_latex_project_safe(project_dir)
    return json.dumps(res, ensure_ascii=False, indent=2)


@function_tool(strict_mode=False)
def audit_citation_portfolio(
    project_dir: str,
    paper_type: str = "research",
    target_journal: str = "",
    venue_type: str = "",
    min_target_journal_refs: int = DEFAULT_MIN_TARGET_JOURNAL_REFS,
) -> str:
    """确定性核验论文引文体系与 BibTeX 配额硬门禁：
    1) 全量 BibTeX 管理（禁用手写 thebibliography）与正文 \\cite / refs.bib 严格一一对应；
    2) 总有效引文数 >= 30 篇，且研究类 <= 55 篇、综述类 <= 150 篇、学位论文不设上限；
    3) 目标投稿期刊相关文献引用 >= 8 篇（不够时返回精确缺口提示去补检）；
    4) 标出未引用冗余条目、残缺占位元数据与每条引文在正文中的出现位置。

    Args:
        project_dir: LaTeX 论文工程目录路径（支持当前工作区相对路径或绝对路径）。
        paper_type: 论文类型：`research`（研究类，30–55 篇，默认）/ `review`（综述类，30–150 篇）/ `thesis`（学位论文，>=30 篇不设上限）。
        target_journal: 目标投稿期刊全称或标准缩写（如 `Automatica`、`IEEE Transactions on Automatic Control`、`Acta Astronautica`、`Mathematics`、`Applied Mathematics and Optimization`）。
        venue_type: 可选投稿模板 ID（用于辅助回退单一期刊名）。
        min_target_journal_refs: 目标投稿期刊最低引文篇数（默认 8）。
    """
    res = run_citation_portfolio_audit(
        project_dir,
        paper_type=paper_type,
        target_journal=target_journal,
        venue_type=venue_type,
        min_target_journal_refs=min_target_journal_refs,
    )
    return json.dumps(res, ensure_ascii=False, indent=2)


@function_tool(strict_mode=False)
def audit_manuscript_pdf(
    project_dir: str,
    venue_type: str,
    refs_count_in_page_limit: bool = True,
    paper_type: str = "research",
    target_journal: str = "",
) -> str:
    """执行四重确定性成稿审计（源码体裁/出版商强制声明/防作弊 + 编译日志 + PyMuPDF 几何越界与页限 + 引用真值），并附带引文数量与目标期刊配额体检摘要。"""
    report = run_four_layer_manuscript_audit(
        project_dir,
        venue_type,
        refs_count_in_page_limit=refs_count_in_page_limit,
    )
    payload = report.model_dump(mode="json")
    try:
        cite_audit = run_citation_portfolio_audit(
            project_dir,
            paper_type=paper_type,
            target_journal=target_journal,
            venue_type=venue_type,
        )
        payload["citation_portfolio_audit"] = {
            "passed": cite_audit["passed"],
            "paper_type": cite_audit["paper_type"],
            "valid_cited_count": cite_audit["valid_cited_count"],
            "min_required_refs": cite_audit["min_required_refs"],
            "max_allowed_refs": cite_audit["max_allowed_refs"],
            "target_journal": cite_audit["target_journal"],
            "target_journal_cited_count": cite_audit["target_journal_cited_count"],
            "target_journal_min_required": cite_audit["target_journal_min_required"],
            "target_journal_shortfall": cite_audit["target_journal_shortfall"],
            "violations": cite_audit["violations"],
            "warnings": cite_audit["warnings"],
            "actionable_hints": cite_audit["actionable_hints"],
        }
    except Exception:
        pass
    return json.dumps(payload, ensure_ascii=False, indent=2)


@function_tool(strict_mode=False)
def append_verified_bibtex(project_dir: str, bibtex_entries: str) -> str:
    """将已通过 verify_citation_doi 核验的 Springer / MDPI / arXiv / CrossRef BibTeX 条目去重追加写入项目的 refs.bib。"""
    res = append_bibtex_entries_to_project(project_dir, bibtex_entries)
    return json.dumps(res, ensure_ascii=False, indent=2)


@function_tool(strict_mode=False)
def package_arxiv_submission(project_dir: str) -> str:
    """将已编译通过的论文目录打包为符合 arXiv.org 上传规范的 `arxiv_submission.tar.gz`（含 .tex/.bbl/figures，剔除 .aux/.log/.pdf）。"""
    res = package_arxiv_source_bundle(project_dir)
    return json.dumps(res, ensure_ascii=False, indent=2)


@function_tool(strict_mode=False)
def render_pdf_pages_preview(pdf_path: str, pages: Optional[list[int]] = None) -> str:
    """使用 PyMuPDF 将编译好的论文 PDF 渲染为高分 PNG 预览图，便于检查公式断行与双栏排版。"""
    from dynopt.tools.workspace import get_external_workspace_root

    raw_src = Path(pdf_path)
    ext_ws = get_external_workspace_root()
    src = (ext_ws / raw_src).resolve() if (not raw_src.is_absolute() and ext_ws is not None) else raw_src.resolve()
    _validate_project_dir_safe(src.parent)
    if not src.is_file():
        return json.dumps({"success": False, "message": f"PDF 文件不存在: {src}"}, ensure_ascii=False)
    out_dir = src.parent / "previews"
    out_dir.mkdir(exist_ok=True)
    rendered: list[str] = []
    with fitz.open(src) as doc:
        target_pages = pages if pages else list(range(1, len(doc) + 1))
        for pno in target_pages:
            if 1 <= pno <= len(doc):
                pix = doc[pno - 1].get_pixmap(dpi=180)
                out_png = out_dir / f"page_{pno:02d}.png"
                pix.save(str(out_png))
                rendered.append(str(out_png))
    return json.dumps({"success": True, "rendered_pngs": rendered}, ensure_ascii=False, indent=2)


# ============================================================================
# 论文方向写作规范技能包库（3 层渐进式披露：L1 极简目录 -> L2 NORM.md 总架构 -> L3 references/*.md 分节细则 -> L4 scripts 确定性体检）
# ============================================================================

DEFAULT_WRITING_NORM_ID = "spacecraft_control_rl_dl"
THEORY_WRITING_NORM_ID = "theory_proof_and_simulation"
MFG_WRITING_NORM_ID = "differential_and_mean_field_games"
NUMERICAL_OC_WRITING_NORM_ID = "numerical_optimal_control_trajectory"
PINN_WRITING_NORM_ID = "pinn_and_operator_learning"
RL_METHODS_WRITING_NORM_ID = "reinforcement_learning_methods"
LEARNING_THEORY_WRITING_NORM_ID = "learning_theory_and_online_learning"
MARL_WRITING_NORM_ID = "multi_agent_and_game_learning"

BUILTIN_WRITING_NORM_IDS: tuple[str, ...] = (
    DEFAULT_WRITING_NORM_ID,
    THEORY_WRITING_NORM_ID,
    MFG_WRITING_NORM_ID,
    NUMERICAL_OC_WRITING_NORM_ID,
    PINN_WRITING_NORM_ID,
    RL_METHODS_WRITING_NORM_ID,
    LEARNING_THEORY_WRITING_NORM_ID,
    MARL_WRITING_NORM_ID,
)

_ACTIVE_WRITING_NORMS_DIR: Optional[Path] = None

_WRITING_NORM_ALIASES: dict[str, str] = {
    # 第一类：航天动力学与制导控制（工程实作型）
    "class1": DEFAULT_WRITING_NORM_ID,
    "class_1": DEFAULT_WRITING_NORM_ID,
    "第一类": DEFAULT_WRITING_NORM_ID,
    "writing_norm": DEFAULT_WRITING_NORM_ID,
    "spacecraft": DEFAULT_WRITING_NORM_ID,
    "aerospace": DEFAULT_WRITING_NORM_ID,
    "spacecraft_rl": DEFAULT_WRITING_NORM_ID,
    "spacecraft_control": DEFAULT_WRITING_NORM_ID,
    "rl_dl": DEFAULT_WRITING_NORM_ID,
    "asr": DEFAULT_WRITING_NORM_ID,
    "acta_astronautica": DEFAULT_WRITING_NORM_ID,
    # 第二类：脉冲控制与冲量最优控制理论（定理推导加仿真验证型）
    "class2": THEORY_WRITING_NORM_ID,
    "class_2": THEORY_WRITING_NORM_ID,
    "第二类": THEORY_WRITING_NORM_ID,
    "writing_norm_theory": THEORY_WRITING_NORM_ID,
    "theory": THEORY_WRITING_NORM_ID,
    "theory_norm": THEORY_WRITING_NORM_ID,
    "proof": THEORY_WRITING_NORM_ID,
    "qvi": THEORY_WRITING_NORM_ID,
    "hjbi": THEORY_WRITING_NORM_ID,
    "hjbi_qvi": THEORY_WRITING_NORM_ID,
    "viscosity": THEORY_WRITING_NORM_ID,
    "impulse_theory": THEORY_WRITING_NORM_ID,
    "adp_theory": THEORY_WRITING_NORM_ID,
    "amo": THEORY_WRITING_NORM_ID,
    # 第三类：微分博弈与平均场博弈
    "class3": MFG_WRITING_NORM_ID,
    "class_3": MFG_WRITING_NORM_ID,
    "第三类": MFG_WRITING_NORM_ID,
    "mfg": MFG_WRITING_NORM_ID,
    "mean_field": MFG_WRITING_NORM_ID,
    "mean_field_game": MFG_WRITING_NORM_ID,
    "mean_field_games": MFG_WRITING_NORM_ID,
    "differential_game": MFG_WRITING_NORM_ID,
    "differential_games": MFG_WRITING_NORM_ID,
    "hjb_fpk": MFG_WRITING_NORM_ID,
    "lasry_lions": MFG_WRITING_NORM_ID,
    # 第四类：最优控制数值方法与轨迹优化
    "class4": NUMERICAL_OC_WRITING_NORM_ID,
    "class_4": NUMERICAL_OC_WRITING_NORM_ID,
    "第四类": NUMERICAL_OC_WRITING_NORM_ID,
    "numerical_oc": NUMERICAL_OC_WRITING_NORM_ID,
    "trajectory": NUMERICAL_OC_WRITING_NORM_ID,
    "trajectory_optimization": NUMERICAL_OC_WRITING_NORM_ID,
    "scp": NUMERICAL_OC_WRITING_NORM_ID,
    "collocation": NUMERICAL_OC_WRITING_NORM_ID,
    "dilqr": NUMERICAL_OC_WRITING_NORM_ID,
    "ilqr": NUMERICAL_OC_WRITING_NORM_ID,
    "ddp": NUMERICAL_OC_WRITING_NORM_ID,
    # 第五类：物理信息神经网络与算子学习
    "class5": PINN_WRITING_NORM_ID,
    "class_5": PINN_WRITING_NORM_ID,
    "第五类": PINN_WRITING_NORM_ID,
    "pinn": PINN_WRITING_NORM_ID,
    "pinns": PINN_WRITING_NORM_ID,
    "operator_learning": PINN_WRITING_NORM_ID,
    "neural_operator": PINN_WRITING_NORM_ID,
    "fno": PINN_WRITING_NORM_ID,
    "deeponet": PINN_WRITING_NORM_ID,
    "tfc": PINN_WRITING_NORM_ID,
    "xtfc": PINN_WRITING_NORM_ID,
    "sciml": PINN_WRITING_NORM_ID,
    # 第六类：强化学习算法与方法
    "class6": RL_METHODS_WRITING_NORM_ID,
    "class_6": RL_METHODS_WRITING_NORM_ID,
    "第六类": RL_METHODS_WRITING_NORM_ID,
    "rl": RL_METHODS_WRITING_NORM_ID,
    "drl": RL_METHODS_WRITING_NORM_ID,
    "rl_methods": RL_METHODS_WRITING_NORM_ID,
    "rl_algorithm": RL_METHODS_WRITING_NORM_ID,
    "pamdp": RL_METHODS_WRITING_NORM_ID,
    "padqn": RL_METHODS_WRITING_NORM_ID,
    "diffusion_policy": RL_METHODS_WRITING_NORM_ID,
    # 第七类：学习理论与在线学习
    "class7": LEARNING_THEORY_WRITING_NORM_ID,
    "class_7": LEARNING_THEORY_WRITING_NORM_ID,
    "第七类": LEARNING_THEORY_WRITING_NORM_ID,
    "learning_theory": LEARNING_THEORY_WRITING_NORM_ID,
    "online_learning": LEARNING_THEORY_WRITING_NORM_ID,
    "bandit": LEARNING_THEORY_WRITING_NORM_ID,
    "bandits": LEARNING_THEORY_WRITING_NORM_ID,
    "oco": LEARNING_THEORY_WRITING_NORM_ID,
    "regret": LEARNING_THEORY_WRITING_NORM_ID,
    "pac": LEARNING_THEORY_WRITING_NORM_ID,
    "colt": LEARNING_THEORY_WRITING_NORM_ID,
    # 第八类：多智能体学习与博弈学习
    "class8": MARL_WRITING_NORM_ID,
    "class_8": MARL_WRITING_NORM_ID,
    "第八类": MARL_WRITING_NORM_ID,
    "marl": MARL_WRITING_NORM_ID,
    "multi_agent": MARL_WRITING_NORM_ID,
    "multiagent": MARL_WRITING_NORM_ID,
    "game_learning": MARL_WRITING_NORM_ID,
    "ctde": MARL_WRITING_NORM_ID,
    "pursuit_evasion": MARL_WRITING_NORM_ID,
    "self_play": MARL_WRITING_NORM_ID,
}

# 章节别名归一化（跨全部 8 类规范包，按当前激活包真实存在的 ref_id 精准命中）
_SECTION_ALIAS_KEYWORDS: dict[str, tuple[str, ...]] = {
    "01_abstract_keywords": ("abstract", "keyword", "highlight", "msc", "摘要", "关键词"),
    "02_introduction": ("intro", "introduction", "related", "gap", "roadmap", "引言", "组织段", "路线图"),
    "02_introduction_and_related": ("intro", "introduction", "related", "gap", "roadmap", "引言", "相关工作", "路线图"),
    "03_problem_formulation": ("problem", "formulation", "mdp", "pamdp", "lvlh", "convex", "问题建模", "建模", "动力学"),
    "03_model_and_assumptions": ("model", "assumption", "notation", "operator", "hjb", "fpk", "monotonic", "模型", "假设", "记号", "算子", "单调性"),
    "03_problem_and_method": ("problem", "setup", "method", "loss", "weight", "collocation", "问题", "方法", "损失", "权重", "配点"),
    "03_preliminaries_and_method": ("preliminar", "method", "bellman", "pamdp", "definition", "pseudocode", "预备", "方法", "算法", "伪代码"),
    "03_preliminaries_assumptions": ("preliminar", "assumption", "notation", "protocol", "预备", "假设", "记号"),
    "03_problem_and_interaction": ("problem", "setting", "joint", "interaction", "ctde", "markov", "问题", "联合动作", "信息结构", "交互"),
    "04_method_and_algorithm": ("method", "algorithm", "pseudocode", "framework", "依托方法", "主体算法", "算法", "伪代码", "框架图"),
    "04_theorems_and_proofs": ("theorem", "proof", "lemma", "comparison", "verification", "定理", "证明", "引理", "比较定理", "验证定理"),
    "04_equilibrium_and_numerics": ("equilibri", "numeric", "scheme", "stability", "consistency", "monotonic", "convergence", "均衡", "数值格式", "稳定性", "收敛"),
    "04_algorithm_and_properties": ("algorithm", "step", "propert", "complexity", "suboptimal", "real", "算法", "性质", "复杂度", "次优", "实时"),
    "04_training_setup": ("training", "setup", "optimizer", "hyperparam", "adam", "lbfgs", "训练", "配置", "超参", "优化器"),
    "04_experiments_and_hyperparams": ("experiment", "hyperparam", "compute", "hardware", "env", "实验", "超参", "算力", "环境"),
    "04_main_results_and_lower_bounds": ("main", "result", "upper", "lower", "bound", "tight", "regret", "theorem", "主结果", "上界", "下界", "紧性", "定理"),
    "04_method_and_architecture": ("method", "architect", "framework", "communic", "hierarch", "pseudocode", "方法", "架构", "框架图", "通信", "伪代码"),
    "05_experiments": ("experiment", "numerical", "hyperparameter", "ablation", "baseline", "实验", "超参", "基线"),
    "05_verification_simulation": ("simulation", "verification", "solvable", "example", "sensitivity", "仿真", "算例", "参数扫描"),
    "05_numerical_examples": ("numerical", "example", "conservation", "audit", "initial", "guess", "ablation", "timing", "算例", "守恒", "初值", "消融", "计时"),
    "05_results_and_ablation": ("result", "ablation", "sensitivity", "error", "grid", "failure", "seed", "结果", "误差", "消融", "失败模式", "网格"),
    "05_curves_ablation_statistics": ("curve", "ablation", "statist", "seed", "error_bar", "曲线", "消融", "统计", "种子"),
    "05_appendix_proof_engineering": ("appendix", "proof", "contents", "lemma", "routine", "附录", "证明工程", "引理"),
    "05_experiments_and_ablation": ("experiment", "opponent", "self_play", "ablation", "robust", "scale", "实验", "对手", "自博弈", "消融", "鲁棒"),
    "06_discussion_conclusion": ("discussion", "conclusion", "limitation", "future", "declaration", "讨论", "结论", "局限", "限制", "声明", "体例", "排版"),
    "06_limitations_conclusion_appendix": ("limitation", "conclusion", "appendix", "checklist", "future", "局限", "结论", "附录", "声明"),
    "06_experiments_open_problems": ("experiment", "open", "problem", "future", "direction", "conclusion", "短实验", "开放问题", "结论", "未来"),
    "06_conclusion_and_limitations": ("conclusion", "limitation", "scalab", "nonstation", "future", "结论", "局限", "可扩展", "非平稳"),
    "checklist_and_defects": ("checklist", "defect", "quota", "audit", "gate", "配额", "检查表", "缺陷", "自检", "排雷", "门禁"),
    "literature_matrix": ("matrix", "literature", "benchmark", "evidence", "对照表", "横向对照", "样本", "证据"),
}


def set_default_writing_norms_dir(path: Optional[Path | str]) -> None:
    """设置论文写作规范技能包根目录（主要用于零 Token 单元测试隔离）。"""
    global _ACTIVE_WRITING_NORMS_DIR
    _ACTIVE_WRITING_NORMS_DIR = Path(path).resolve() if path is not None else None


def get_writing_norms_dir() -> Path:
    """获取内置论文写作规范技能包根目录（默认 `templates/latex/writing_norms/`）。"""
    if _ACTIVE_WRITING_NORMS_DIR is not None:
        return _ACTIVE_WRITING_NORMS_DIR
    return (get_settings().project_root / "templates" / "latex" / "writing_norms").resolve()


def _parse_simple_yaml_frontmatter(text: str) -> tuple[dict[str, Any], str]:
    """零额外依赖解析 Skill `NORM.md` 顶部的轻量 YAML frontmatter，返回 `(meta, body)`。"""
    if not text.startswith("---"):
        return {}, text
    m = re.match(r"^---\s*\r?\n(.*?)\r?\n---\s*(?:\r?\n|$)", text, flags=re.DOTALL)
    if not m:
        return {}, text
    raw_yaml = m.group(1)
    body = text[m.end() :]
    meta: dict[str, Any] = {}
    cur_list_key: Optional[str] = None
    for raw_line in raw_yaml.splitlines():
        line = raw_line.rstrip()
        if not line.strip() or line.strip().startswith("#"):
            continue
        if re.match(r"^\s*-\s+", line) and cur_list_key is not None:
            val = re.sub(r"^\s*-\s+", "", line).strip().strip('"').strip("'")
            if val:
                meta.setdefault(cur_list_key, []).append(val)
            continue
        kv = re.match(r"^([A-Za-z0-9_\-]+)\s*:\s*(.*)$", line.strip())
        if kv:
            k = kv.group(1).strip()
            v = kv.group(2).strip().strip('"').strip("'")
            if v == "":
                meta[k] = []
                cur_list_key = k
            else:
                meta[k] = v
                cur_list_key = None
    return meta, body


def _parse_class_index(raw_val: Any) -> int:
    try:
        return int(str(raw_val).strip())
    except Exception:
        return 999


def _parse_single_md_norm(md_path: Path) -> dict[str, Any]:
    """兼容读取直接放在 `writing_norms/` 下的单文件 `.md` 规范。"""
    raw = md_path.read_text(encoding="utf-8", errors="replace")
    meta, body = _parse_simple_yaml_frontmatter(raw)
    title = str(meta.get("title") or md_path.stem)
    scope = str(meta.get("summary") or "")
    sections: list[str] = []
    for raw_line in body.splitlines():
        line = raw_line.strip()
        if line.startswith("# ") and title == md_path.stem:
            title = line[2:].strip()
        elif line.startswith("适用范围：") and not scope:
            scope = line[len("适用范围：") :].strip()
        elif line.startswith("## "):
            sections.append(line[3:].strip())
    return {
        "norm_id": str(meta.get("norm_id") or md_path.stem),
        "class_index": _parse_class_index(meta.get("class_index")),
        "core_focus": str(meta.get("core_focus") or ""),
        "title": title,
        "layout": "single_file",
        "scope": scope,
        "target_venues": list(meta.get("target_venues") or []),
        "triggers": list(meta.get("triggers") or []),
        "sections": sections,
        "references": [],
        "has_audit_script": False,
        "char_count": len(body),
        "path": str(md_path.resolve()),
    }


def _parse_skill_package_norm(pkg_dir: Path) -> Optional[dict[str, Any]]:
    """解析目录式写作规范技能包（`<pkg>/NORM.md` + `references/*.md` + `scripts/rule_spec.json`）。"""
    entry_file = pkg_dir / "NORM.md"
    if not entry_file.is_file():
        entry_file = pkg_dir / "SKILL.md"
    if not entry_file.is_file():
        return None

    raw = entry_file.read_text(encoding="utf-8", errors="replace")
    meta, body = _parse_simple_yaml_frontmatter(raw)
    title = str(meta.get("title") or pkg_dir.name)
    scope = str(meta.get("summary") or "")
    sections: list[str] = []
    for raw_line in body.splitlines():
        line = raw_line.strip()
        if line.startswith("# ") and title == pkg_dir.name:
            title = line[2:].strip()
        elif line.startswith("适用范围：") and not scope:
            scope = line[len("适用范围：") :].strip()
        elif line.startswith("## "):
            sections.append(line[3:].strip())

    refs_dir = pkg_dir / "references"
    references: list[dict[str, Any]] = []
    if refs_dir.is_dir():
        for rf in sorted(refs_dir.glob("*.md"), key=lambda p: p.name.lower()):
            if rf.name.startswith(".") or rf.name.startswith("_"):
                continue
            rtxt = rf.read_text(encoding="utf-8", errors="replace")
            r_title = rf.stem
            for ln in rtxt.splitlines():
                if ln.strip().startswith("# "):
                    r_title = ln.strip()[2:].strip()
                    break
            references.append(
                {
                    "ref_id": rf.stem,
                    "title": r_title,
                    "char_count": len(rtxt),
                    "path": str(rf.resolve()),
                }
            )

    rule_spec_path = pkg_dir / "scripts" / "rule_spec.json"
    return {
        "norm_id": str(meta.get("norm_id") or pkg_dir.name),
        "class_index": _parse_class_index(meta.get("class_index")),
        "core_focus": str(meta.get("core_focus") or ""),
        "title": title,
        "layout": "skill_package",
        "scope": scope,
        "target_venues": list(meta.get("target_venues") or []),
        "triggers": list(meta.get("triggers") or []),
        "sections": sections,
        "references": references,
        "has_audit_script": rule_spec_path.is_file(),
        "rule_spec_path": str(rule_spec_path.resolve()) if rule_spec_path.is_file() else "",
        "char_count": len(body),
        "path": str(entry_file.resolve()),
        "package_dir": str(pkg_dir.resolve()),
    }


def discover_writing_norms() -> list[dict[str, Any]]:
    """动态扫描 `templates/latex/writing_norms/`，按大类编号排序，同时支持 Skill 技能包目录与单文件 `.md` 规范热发现。"""
    norms_dir = get_writing_norms_dir()
    if not norms_dir.is_dir():
        return []
    items: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    # 1. 优先发现完整技能包目录（<id>/NORM.md + references/ + scripts/）
    for child in sorted(norms_dir.iterdir(), key=lambda p: p.name.lower()):
        if not child.is_dir() or child.name.startswith(".") or child.name.startswith("_"):
            continue
        parsed = _parse_skill_package_norm(child)
        if parsed is not None and parsed["norm_id"] not in seen_ids:
            seen_ids.add(parsed["norm_id"])
            items.append(parsed)

    # 2. 向后兼容：也热发现直接放入根目录的独立 .md 规范文件
    for md_path in sorted(norms_dir.glob("*.md"), key=lambda p: p.name.lower()):
        if md_path.name.startswith("_") or md_path.name.startswith("."):
            continue
        parsed = _parse_single_md_norm(md_path)
        if parsed["norm_id"] not in seen_ids:
            seen_ids.add(parsed["norm_id"])
            items.append(parsed)

    items.sort(key=lambda x: (int(x.get("class_index", 999)), str(x.get("norm_id", ""))))
    return items


def _resolve_writing_norm_item(norm_id: str) -> Optional[dict[str, Any]]:
    raw = (norm_id or DEFAULT_WRITING_NORM_ID).strip()
    clean = re.sub(r"[\s\-]+", "_", raw.lower())
    if clean.endswith(".md"):
        clean = clean[:-3]
    canonical = _WRITING_NORM_ALIASES.get(clean, clean)

    norms = discover_writing_norms()
    for item in norms:
        if item["norm_id"].lower() == canonical:
            return item
    for item in norms:
        nid = item["norm_id"].lower()
        title_low = item["title"].lower()
        trig_text = " ".join(item.get("triggers") or []).lower()
        if clean in nid or raw.lower() in title_low or (len(raw) >= 2 and raw.lower() in trig_text):
            return item
    return None


def _match_package_reference(
    references: list[dict[str, Any]],
    section_query: str,
) -> Optional[dict[str, Any]]:
    """按精确 ID、中英文别名或标题关键词精准匹配 Skill 包 `references/` 下的对应章节文件。"""
    q_raw = (section_query or "").strip()
    if not q_raw or not references:
        return None
    q_low = q_raw.lower()
    q_clean = re.sub(r"[\s\-]+", "_", q_low)
    if q_clean.endswith(".md"):
        q_clean = q_clean[:-3]
    if q_clean.endswith(".tex"):
        q_clean = q_clean[:-4]

    # 1. 精确 ref_id 或子串匹配
    for ref in references:
        if ref["ref_id"].lower() == q_clean:
            return ref
    for ref in references:
        if q_clean in ref["ref_id"].lower() or q_low in ref["title"].lower():
            return ref

    # 2. 按中英文别名表匹配（如 introduction / 引言 -> 02_introduction）
    ref_map = {r["ref_id"].lower(): r for r in references}
    for target_id, keywords in _SECTION_ALIAS_KEYWORDS.items():
        if target_id in ref_map and any(kw in q_low for kw in keywords):
            return ref_map[target_id]

    # 3. 兜底在各 reference 正文中检索关键词
    for ref in references:
        txt = Path(ref["path"]).read_text(encoding="utf-8", errors="replace").lower()
        if q_low in txt:
            return ref
    return None


def _extract_norm_sections(text: str, section_query: str) -> str:
    """兼容单文件 `.md` 规范：按二级标题 `## ` 过滤指定章节。"""
    q = (section_query or "").strip().lower()
    if not q:
        return text
    blocks = re.split(r"(?m)(?=^## )", text)
    matched = [b.strip() for b in blocks if b.lstrip().startswith("## ") and q in b.splitlines()[0].lower()]
    if matched:
        return "\n\n".join(matched)
    matched_body = [b.strip() for b in blocks if b.lstrip().startswith("## ") and q in b.lower()]
    if matched_body:
        return "\n\n".join(matched_body[:3])
    return text


_UNIVERSAL_LAUNCH_PRINCIPLE_KEYWORDS: tuple[str, ...] = (
    "launch_principle",
    "launch_event",
    "anti_defensive",
    "defensive_writing",
    "发布会原则",
    "避免防御性写作",
    "防防御性写作",
    "防御性写作",
)

_DEFENSIVE_WRITING_PATTERNS: tuple[tuple[str, str], ...] = (
    (r"遗憾的是|令人遗憾", "避免使用情绪化自我削弱措辞（「遗憾的是/令人遗憾」）"),
    (r"仍明显落后|明显落后于|仍处于劣势|仍有较大差距|未能超越", "不占优指标不说“落后/输”，改从目标差异或合理权衡解释"),
    (r"效果有限|表现不佳|提升有限|改善有限|略有不足", "禁止自我矮化表达（「效果有限/表现不佳」），围绕最强优势正面陈述"),
    (r"\b(?:unfortunately|regrettably|sadly|disappointingly)\b", "Avoid apologetic/self-weakening adverbs (unfortunately/regrettably)"),
    (r"\bstill\s+lags?\s+(?:significantly|clearly|far)\s+behind\b|\bclearly\s+inferior\b", "Reframe non-leading metrics via objective differences or principled trade-offs rather than admitting defeat"),
    (r"\blimited\s+effectiveness\b|\bfails?\s+to\s+outperform\b|\bfalls?\s+short\s+of\b|\bour\s+method\s+struggles?\s+to\b", "Remove self-defeating phrasing and lead with core verified advantages"),
)


def _scan_defensive_writing_phrases(tex_text: str) -> list[dict[str, str]]:
    """确定性扫描论文正文中的防御性/自我削弱措辞（跳过注释与公式块）。"""
    prose = re.sub(
        r"\$\$[\s\S]*?\$\$|\$[^$\n]+\$|\\\([\s\S]*?\\\)|\\\[[\s\S]*?\\\]"
        r"|\\begin\{(?:equation|align|gather|multline|thebibliography)\*?\}[\s\S]*?\\end\{(?:equation|align|gather|multline|thebibliography)\*?\}"
        r"|\\cite[a-z]*\*?\{[^}]*\}",
        " ",
        tex_text,
    )
    hits: list[dict[str, str]] = []
    seen_matches: set[str] = set()
    for pat, advice in _DEFENSIVE_WRITING_PATTERNS:
        for m in re.finditer(pat, prose, flags=re.IGNORECASE):
            matched_text = m.group(0).strip()
            key = matched_text.lower()
            if key in seen_matches:
                continue
            seen_matches.add(key)
            hits.append({"phrase": matched_text, "advice": advice})
    return hits


def read_writing_norm_content(
    norm_id: str = DEFAULT_WRITING_NORM_ID,
    *,
    section: str = "",
) -> dict[str, Any]:
    """L2/L3 渐进读取：section 留空返回 L2 总体论文架构（NORM.md）；传入 section 时仅加载该节对应的 L3 reference 细则（支持通用发布会原则）。"""
    sec_q = (section or "").strip()
    if sec_q and any(kw in sec_q.lower() for kw in _UNIVERSAL_LAUNCH_PRINCIPLE_KEYWORDS):
        principle_file = get_writing_norms_dir() / "_anti_defensive_writing.md"
        if principle_file.is_file():
            p_text = principle_file.read_text(encoding="utf-8", errors="replace").strip()
            return {
                "status": "ok",
                "level": "universal_principle",
                "norm_id": (norm_id or DEFAULT_WRITING_NORM_ID),
                "title": "避免防御性写作规则（发布会原则）",
                "ref_id": "_anti_defensive_writing",
                "ref_title": "避免防御性写作规则（发布会原则 / Launch-Event Writing Principle）",
                "section_filter": sec_q,
                "char_count": len(p_text),
                "content": p_text,
            }

    item = _resolve_writing_norm_item(norm_id)
    if item is None:
        avail = [it["norm_id"] for it in discover_writing_norms()]
        return {
            "status": "error",
            "message": f"未找到写作规范 `{norm_id}`；当前内置规范：{avail}",
        }

    if item["layout"] == "skill_package":
        refs = item.get("references") or []
        ref_index = [{"ref_id": r["ref_id"], "title": r["title"], "char_count": r["char_count"]} for r in refs]
        if sec_q:
            matched_ref = _match_package_reference(refs, sec_q)
            if matched_ref is None:
                return {
                    "status": "error",
                    "norm_id": item["norm_id"],
                    "message": f"规范 `{item['norm_id']}` 下未找到章节 `{sec_q}`；可用 section 参数：{[r['ref_id'] for r in refs]}",
                    "available_references": ref_index,
                }
            ref_text = Path(matched_ref["path"]).read_text(encoding="utf-8", errors="replace").strip()
            return {
                "status": "ok",
                "level": "L3_section_reference",
                "norm_id": item["norm_id"],
                "title": item["title"],
                "ref_id": matched_ref["ref_id"],
                "ref_title": matched_ref["title"],
                "section_filter": sec_q,
                "char_count": len(ref_text),
                "content": ref_text,
            }

        raw_entry = Path(item["path"]).read_text(encoding="utf-8", errors="replace")
        _, body = _parse_simple_yaml_frontmatter(raw_entry)
        clean_body = body.strip()
        return {
            "status": "ok",
            "level": "L2_overall_architecture",
            "norm_id": item["norm_id"],
            "title": item["title"],
            "scope": item["scope"],
            "target_venues": item["target_venues"],
            "sections": item["sections"],
            "available_references": ref_index,
            "has_audit_script": item["has_audit_script"],
            "char_count": len(clean_body),
            "content": clean_body,
        }

    # 单文件 .md 兼容分支
    raw_single = Path(item["path"]).read_text(encoding="utf-8", errors="replace")
    _, body_single = _parse_simple_yaml_frontmatter(raw_single)
    selected = _extract_norm_sections(body_single, sec_q) if sec_q else body_single.strip()
    return {
        "status": "ok",
        "level": "single_file",
        "norm_id": item["norm_id"],
        "title": item["title"],
        "scope": item["scope"],
        "sections": item["sections"],
        "section_filter": sec_q,
        "char_count": len(selected),
        "content": selected,
    }


def render_paper_writer_norms_block(
    *,
    active_norm_id: Optional[str] = None,
    secondary_norm_id: Optional[str] = None,
    loaded_sections: Optional[list[str]] = None,
) -> str:
    """生成极精简的 L1 渐进式披露引导块（绝不把 8 套二十多万字规范硬塞进每轮系统提示词）。

    - 未选定规范时：仅注入所有内置规范技能包的 1 行定类判据索引（~1100 字符），要求先判后写并调用 `select_writing_norm`；
    - 已选定规范后：仅展示已锁定规范的 `references/` 分节清单与已加载进度，其余无关规范 0 字符进入上下文。
    """
    norms = discover_writing_norms()
    if not norms:
        return ""

    if active_norm_id:
        active_item = _resolve_writing_norm_item(active_norm_id)
        if active_item is not None:
            loaded_set = set(loaded_sections or [])
            lines = [
                f"【当前已激活论文写作规范技能包：`{active_item['norm_id']}`（{active_item['title']}）】",
            ]
            if secondary_norm_id:
                sec_item = _resolve_writing_norm_item(secondary_norm_id)
                if sec_item is not None:
                    lines.append(f"叠加副规范（混合型）：`{sec_item['norm_id']}`（{sec_item['title']}）")
            refs = active_item.get("references") or []
            if refs:
                lines.append("按章按需加载清单（进入某节动笔前，必须先调 `load_writing_norm_section(section=...)` 读取对应细则）：")
                for r in refs:
                    tag = "已读取" if f"{active_item['norm_id']}:{r['ref_id']}" in loaded_set else "待按需读取"
                    lines.append(f"- `{r['ref_id']}`：{r['title']} [{tag}]")
            lines.append("全部章节写完后，先读取 `checklist_and_defects` 并运行 `audit_writing_norm_compliance(project_dir)` 执行确定性规范体检，再编译审稿。")
            return "\n".join(lines)

    lines = [
        "【内置八类论文写作规范技能包目录（L1 先判后写，按主贡献单选加载，绝不浪费无关 Token）】",
    ]
    for item in norms:
        focus = item.get("core_focus") or ""
        focus_tag = f"主贡献={focus}；" if focus else ""
        ref_cnt = len(item.get("references") or [])
        lines.append(
            f"- `{item['norm_id']}`：{item['title']}（{focus_tag}{ref_cnt} 节细则 + 体检脚本）"
        )
    lines.append(
        "强制三步流：① 先按主贡献判类并调 `select_writing_norm(norm_id=...)` 锁定唯一主规范与总体架构（混类加传 `secondary_norm_id`），未选规范 0 字符进提示词；"
        "② 每进入具体一节先调 `load_writing_norm_section(section=...)` 仅拉该节细则；"
        "③ 终稿前调 `audit_writing_norm_compliance(project_dir)` 零 Token 硬体检，再编译审稿。"
    )
    return "\n".join(lines)


def _strip_tex_comments_simple(tex: str) -> str:
    return "\n".join(re.sub(r"(?<!\\)%.*$", "", ln) for ln in tex.splitlines())


def _extract_latex_abstract(full_tex: str) -> str:
    m = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", full_tex, flags=re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()
    m_cmd = re.search(r"\\abstract\{((?:[^{}]|\{[^{}]*\})+)\}", full_tex, flags=re.DOTALL)
    if m_cmd:
        return m_cmd.group(1).strip()
    return ""


def _count_abstract_words(abstract_tex: str) -> int:
    # 剥离常见 LaTeX 命令外壳但保留其文本参数，准确统计英文/中英混合词数
    cleaned = re.sub(r"\\(?:cite|ref|eqref|label)\*?\{[^}]*\}", " ", abstract_tex)
    cleaned = re.sub(r"\\[A-Za-z]+\*?(\[[^\]]*\])?\{([^{}]*)\}", r" \2 ", cleaned)
    cleaned = re.sub(r"\\[A-Za-z]+\*?", " ", cleaned)
    cleaned = re.sub(r"[{}$~\\]", " ", cleaned)
    en_words = re.findall(r"[A-Za-z0-9]+(?:[-'][A-Za-z0-9]+)*", cleaned)
    zh_chars = re.findall(r"[\u4e00-\u9fff]", cleaned)
    return len(en_words) + len(zh_chars)


def run_writing_norm_compliance_audit(
    project_dir: Path | str,
    *,
    norm_id: str = DEFAULT_WRITING_NORM_ID,
) -> dict[str, Any]:
    """L4 确定性写作规范脚本体检器：基于技能包 `scripts/rule_spec.json` 静态核验 LaTeX 论文结构、摘要红线与必备要素。"""
    item = _resolve_writing_norm_item(norm_id)
    if item is None:
        return {"status": "error", "passed": False, "message": f"未找到写作规范 `{norm_id}`。"}
    rule_path_str = item.get("rule_spec_path") or ""
    if not rule_path_str or not Path(rule_path_str).is_file():
        return {"status": "error", "passed": False, "message": f"规范 `{item['norm_id']}` 未配置 scripts/rule_spec.json 体检规则。"}

    from dynopt.tools.workspace import get_external_workspace_root

    raw_proj = Path(project_dir)
    ext_ws = get_external_workspace_root()
    proj = (ext_ws / raw_proj).resolve() if (not raw_proj.is_absolute() and ext_ws is not None) else raw_proj.resolve()
    if not proj.is_dir():
        return {"status": "error", "passed": False, "message": f"论文工程目录不存在：{project_dir}"}

    tex_files: list[Path] = []
    main_tex = proj / "main.tex"
    if main_tex.is_file():
        tex_files.append(main_tex)
    sec_dir = proj / "sections"
    if sec_dir.is_dir():
        tex_files.extend(sorted(sec_dir.glob("*.tex"), key=lambda p: p.name.lower()))
    if not tex_files:
        tex_files = sorted(proj.glob("*.tex"), key=lambda p: p.name.lower())
    if not tex_files:
        return {"status": "error", "passed": False, "message": f"目录中未找到 .tex 源码文件：{project_dir}"}

    combined_tex = "\n\n".join(
        _strip_tex_comments_simple(tf.read_text(encoding="utf-8", errors="ignore"))
        for tf in tex_files
    )
    spec = json.loads(Path(rule_path_str).read_text(encoding="utf-8"))

    passed_checks: list[str] = []
    violations: list[str] = []
    warnings: list[str] = []
    fix_hints: list[str] = []

    # 1. 摘要硬规则体检（词数区间、0 公式/0 展示公式、0 引用、数字/渐近率锚点、禁语）
    abs_spec = spec.get("abstract") or {}
    abs_tex = _extract_latex_abstract(combined_tex)
    abs_words = _count_abstract_words(abs_tex) if abs_tex else 0
    if not abs_tex:
        violations.append("未检测到摘要内容（\\begin{abstract}...\\end{abstract}）。")
        fix_hints.append("按 01_abstract_keywords 细则补齐结构化摘要。")
    else:
        min_w = int(abs_spec.get("min_words", 150))
        rec_min = int(abs_spec.get("recommended_min_words", min_w))
        rec_max = int(abs_spec.get("recommended_max_words", 260))
        max_w = int(abs_spec.get("max_words", 300))
        if abs_words < min_w or abs_words > max_w:
            violations.append(f"摘要词数为 {abs_words}，超出允许区间 [{min_w}, {max_w}]（推荐 {rec_min}-{rec_max} 词）。")
            fix_hints.append(f"将摘要调整至 {rec_min}-{rec_max} 词（4 到 6 句）。")
        elif abs_words < rec_min or abs_words > rec_max:
            warnings.append(f"摘要词数为 {abs_words}，略偏离推荐区间 [{rec_min}, {rec_max}]。")
        else:
            passed_checks.append(f"摘要词数合规（{abs_words} 词，在推荐区间 {rec_min}-{rec_max} 内）")

        if abs_spec.get("forbid_math"):
            if re.search(r"\$[^$]+\$|\\begin\{(?:equation|align|gather)|\\\(|\\\[", abs_tex):
                violations.append("摘要中出现数学公式或 $...$ 符号（违反摘要 0 公式红线）。")
                fix_hints.append("移除摘要中的所有公式与未定义数学符号，改用自然学术表述。")
            else:
                passed_checks.append("摘要满足 0 公式红线")
        elif abs_spec.get("forbid_display_math"):
            if re.search(r"\$\$[\s\S]*?\$\$|\\begin\{(?:equation|align|gather)|\\\[", abs_tex):
                violations.append("摘要中出现展示公式环境（违反摘要 0 展示公式红线）。")
                fix_hints.append("移除摘要中的独立展示公式，仅保留极简行内渐近率或自然学术表述。")
            else:
                passed_checks.append("摘要满足 0 展示公式红线")

        if abs_spec.get("forbid_citations"):
            if re.search(r"\\cite[a-z]*\*?\{", abs_tex):
                violations.append("摘要中出现文献引用 \\cite{...}（违反摘要 0 引用红线）。")
                fix_hints.append("删除摘要中的 \\cite 引用，移至引言综述段。")
            else:
                passed_checks.append("摘要满足 0 引用红线")

        abs_prose = re.sub(
            r"\$\$[\s\S]*?\$\$|\$[^$]+\$|\\\([\s\S]*?\\\)|\\\[[\s\S]*?\\\]|\\begin\{(?:equation|align|gather)\*?\}[\s\S]*?\\end\{(?:equation|align|gather)\*?\}|\\cite[a-z]*\*?\{[^}]*\}",
            " ",
            abs_tex,
        )
        numeric_anchor_re = (
            r"\b\d+(?:\.\d+)?\s*(?:\\?%|(?:fold|x|times|ms|s|km|m/s|orders?\s+of\s+magnitude)\b)"
            r"|\b\d+(?:\.\d+)?e[+-]?\d+\b"
            r"|\b10\^\{?-?\d+\}?"
            r"|\b\d+\.\d+\b"
        )
        rate_anchor_re = (
            r"(?:\\tilde\{?O\}?|\\mathcal\{O\}|\\Omega|\\Theta|\bO)\s*\([^)]+\)"
            r"|polylog|minimax\s+optimal|regret\s+bound|sample\s+complexity"
        )

        if abs_spec.get("require_numeric_anchor"):
            if re.search(numeric_anchor_re, abs_prose, re.IGNORECASE):
                passed_checks.append("摘要包含可核验量化数字锚点")
            else:
                violations.append("摘要缺少量化数字锚点（避免纯定性反例）。")
                fix_hints.append("在摘要结果句补入 1 到 2 个已由实验核验的关键数字锚点（如成功率、加速比、误差量级或回报增幅）。")
        elif abs_spec.get("require_rate_or_numeric_anchor"):
            if re.search(rate_anchor_re, abs_tex, re.IGNORECASE) or re.search(numeric_anchor_re, abs_prose, re.IGNORECASE):
                passed_checks.append("摘要包含渐近率/紧性界或量化锚点")
            else:
                violations.append("摘要缺少渐近率、上下界紧性或量化锚点。")
                fix_hints.append("在摘要主结果句补入精确渐近率（如 O(.) / \\Omega(.)）或紧性改进结论。")

        for phrase_rule in abs_spec.get("forbid_abstract_phrases") or []:
            p_pat = str(phrase_rule.get("pattern") or "")
            p_msg = str(phrase_rule.get("message") or f"摘要触发禁用表述：{p_pat}")
            if p_pat and re.search(p_pat, abs_prose, re.IGNORECASE):
                violations.append(p_msg)
                fix_hints.append("按 01_abstract_keywords 细则改写摘要表述，紧扣本类论文核心证据形态。")

    # 2. 必备章节与规范要素正则核验
    for rule in spec.get("required_patterns") or []:
        pats = rule.get("patterns") or []
        matched = any(re.search(p, combined_tex, flags=re.IGNORECASE | re.DOTALL) for p in pats)
        label = str(rule.get("label") or rule.get("id"))
        if matched:
            passed_checks.append(label)
        else:
            sev = str(rule.get("severity") or "warning").lower()
            hint = str(rule.get("fix_hint") or "")
            if sev == "violation":
                violations.append(f"缺失必备规范要素：{label}")
            else:
                warnings.append(f"建议补齐规范要素：{label}")
            if hint:
                fix_hints.append(hint)

    # 3. 占位符残留检查（[DATA_NEEDED] / [CITATION_NEEDED] / TODO / TBD）
    found_placeholders: list[str] = []
    for p_re in spec.get("forbidden_placeholders") or []:
        for m in re.finditer(p_re, combined_tex):
            found_placeholders.append(m.group(0))
    if found_placeholders:
        uniq = sorted(set(found_placeholders))[:8]
        violations.append(f"正文残留未填补占位符：{', '.join(uniq)}")
        fix_hints.append("基于真实实验产物与核验 BibTeX 替换所有占位符，严禁带占位符投稿。")
    else:
        passed_checks.append("零未填补占位符残留")

    # 4. 避免防御性写作（发布会原则）措辞扫描
    defensive_hits = _scan_defensive_writing_phrases(combined_tex)
    defensive_writing_warnings: list[str] = []
    if defensive_hits:
        phrases_preview = "、".join(h["phrase"] for h in defensive_hits[:8])
        msg = f"检测到防御性/自我削弱措辞（违反发布会原则）：{phrases_preview}"
        defensive_writing_warnings.append(msg)
        warnings.append(msg)
        fix_hints.append(
            "请遵循「避免防御性写作·发布会原则」改写上述表达（可调 load_writing_norm_section(section='launch_principle') 查看中英改写对照）："
            "不占优结果从目标差异或合理权衡解释，主动点明核心优势，严禁替审稿人总结弱点。"
        )
    else:
        passed_checks.append("零防御性自我削弱措辞（符合发布会原则）")

    return {
        "status": "ok",
        "norm_id": item["norm_id"],
        "norm_title": item["title"],
        "project_dir": str(proj),
        "files_checked": [tf.name for tf in tex_files],
        "abstract_word_count": abs_words,
        "passed": len(violations) == 0,
        "passed_checks": passed_checks,
        "violations": violations,
        "warnings": warnings,
        "defensive_writing_warnings": defensive_writing_warnings,
        "fix_hints": fix_hints,
    }


@function_tool(strict_mode=False)
def list_writing_norms() -> str:
    """L1 工具：列出 PaperWriter 已内置的全部 8 大类论文写作规范技能包目录、主贡献判据、适用期刊与分节索引。"""
    norms = discover_writing_norms()
    compact = [
        {
            "class_index": n.get("class_index"),
            "norm_id": n["norm_id"],
            "core_focus": n.get("core_focus", ""),
            "title": n["title"],
            "layout": n["layout"],
            "scope": n["scope"],
            "target_venues": n["target_venues"],
            "triggers": n["triggers"],
            "reference_ids": [r["ref_id"] for r in (n.get("references") or [])],
            "has_audit_script": n["has_audit_script"],
        }
        for n in norms
    ]
    return json.dumps(
        {
            "status": "ok",
            "total": len(compact),
            "default_norm_id": DEFAULT_WRITING_NORM_ID,
            "builtin_norm_ids": list(BUILTIN_WRITING_NORM_IDS),
            "norms": compact,
        },
        ensure_ascii=False,
        indent=2,
    )


@function_tool(strict_mode=False)
def select_writing_norm(
    ctx: RunContextWrapper[Any],
    norm_id: str,
    secondary_norm_id: str = "",
) -> str:
    """L2 工具：选定并锁定本次论文使用的写作规范技能包（覆盖全部 8 大类），写入 RunState 并返回该规范的总体论文架构（NORM.md）与分节索引。

    调用后，其余 7 类无关规范 0 字符进入系统提示词；随后在撰写每个具体章节前调用 `load_writing_norm_section` 按需读取对应细则即可。

    Args:
        norm_id: 主写作规范标识或大类别名（`class1`..`class8` / `spacecraft_control_rl_dl` / `theory_proof_and_simulation` / `differential_and_mean_field_games` / `numerical_optimal_control_trajectory` / `pinn_and_operator_learning` / `reinforcement_learning_methods` / `learning_theory_and_online_learning` / `multi_agent_and_game_learning`）。
        secondary_norm_id: 可选；仅混类论文（按主贡献定主类，需补足次要体例）时传入另一套副规范标识。
    """
    primary = read_writing_norm_content(norm_id, section="")
    if primary.get("status") != "ok":
        return json.dumps(primary, ensure_ascii=False, indent=2)

    state = getattr(ctx, "context", None)
    canonical_primary = primary["norm_id"]
    canonical_secondary: Optional[str] = None
    secondary_overview: Optional[dict[str, Any]] = None

    if secondary_norm_id.strip():
        sec_res = read_writing_norm_content(secondary_norm_id, section="")
        if sec_res.get("status") == "ok" and sec_res["norm_id"] != canonical_primary:
            canonical_secondary = sec_res["norm_id"]
            secondary_overview = {
                "norm_id": sec_res["norm_id"],
                "title": sec_res["title"],
                "available_references": sec_res.get("available_references", []),
            }

    if state is not None and hasattr(state, "active_writing_norm"):
        state.active_writing_norm = canonical_primary
        state.secondary_writing_norm = canonical_secondary
        state.loaded_writing_sections = []

    payload: dict[str, Any] = {
        **primary,
        "activated_in_run_state": state is not None,
        "secondary_norm": secondary_overview,
        "next_step": "进入具体章节写作（如引言、建模/假设、方法/算法/定理、训练设置、实验/仿真、附录、局限/结论、摘要）前，请先调用 load_writing_norm_section(section='<ref_id>') 加载该节详细规范。",
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


@function_tool(strict_mode=False)
def load_writing_norm_section(
    ctx: RunContextWrapper[Any],
    section: str,
    norm_id: str = "",
) -> str:
    """L3 工具：进入具体写作章节前，按需加载该章节对应的详细规范、句式模板、证明/算法骨架或检查表（单次仅拉取这一节，极省 Token）。

    Args:
        section: 章节标识或中英文关键词，例如 `02_introduction` / `引言`、`03_model_and_assumptions` / `模型`、`04_training_setup` / `训练设置`、`05_appendix_proof_engineering` / `附录`、`01_abstract_keywords` / `摘要`、`checklist_and_defects` / `配额检查表`、`literature_matrix` / `对照表`。
        norm_id: 可选；留空时自动使用当前 `select_writing_norm` 已锁定的主写作规范。
    """
    state = getattr(ctx, "context", None)
    resolved_id = (norm_id or "").strip()
    if not resolved_id and state is not None and getattr(state, "active_writing_norm", None):
        resolved_id = str(state.active_writing_norm)
    if not resolved_id:
        resolved_id = DEFAULT_WRITING_NORM_ID

    res = read_writing_norm_content(resolved_id, section=section)
    if res.get("status") == "ok" and state is not None and hasattr(state, "loaded_writing_sections"):
        ref_tag = f"{res['norm_id']}:{res.get('ref_id') or section.strip()}"
        if ref_tag not in state.loaded_writing_sections:
            state.loaded_writing_sections.append(ref_tag)
    return json.dumps(res, ensure_ascii=False, indent=2)


@function_tool(strict_mode=False)
def audit_writing_norm_compliance(
    ctx: RunContextWrapper[Any],
    project_dir: str,
    norm_id: str = "",
) -> str:
    """L4 确定性脚本工具：依据当前论文写作规范的 `scripts/rule_spec.json` 对 LaTeX 工程执行零 Token 硬体检（适配全部 8 大类的摘要红线、章节必备要素、统计/守恒/算力/附录规范与零占位符）。

    Args:
        project_dir: LaTeX 论文工程根目录（含 `main.tex` 与 `sections/*.tex`）。
        norm_id: 可选；留空时自动使用当前已锁定的主写作规范。
    """
    state = getattr(ctx, "context", None)
    resolved_id = (norm_id or "").strip()
    if not resolved_id and state is not None and getattr(state, "active_writing_norm", None):
        resolved_id = str(state.active_writing_norm)
    if not resolved_id:
        resolved_id = DEFAULT_WRITING_NORM_ID
    report = run_writing_norm_compliance_audit(project_dir, norm_id=resolved_id)
    return json.dumps(report, ensure_ascii=False, indent=2)


@function_tool(strict_mode=False)
def load_writing_norm(
    norm_id: str = DEFAULT_WRITING_NORM_ID,
    section: str = "",
) -> str:
    """兼容便捷工具：直接读取指定规范的总体架构（section 留空）或单个分节细则（传入 section）。"""
    res = read_writing_norm_content(norm_id, section=section)
    return json.dumps(res, ensure_ascii=False, indent=2)
