"""多格式科研文献解析器（支持双栏 PDF、原生 .tex 源码、.md 笔记与 .txt）。

核心工程亮点（第 2 关）：
    1. **PyMuPDF (fitz) 双栏学术 PDF 阅读顺序重排**：
       按文本块几何坐标自动识别跨栏通栏块（标题/摘要/通栏公式）与左右分栏区，
       严格按「通栏 → 左栏自上而下 → 右栏自上而下 → 下一通栏」顺序重组，彻底解决双栏串行乱码，
       并精准保留 1-based 页码与章节面包屑。
    2. **LaTeX (.tex) 原生解析**：
       剔除注释行但 100% 原样保留公式环境与定理/假设环境，提取 `\\section` / `\\subsection` 层级面包屑。
    3. **Markdown / 纯文本解析**：
       识别标题栈生成章节面包屑（跳过代码块内部 `#` 注释），保留公式与代码块原样。
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Literal, Optional

import fitz  # PyMuPDF
from pydantic import BaseModel, Field

CorpusType = Literal["paper", "canonical_system", "pitfall_card"]
FileType = Literal["pdf", "tex", "md", "txt"]

SUPPORTED_EXTENSIONS: dict[str, FileType] = {
    ".pdf": "pdf",
    ".tex": "tex",
    ".md": "md",
    ".markdown": "md",
    ".txt": "txt",
}

# PDF 常见学术章节标题模式（如 "1. Introduction"、"II. PROBLEM FORMULATION"、"Section 3 ..."）
_PDF_HEADING_RE = re.compile(
    r"^(?:"
    r"(?:Section\s+)?\d+(?:\.\d+)*\.?\s+[A-Z\u4e00-\u9fff][^\n]{1,80}"
    r"|[IVXLCDM]+\.\s+[A-Z][A-Z0-9\s\-:,]{2,70}"
    r"|(?:Abstract|Introduction|Conclusion|Conclusions|References|Appendix(?:\s+[A-Z])?)"
    r")$"
)

# LaTeX 章节命令匹配：\section*{...} / \subsection[short]{full}
_TEX_SECTION_RE = re.compile(
    r"\\(section|subsection|subsubsection)\*?(?:\[[^\]]*\])?\{([^{}]+)\}"
)
_TEX_TITLE_RE = re.compile(r"\\title\*?(?:\[[^\]]*\])?\{((?:[^{}]|\{[^{}]*\})+)\}", re.DOTALL)
_TEX_ABSTRACT_RE = re.compile(
    r"\\begin\{abstract\}(.*?)\\end\{abstract\}", re.DOTALL | re.IGNORECASE
)

# Markdown 标题匹配
_MD_HEADING_RE = re.compile(r"^(#{1,4})\s+(.+?)\s*$")


class ParsedSection(BaseModel):
    """解析后的单个逻辑章节/页内片段。"""

    section_path: str = Field(description="章节面包屑路径，如 'Section 3 > Assumption 2'")
    page_num: Optional[int] = Field(default=None, description="PDF 1-based 页码；非 PDF 文献为 None")
    text: str = Field(description="清洗后保留公式与段落结构的正文")


class ParsedDocument(BaseModel):
    """多格式科研文献统一解析产物。"""

    cite_key: str = Field(description="文献唯一引用键，如 Lasry2007_MFG")
    title: str = Field(description="文献标题")
    source_path: str = Field(description="源文件路径")
    corpus_type: CorpusType = Field(description="语料分仓类型：paper / canonical_system / pitfall_card")
    file_type: FileType = Field(description="文件格式：pdf / tex / md / txt")
    content_hash: str = Field(description="文件内容 SHA-256 哈希，用于增量同步去重")
    sections: list[ParsedSection] = Field(description="按阅读顺序排列的章节/页面片段列表")


def compute_file_sha256(path: Path) -> str:
    """计算文件 SHA-256 指纹，供增量同步 `--sync` 判断是否已入库且未修改。"""
    hasher = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            hasher.update(block)
    return hasher.hexdigest()


def derive_default_cite_key(path: Path) -> str:
    """由文件名生成干净的默认引用键（保留中英文、数字、下划线和短横线）。"""
    stem = re.sub(r"\s+", "_", path.stem.strip())
    cleaned = re.sub(r"[^0-9A-Za-z_\-\u4e00-\u9fff]+", "_", stem).strip("_")
    return cleaned or "unnamed_doc"


_GENERIC_PDF_TITLES = {
    "untitled",
    "microsoft word",
    "document",
    "paper",
    "manuscript",
    "latex",
    "slide 1",
    "main",
    "preprint",
    "article",
    "science china",
    "main track",
    "research paper track",
    "research paper",
    "invited paper",
    "journal pre-proof",
    "splanning",
}


def sanitize_paper_title_filename(
    title: str,
    *,
    fallback: str = "Untitled Paper",
    max_len: int = 165,
) -> str:
    """将论文标题清洗为干净、空格分隔、Windows 安全的标准文件名（无下划线、无非法符号）。"""
    s = (title or "").strip()
    # 常见 LaTeX 数学宏与 Unicode 标点转可读纯文本
    for old, new in (
        ("\r", " "),
        ("\n", " "),
        ("\t", " "),
        ("\u2013", "-"),
        ("\u2014", " - "),
        ("\u2212", "-"),
        ("\u2018", "'"),
        ("\u2019", "'"),
        ("\u201c", ""),
        ("\u201d", ""),
        ("\u00a0", " "),
        (": ", " - "),
        ("：", " - "),
        (":", " - "),
        ("/", "-"),
        ("\\", "-"),
    ):
        s = s.replace(old, new)
    # 剥离残留的简单 TeX 写法（如 $\varepsilon$, $\tilde{O}(\sqrt{T})$）
    s = re.sub(r"\$([^$]{1,40})\$", lambda m: re.sub(r"\\(?:mathcal|tilde|hat|bar|mathbf|mathrm|text|operatorname)\{([^}]*)\}", r"\1", m.group(1)), s)
    s = re.sub(r"\\(varepsilon|epsilon|delta|alpha|beta|gamma|sigma|lambda|omega|infty|sqrt)", r"\1", s)
    s = s.replace("_", " ").replace("{", "").replace("}", "")
    # 清除 Windows 非法文件名字符 <>"|?* 与控制字符
    s = re.sub(r'[<>:"|?*\x00-\x1f]', "", s)
    # 规整连续空白与多余连字符
    s = re.sub(r"\s+", " ", s).strip(" .-")
    if len(s) > max_len:
        s = s[:max_len].rsplit(" ", 1)[0].strip(" .-") or s[:max_len].strip(" .-")
    return s or fallback


def extract_clean_pdf_title(path: Path) -> str:
    """从 PDF 元数据或首页最大字号标题行提取真实论文标题，供规范命名使用。"""
    try:
        with fitz.open(path) as doc:
            meta_title = (doc.metadata or {}).get("title") or ""
            meta_title = re.sub(r"\s+", " ", meta_title).strip()
            low_meta = meta_title.lower()
            meta_bad = (
                len(meta_title) < 8
                or len(meta_title) > 220
                or low_meta in _GENERIC_PDF_TITLES
                or any(k in low_meta for k in ("microsoft word", ".dvi", ".tex", ".pdf", "untitled", "arxiv:", "doi:", "proceedings of"))
                or bool(re.match(r"^[0-9_\-\s\.]+$", meta_title))
                or ("_" in meta_title and " " not in meta_title)
            )
            if not meta_bad:
                return meta_title

            if len(doc) > 0:
                page = doc[0]
                ph = float(page.rect.height)
                pdict = page.get_text("dict")
                candidates: list[tuple[float, float, str]] = []
                for blk in pdict.get("blocks", []):
                    if blk.get("type") != 0:
                        continue
                    bbox = blk.get("bbox", (0, 0, 0, 0))
                    if bbox[1] > ph * 0.48:
                        continue
                    for line in blk.get("lines", []):
                        spans = line.get("spans", [])
                        if not spans:
                            continue
                        txt = "".join(str(sp.get("text") or "") for sp in spans).strip()
                        txt = re.sub(r"\s+", " ", txt)
                        if len(txt) < 3:
                            continue
                        low_t = txt.lower()
                        if any(
                            low_t.startswith(p)
                            for p in (
                                "arxiv:",
                                "published as",
                                "proceedings of",
                                "journal of",
                                "ieee transactions",
                                "accepted at",
                                "preprint",
                                "vol.",
                                "volume ",
                                "available online",
                                "contents lists",
                                "article",
                                "open access",
                                "doi:",
                                "http",
                                "received:",
                                "copyright",
                                "science china",
                                "research paper",
                                "invited paper",
                                "main track",
                                "journal pre-proof",
                                "journal homepage",
                                "acta astronautica",
                            )
                        ):
                            continue
                        max_sz = max(float(sp.get("size") or 0.0) for sp in spans)
                        candidates.append((max_sz, float(line.get("bbox", bbox)[1]), txt))

                if candidates:
                    top_size = max(c[0] for c in candidates)
                    title_lines = [
                        c for c in candidates if c[0] >= top_size - 1.2 and c[0] >= 11.0
                    ]
                    title_lines.sort(key=lambda c: c[1])
                    # 仅合并间距紧密的连续标题行（避免误拼入下方作者行）
                    merged: list[str] = []
                    prev_y: Optional[float] = None
                    for sz, y, txt in title_lines[:5]:
                        if prev_y is not None and (y - prev_y) > max(38.0, top_size * 2.4):
                            break
                        merged.append(txt)
                        prev_y = y
                    joined = re.sub(r"\s+", " ", " ".join(merged)).strip()
                    if 8 <= len(joined) <= 220:
                        return joined
    except Exception:
        pass
    return path.stem


def _normalize_whitespace(text: str) -> str:
    """温和清洗多余空行与行尾空白，同时绝不破坏公式换行结构。"""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [line.rstrip() for line in text.split("\n")]
    cleaned = "\n".join(lines)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def _sort_pdf_blocks_reading_order(
    blocks: list[tuple[float, float, float, float, str]],
    page_width: float,
) -> list[str]:
    """按学术论文真实阅读顺序（兼容单栏与 IEEE/Nature 双栏）重排 PyMuPDF 文本块。

    算法思路（水平带分区 + 双栏重排）：
        1. 将跨越中缝且宽度 > 55% 页宽的文本块标记为「通栏块」（如论文标题、摘要、跨栏公式）；
        2. 其余文本块按几何中线分入「左栏」或「右栏」；
        3. 若左右两栏均有内容且存在纵坐标交叠，判定为双栏页：
           以每个通栏块为横向分界带，在相邻通栏带之间先完整输出左栏（按 y0 排序），
           再完整输出右栏（按 y0 排序），从而 100% 避免左右栏串行拼接。
    """
    if not blocks:
        return []

    mid_x = page_width * 0.5
    spanning: list[tuple[float, float, float, float, str]] = []
    left_col: list[tuple[float, float, float, float, str]] = []
    right_col: list[tuple[float, float, float, float, str]] = []

    for blk in blocks:
        x0, y0, x1, y1, text = blk
        width = x1 - x0
        crosses_gutter = (x0 < page_width * 0.44) and (x1 > page_width * 0.56)
        if width > page_width * 0.55 or crosses_gutter:
            spanning.append(blk)
        elif (x0 + x1) * 0.5 < mid_x:
            left_col.append(blk)
        else:
            right_col.append(blk)

    # 判断是否为真正双栏（左右两栏皆有块，且至少存在垂直交叠）
    is_two_column = False
    if left_col and right_col:
        left_y_min = min(b[1] for b in left_col)
        left_y_max = max(b[3] for b in left_col)
        right_y_min = min(b[1] for b in right_col)
        right_y_max = max(b[3] for b in right_col)
        is_two_column = min(left_y_max, right_y_max) > max(left_y_min, right_y_min)

    if not is_two_column:
        ordered = sorted(blocks, key=lambda b: (round(b[1], 1), b[0]))
        return [b[4] for b in ordered]

    # 双栏页面：按通栏块纵向切分水平带，每带内先左栏后右栏
    spanning_sorted = sorted(spanning, key=lambda b: (b[1], b[0]))
    left_sorted = sorted(left_col, key=lambda b: (b[1], b[0]))
    right_sorted = sorted(right_col, key=lambda b: (b[1], b[0]))

    result: list[str] = []
    band_top = -1e9
    for sp_blk in spanning_sorted:
        band_bottom = sp_blk[1]
        band_left = [b for b in left_sorted if band_top <= b[1] < band_bottom]
        band_right = [b for b in right_sorted if band_top <= b[1] < band_bottom]
        result.extend(b[4] for b in band_left)
        result.extend(b[4] for b in band_right)
        result.append(sp_blk[4])
        band_top = sp_blk[1] + 1e-6

    # 处理最后一个通栏块下方的左右双栏内容
    tail_left = [b for b in left_sorted if b[1] >= band_top]
    tail_right = [b for b in right_sorted if b[1] >= band_top]
    result.extend(b[4] for b in tail_left)
    result.extend(b[4] for b in tail_right)
    return result


def parse_pdf(
    path: Path,
    *,
    corpus_type: CorpusType = "paper",
    cite_key: Optional[str] = None,
) -> ParsedDocument:
    """用 PyMuPDF (fitz) 解析单栏或双栏学术 PDF，保留准确页码与章节面包屑。"""
    key = cite_key or derive_default_cite_key(path)
    content_hash = compute_file_sha256(path)
    sections: list[ParsedSection] = []
    current_section = "Front Matter"
    extracted_title = extract_clean_pdf_title(path)
    doc_title = extracted_title if extracted_title else path.stem
    has_clean_title = bool(extracted_title and extracted_title != path.stem)

    with fitz.open(path) as pdf:
        for page_idx in range(len(pdf)):
            page = pdf[page_idx]
            page_num = page_idx + 1
            raw_blocks = page.get_text("blocks")

            text_blocks: list[tuple[float, float, float, float, str]] = []
            for blk in raw_blocks:
                # block_type == 0 表示文本块，跳过图片块
                if len(blk) >= 7 and blk[6] != 0:
                    continue
                txt = _normalize_whitespace(str(blk[4]))
                if txt:
                    text_blocks.append((float(blk[0]), float(blk[1]), float(blk[2]), float(blk[3]), txt))

            ordered_texts = _sort_pdf_blocks_reading_order(text_blocks, float(page.rect.width))
            if not ordered_texts:
                continue

            # 若元数据与大字号标题均未提取出有效标题，再尝试首页第一块非页眉短文本兜底
            if page_num == 1 and not has_clean_title:
                first_line = ordered_texts[0].splitlines()[0].strip()
                low_first = first_line.lower()
                is_banner = (
                    low_first in _GENERIC_PDF_TITLES
                    or low_first.startswith(("proceedings of", "science china", "acta astronautica", "journal pre-proof"))
                )
                if 3 <= len(first_line) <= 140 and not is_banner:
                    doc_title = first_line

            # 在页内按章节标题细分片段，同时每段精确挂钩 page_num
            buffer: list[str] = []
            for block_text in ordered_texts:
                lines = [ln.strip() for ln in block_text.splitlines() if ln.strip()]
                if not lines:
                    continue
                first_line = lines[0]
                if len(first_line) <= 90 and _PDF_HEADING_RE.match(first_line):
                    if buffer:
                        sections.append(
                            ParsedSection(
                                section_path=current_section,
                                page_num=page_num,
                                text=_normalize_whitespace("\n\n".join(buffer)),
                            )
                        )
                        buffer = []
                    current_section = first_line
                    # 若标题后同块还有正文，一并保留
                    rest = "\n".join(lines[1:]).strip()
                    if rest:
                        buffer.append(rest)
                else:
                    buffer.append(block_text)

            if buffer:
                sections.append(
                    ParsedSection(
                        section_path=current_section,
                        page_num=page_num,
                        text=_normalize_whitespace("\n\n".join(buffer)),
                    )
                )

    return ParsedDocument(
        cite_key=key,
        title=doc_title,
        source_path=str(path.resolve()),
        corpus_type=corpus_type,
        file_type="pdf",
        content_hash=content_hash,
        sections=sections,
    )


def _strip_tex_comments(tex: str) -> str:
    """剔除 LaTeX 注释（保护转义百分号 \\% 不被误删）。"""
    cleaned_lines: list[str] = []
    for line in tex.replace("\r\n", "\n").split("\n"):
        # 逐字符扫描，忽略 \% 后的真实 % 注释
        out_chars: list[str] = []
        escaped = False
        for ch in line:
            if ch == "%" and not escaped:
                break
            out_chars.append(ch)
            escaped = (ch == "\\") and not escaped
        cleaned_lines.append("".join(out_chars).rstrip())
    return "\n".join(cleaned_lines)


def _clean_tex_title(raw_title: str) -> str:
    """清洗 \\title{...} 中的换行与常见排版宏。"""
    text = re.sub(r"\\[a-zA-Z]+\*?\{([^{}]*)\}", r"\1", raw_title)
    text = re.sub(r"\\\\", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def parse_tex(
    path: Path,
    *,
    corpus_type: CorpusType = "paper",
    cite_key: Optional[str] = None,
) -> ParsedDocument:
    """原生解析 LaTeX (.tex) 论文源码，完整保留数学公式与定理环境，提取章节面包屑。"""
    key = cite_key or derive_default_cite_key(path)
    content_hash = compute_file_sha256(path)
    raw = path.read_text(encoding="utf-8", errors="ignore")
    cleaned = _strip_tex_comments(raw)

    title_match = _TEX_TITLE_RE.search(cleaned)
    doc_title = _clean_tex_title(title_match.group(1)) if title_match else path.stem

    # 截取 \begin{document} ... \end{document} 主体（若存在）
    body = cleaned
    begin_doc = re.search(r"\\begin\{document\}", cleaned)
    if begin_doc:
        body = cleaned[begin_doc.end() :]
    end_doc = re.search(r"\\end\{document\}", body)
    if end_doc:
        body = body[: end_doc.start()]

    sections: list[ParsedSection] = []

    # 提取摘要
    abs_match = _TEX_ABSTRACT_RE.search(body)
    if abs_match:
        abs_text = _normalize_whitespace(abs_match.group(1))
        if abs_text:
            sections.append(ParsedSection(section_path="Abstract", page_num=None, text=abs_text))
        body = body[: abs_match.start()] + "\n" + body[abs_match.end() :]

    # 按 \section / \subsection / \subsubsection 顺序切分并维护层级面包屑
    matches = list(_TEX_SECTION_RE.finditer(body))
    if not matches:
        normalized = _normalize_whitespace(body)
        if normalized:
            sections.append(ParsedSection(section_path="Body", page_num=None, text=normalized))
    else:
        preamble_body = _normalize_whitespace(body[: matches[0].start()])
        if preamble_body and not preamble_body.startswith("\\maketitle"):
            sections.append(ParsedSection(section_path="Intro", page_num=None, text=preamble_body))

        level_map = {"section": 1, "subsection": 2, "subsubsection": 3}
        stack: list[tuple[int, str]] = []

        for idx, m in enumerate(matches):
            lvl = level_map[m.group(1)]
            sec_title = _clean_tex_title(m.group(2))
            while stack and stack[-1][0] >= lvl:
                stack.pop()
            stack.append((lvl, sec_title))
            breadcrumb = " > ".join(item[1] for item in stack)

            start = m.end()
            end = matches[idx + 1].start() if idx + 1 < len(matches) else len(body)
            content = _normalize_whitespace(body[start:end])
            if content:
                sections.append(ParsedSection(section_path=breadcrumb, page_num=None, text=content))

    return ParsedDocument(
        cite_key=key,
        title=doc_title,
        source_path=str(path.resolve()),
        corpus_type=corpus_type,
        file_type="tex",
        content_hash=content_hash,
        sections=sections,
    )


def parse_markdown(
    path: Path,
    *,
    corpus_type: CorpusType = "canonical_system",
    cite_key: Optional[str] = None,
) -> ParsedDocument:
    """解析 Markdown (.md) 文献笔记、经典算例卡或排障卡，保留标题层级、公式与代码块。"""
    key = cite_key or derive_default_cite_key(path)
    content_hash = compute_file_sha256(path)
    raw = path.read_text(encoding="utf-8", errors="ignore").replace("\r\n", "\n")

    doc_title = path.stem
    sections: list[ParsedSection] = []
    heading_stack: list[tuple[int, str]] = []
    buffer: list[str] = []
    in_code_fence = False

    def flush() -> None:
        nonlocal buffer
        text = _normalize_whitespace("\n".join(buffer))
        if text:
            breadcrumb = " > ".join(h[1] for h in heading_stack) if heading_stack else doc_title
            sections.append(ParsedSection(section_path=breadcrumb, page_num=None, text=text))
        buffer = []

    for line in raw.split("\n"):
        stripped = line.strip()
        if stripped.startswith("```"):
            in_code_fence = not in_code_fence
            buffer.append(line)
            continue

        if not in_code_fence:
            m = _MD_HEADING_RE.match(line)
            if m:
                flush()
                level = len(m.group(1))
                title = m.group(2).strip()
                if level == 1 and doc_title == path.stem:
                    doc_title = title
                while heading_stack and heading_stack[-1][0] >= level:
                    heading_stack.pop()
                heading_stack.append((level, title))
                continue
        buffer.append(line)

    flush()

    return ParsedDocument(
        cite_key=key,
        title=doc_title,
        source_path=str(path.resolve()),
        corpus_type=corpus_type,
        file_type="md",
        content_hash=content_hash,
        sections=sections,
    )


def parse_text(
    path: Path,
    *,
    corpus_type: CorpusType = "paper",
    cite_key: Optional[str] = None,
) -> ParsedDocument:
    """解析纯文本 (.txt) 文档。"""
    key = cite_key or derive_default_cite_key(path)
    content_hash = compute_file_sha256(path)
    text = _normalize_whitespace(path.read_text(encoding="utf-8", errors="ignore"))
    sections = [ParsedSection(section_path="Document", page_num=None, text=text)] if text else []
    return ParsedDocument(
        cite_key=key,
        title=path.stem,
        source_path=str(path.resolve()),
        corpus_type=corpus_type,
        file_type="txt",
        content_hash=content_hash,
        sections=sections,
    )


def parse_document(
    path: Path | str,
    *,
    corpus_type: CorpusType = "paper",
    cite_key: Optional[str] = None,
) -> ParsedDocument:
    """根据文件扩展名自动分发到对应的学术解析器（PDF / .tex / .md / .txt）。"""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"待入库文献文件不存在: {file_path}")

    ext = file_path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"不支持的文献格式 '{ext}'，当前支持: {sorted(SUPPORTED_EXTENSIONS.keys())}"
        )

    ftype = SUPPORTED_EXTENSIONS[ext]
    if ftype == "pdf":
        return parse_pdf(file_path, corpus_type=corpus_type, cite_key=cite_key)
    if ftype == "tex":
        return parse_tex(file_path, corpus_type=corpus_type, cite_key=cite_key)
    if ftype == "md":
        return parse_markdown(file_path, corpus_type=corpus_type, cite_key=cite_key)
    return parse_text(file_path, corpus_type=corpus_type, cite_key=cite_key)
