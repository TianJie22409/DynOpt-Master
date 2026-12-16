"""公式与定理原子保护切块器（Formula-Safe Chunking）。

解决传统 RAG 在科研论文中的头号痛点：
    普通按字符数硬切的 RAG 经常把 `$$...$$`、`\\begin{equation}...\\end{equation}`、
    `\\begin{theorem}...\\end{theorem}`、`\\begin{assumption}...\\end{assumption}` 拦腰斩断，
    导致公式只剩半边、条件和结论分离。

本模块切块策略（严格对齐 README 第 6.1 节）：
    1. 先用带嵌套计数器的扫描器，将所有公式块、定理/引理/假设/证明环境与代码块提取为
       **不可截断的原子单元（Atomic Segment）**；
    2. 按目标块大小 `800` 字符、重叠 `120` 字符贪心拼接切块：
       - 若加入下一个原子单元会超长，则先结束当前块，让完整原子单元独立进入下一块；
       - 即使单个长定理/长公式本身超过 800 字符，也绝不从中间切开；
       - 重叠上下文仅从非原子普通段落末尾安全截取，绝不截出“半拉公式”；
    3. 自动为切块补充章节面包屑（如 `Paper_HJI_2024 > Section 3 > Assumption 2`）与是否含公式标记。
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

from pydantic import BaseModel, Field

from dynopt.knowledge.parsers import CorpusType, ParsedDocument

# 需要原子保护的 LaTeX 数学公式与定理/算法环境名集合
ATOMIC_LATEX_ENVS: set[str] = {
    "equation",
    "equation*",
    "align",
    "align*",
    "aligned",
    "gather",
    "gather*",
    "multline",
    "multline*",
    "flalign",
    "flalign*",
    "IEEEeqnarray",
    "IEEEeqnarray*",
    "cases",
    "theorem",
    "lemma",
    "proposition",
    "corollary",
    "assumption",
    "definition",
    "remark",
    "proof",
    "algorithm",
    "algorithmic",
}

# 用于识别原子块起点的正则（代码块 / LaTeX 环境 / $$...$$ / \[...\]）
_ATOMIC_START_RE = re.compile(
    r"(?P<fence>```[^\n]*\n)"
    r"|(?P<latex>\\begin\{(?P<env>[A-Za-z*]+)\})"
    r"|(?P<dollar>\$\$)"
    r"|(?P<bracket>\\\[)"
)

# 提取定理/假设/引理标签，用于丰富章节面包屑（例如 Assumption 2 / Theorem 1）
_THEOREM_LABEL_RE = re.compile(
    r"\b(Theorem|Lemma|Proposition|Corollary|Assumption|Definition|Remark)\s*(\d+(?:\.\d+)?)?",
    re.IGNORECASE,
)

# 检测文本块是否包含数学公式特征
_FORMULA_HINT_RE = re.compile(
    r"\$\$|\\\[|\\begin\{(?:equation|align|gather|multline|IEEEeqnarray|cases)|\$[^$\n]{2,}\$"
)


class DocumentChunk(BaseModel):
    """单个经过公式原子保护切分后的文献切块。"""

    chunk_id: str = Field(description="全局唯一切块 ID，格式：{cite_key}::chunk_{idx}")
    doc_id: str = Field(description="所属文档 ID（通常等于 cite_key）")
    cite_key: str = Field(description="文献引用键")
    corpus_type: CorpusType = Field(description="语料分仓类型")
    chunk_index: int = Field(ge=0, description="文档内连续切块序号（支持 +/-1 相邻窗口扩展）")
    section_path: str = Field(description="完整章节面包屑，如 'Section 3 > Assumption 2'")
    page_num: Optional[int] = Field(default=None, description="PDF 1-based 页码")
    text: str = Field(description="切块正文")
    char_len: int = Field(ge=0, description="字符长度")
    has_formula: bool = Field(default=False, description="是否包含数学公式或定理环境")


@dataclass
class _Segment:
    """切块前的最小处理单元：普通段落（可按句细分）或不可截断的原子块。"""

    text: str
    is_atomic: bool
    label_hint: Optional[str] = None


def _find_matching_latex_end(text: str, env_name: str, search_start: int) -> int:
    """支持嵌套环境（例如 theorem 内部嵌套 equation）的 \\end{env_name} 精准定位器。"""
    escaped = re.escape(env_name)
    token_re = re.compile(rf"\\(begin|end)\{{{escaped}\}}")
    depth = 1
    for m in token_re.finditer(text, search_start):
        if m.group(1) == "begin":
            depth += 1
        else:
            depth -= 1
            if depth == 0:
                return m.end()
    # 若源码漏写 \end，保守延伸到段落结束而非崩溃
    return len(text)


def _extract_env_label(env_name: str, block_text: str) -> Optional[str]:
    """从定理/假设环境或文本中提取人类可读标签（如 'Assumption 2' 或 'Theorem'）。"""
    clean_env = env_name.rstrip("*").lower()
    theorem_envs = {
        "theorem": "Theorem",
        "lemma": "Lemma",
        "proposition": "Proposition",
        "corollary": "Corollary",
        "assumption": "Assumption",
        "definition": "Definition",
        "remark": "Remark",
    }
    if clean_env in theorem_envs:
        opt_title = re.search(rf"\\begin\{{{re.escape(env_name)}\}}\[([^\]]+)\]", block_text)
        if opt_title:
            return f"{theorem_envs[clean_env]} ({opt_title.group(1).strip()})"
        return theorem_envs[clean_env]

    m = _THEOREM_LABEL_RE.search(block_text[:120])
    if m:
        kind = m.group(1).capitalize()
        num = m.group(2)
        return f"{kind} {num}" if num else kind
    return None


def _split_into_segments(text: str) -> list[_Segment]:
    """将章节正文拆分为交错排列的「普通段落」与「不可截断原子块（公式/定理/代码块）」。"""
    segments: list[_Segment] = []
    pos = 0
    length = len(text)

    while pos < length:
        match = _ATOMIC_START_RE.search(text, pos)
        if not match:
            tail = text[pos:].strip()
            if tail:
                segments.extend(_split_prose_paragraphs(tail))
            break

        # 收集原子块之前的普通正文
        if match.start() > pos:
            prose = text[pos : match.start()].strip()
            if prose:
                segments.extend(_split_prose_paragraphs(prose))

        # 定位原子块的闭合终点
        if match.group("fence"):
            end_pos = text.find("```", match.end())
            block_end = end_pos + 3 if end_pos != -1 else length
            block = text[match.start() : block_end].strip()
            segments.append(_Segment(text=block, is_atomic=True))
            pos = block_end
        elif match.group("latex"):
            env_name = match.group("env")
            if env_name in ATOMIC_LATEX_ENVS:
                block_end = _find_matching_latex_end(text, env_name, match.end())
                block = text[match.start() : block_end].strip()
                label = _extract_env_label(env_name, block)
                segments.append(_Segment(text=block, is_atomic=True, label_hint=label))
                pos = block_end
            else:
                # 非公式/定理的普通环境（如 itemize）仅推进起点，继续正常扫描内部可能含有的公式
                prose_part = text[match.start() : match.end()].strip()
                if prose_part:
                    segments.append(_Segment(text=prose_part, is_atomic=False))
                pos = match.end()
        elif match.group("dollar"):
            end_pos = text.find("$$", match.end())
            block_end = end_pos + 2 if end_pos != -1 else length
            block = text[match.start() : block_end].strip()
            segments.append(_Segment(text=block, is_atomic=True))
            pos = block_end
        elif match.group("bracket"):
            end_pos = text.find(r"\]", match.end())
            block_end = end_pos + 2 if end_pos != -1 else length
            block = text[match.start() : block_end].strip()
            segments.append(_Segment(text=block, is_atomic=True))
            pos = block_end
        else:
            pos = match.end()

    return segments


def _split_prose_paragraphs(prose: str) -> list[_Segment]:
    """将普通段落按空行拆分，识别段落开头的 Theorem/Assumption 标签以补充面包屑。"""
    result: list[_Segment] = []
    for para in re.split(r"\n{2,}", prose):
        cleaned = para.strip()
        if not cleaned:
            continue
        label = None
        m = _THEOREM_LABEL_RE.match(cleaned)
        if m:
            label = f"{m.group(1).capitalize()} {m.group(2)}" if m.group(2) else m.group(1).capitalize()
        result.append(_Segment(text=cleaned, is_atomic=False, label_hint=label))
    return result


def _split_long_prose(text: str, max_chars: int) -> list[str]:
    """当单段普通正文超过 chunk_size 时，尽量沿中英文句末标点切分，避免截断行内 $...$ 公式。"""
    if len(text) <= max_chars:
        return [text]

    # 按句末边界切分（中英文句号/问号/感叹号或换行）
    sentences = [s.strip() for s in re.split(r"(?<=[。！？.!?\n])\s+", text) if s.strip()]
    if len(sentences) <= 1:
        # 极端无标点长文本：尽量避开行内 $...$ 边界硬切
        pieces: list[str] = []
        start = 0
        while start < len(text):
            end = min(start + max_chars, len(text))
            if end < len(text):
                # 若切片内行内 $ 数为奇数，说明正好切进了一个行内公式，尝试往后延伸到闭合 $
                snippet = text[start:end]
                if snippet.count("$") % 2 == 1:
                    next_dollar = text.find("$", end)
                    if next_dollar != -1 and next_dollar - start <= max_chars + 200:
                        end = next_dollar + 1
            pieces.append(text[start:end].strip())
            start = end
        return [p for p in pieces if p]

    pieces = []
    buf = ""
    for sent in sentences:
        candidate = f"{buf} {sent}".strip() if buf else sent
        if len(candidate) <= max_chars or not buf:
            buf = candidate
        else:
            pieces.append(buf)
            buf = sent
    if buf:
        pieces.append(buf)
    return pieces


def _safe_prose_overlap(segments_in_chunk: list[_Segment], overlap_chars: int) -> str:
    """仅从上一块末尾的「非原子普通段落」中提取安全重叠尾巴，绝不从公式中间切片。"""
    if overlap_chars <= 0:
        return ""
    for seg in reversed(segments_in_chunk):
        if seg.is_atomic:
            # 遇到原子公式/定理块立刻停止，绝不切碎公式作为 overlap
            return ""
        tail = seg.text.strip()
        if not tail:
            continue
        if len(tail) <= overlap_chars:
            return tail
        cut = tail[-overlap_chars:]
        # 若 overlap 尾部碰巧含奇数个 $，直接放弃该重叠确保公式完整
        if cut.count("$") % 2 == 1:
            return ""
        # 尽量对齐到词/空格起点
        space_idx = cut.find(" ")
        if 0 < space_idx < len(cut) // 2:
            cut = cut[space_idx + 1 :]
        return cut.strip()
    return ""


def chunk_document(
    doc: ParsedDocument,
    *,
    chunk_size: int = 800,
    chunk_overlap: int = 120,
) -> list[DocumentChunk]:
    """对已解析科研文献执行公式/定理原子保护切块，输出带全局序号与面包屑的切块列表。"""
    if chunk_size <= 0:
        raise ValueError("chunk_size 必须为正整数")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap 必须满足 0 <= chunk_overlap < chunk_size")

    chunks: list[DocumentChunk] = []
    global_idx = 0

    for sec in doc.sections:
        raw_segments = _split_into_segments(sec.text)
        # 展开超长的普通段落，同时原封不动保留全部原子公式/定理块
        segments: list[_Segment] = []
        for seg in raw_segments:
            if seg.is_atomic or len(seg.text) <= chunk_size:
                segments.append(seg)
            else:
                for piece in _split_long_prose(seg.text, chunk_size):
                    segments.append(_Segment(text=piece, is_atomic=False, label_hint=seg.label_hint))

        current_segs: list[_Segment] = []
        current_len = 0
        pending_overlap = ""

        def emit_chunk() -> None:
            nonlocal global_idx, current_segs, current_len, pending_overlap
            if not current_segs:
                return
            parts: list[str] = []
            if pending_overlap:
                parts.append(pending_overlap)
            parts.extend(s.text for s in current_segs)
            body = "\n\n".join(parts).strip()

            # 丰富章节面包屑：拼接本块首次出现的 Theorem / Assumption 标签
            label_hint = next((s.label_hint for s in current_segs if s.label_hint), None)
            full_section = sec.section_path
            if label_hint and label_hint.lower() not in full_section.lower():
                full_section = f"{full_section} > {label_hint}"

            has_formula = any(s.is_atomic for s in current_segs) or bool(_FORMULA_HINT_RE.search(body))
            chunks.append(
                DocumentChunk(
                    chunk_id=f"{doc.cite_key}::chunk_{global_idx}",
                    doc_id=doc.cite_key,
                    cite_key=doc.cite_key,
                    corpus_type=doc.corpus_type,
                    chunk_index=global_idx,
                    section_path=full_section,
                    page_num=sec.page_num,
                    text=body,
                    char_len=len(body),
                    has_formula=has_formula,
                )
            )
            global_idx += 1
            pending_overlap = _safe_prose_overlap(current_segs, chunk_overlap)
            current_segs = []
            current_len = 0

        for seg in segments:
            seg_len = len(seg.text)
            projected = current_len + (2 if current_segs else 0) + seg_len + (
                len(pending_overlap) + 2 if (not current_segs and pending_overlap) else 0
            )
            if current_segs and projected > chunk_size:
                emit_chunk()
            current_segs.append(seg)
            current_len += seg_len + (2 if len(current_segs) > 1 else 0)
            # 若刚装入的单个原子块本身就 >= chunk_size，立即完整输出，不再硬塞后续文字
            if seg.is_atomic and current_len >= chunk_size:
                emit_chunk()

        emit_chunk()

    return chunks
