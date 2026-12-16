"""DynOpt-Master 共享流式输出与人类自然表达层（跨关卡复用）。

核心能力：
    1. 封装 OpenAI Agents SDK 的 `Runner.run_streamed()`，逐字实时向终端输出回复，
       同时在工具被触发的瞬间打印一行简洁状态，告别黑屏干等。
    2. 内置 `HUMAN_WRITING_STYLE_PROMPT`（系统提示词规范）与 `HumanStyleStreamFilter`
       （保护数学公式与代码块的流式文本过滤器），去掉 `**`、`--`、`——`、`---`、
       装饰性表情符号和常见套话，让智能体输出更贴近真实科研同行的自然中文表达。
"""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from agents import Agent, RawResponsesStreamEvent, RunConfig, RunItemStreamEvent, Runner
from agents.items import ToolCallItem
from openai.types.responses import ResponseTextDeltaEvent

# 附加给所有科研 Agent 的人类自然表达约束（参考 humanizer-zh 原则）
HUMAN_WRITING_STYLE_PROMPT = r"""
表达风格要求（务必遵守）：
1. 用自然、平实、像实验室科研同行当面讨论一样的中文作答，直接陈述结论、依据和推导，不要写客套开场白或“总而言之”“值得注意的是”“让我们深入探讨”“不仅……更是……”这类空话。
2. 输出保持纯文本可读性：严禁使用 `**` 或 `__` 加粗符号、严禁使用 `--`、`——`、`—` 破折号和 `---` 分隔线、严禁使用 `#` 标题井号或任何表情符号。
3. 优先用连贯的自然段落解释思路；列举多项方程、指标或排查步骤时，用简洁的数字序号即可。
4. 数学变量、符号与方程统一使用标准 LaTeX 语法排版，方便科研阅读：行内符号和简短表达式用 `$...$`（例如 `$x(t)$`、`$\dot{x}=f(x,u)$`），核心方程、Hamiltonian、伴随方程、HJB/HJI/FPK 方程和最优控制律用 `$$...$$` 独立成段展示；不要在正文里用 `x**2` 或纯 ASCII 伪代码替代数学公式（代码块内除外）。
5. 绝对不能为了简练而删改事实、数值、确定程度或数学公式；代码和数学表达式保持精确无误。提及具体论文或文献时，一律使用中文书名号《论文标题》，并且标题中的下划线 _ 全部改为空格（例如《Timing is Everything - Learning to Act Selectively》（Front Matter，P.2）），禁止输出带方括号与下划线的原始文件引用格式如 [File_Name | Section | P.2]。
6. 提及项目文件、Markdown 文档、PDF 论文、实验图表、数据表或运行产物时，优先使用标准 Markdown 超链接写出可点击路径（例如 [README.md](README.md)、[web.py](dynopt/tools/web.py#L1-L40) 或 [report.pdf](runs/demo/report.pdf#page=2)），便于用户点击后直接在侧边栏预览查看。
""".strip()

# 常见装饰性表情符号集合（仅在普通正文中清除，不触碰代码块和公式）
_DECORATIVE_EMOJI_RE = re.compile(
    "["
    "\U0001F300-\U0001FAFF"
    "\u2600-\u27BF"
    "\uFE0F"
    "]+"
)

# 整行装饰性分隔线（例如 ---、***、===）
_HR_LINE_RE = re.compile(r"(?m)^[ \t]*[-*_＝=]{3,}[ \t]*\r?\n?")

# 行首 Markdown 井号标题前缀（仅在正文区清除，保留标题文字）
_MD_HEADING_PREFIX_RE = re.compile(r"(?m)^[ \t]{0,3}#{1,6}[ \t]+")

# 匹配非数学幂次的 Markdown 粗体符号 **（若紧邻两侧为公式字符如 x**2、sigma**2 或 (a)**2 则保留）
_MD_BOLD_RE = re.compile(r"(?<![A-Za-z0-9_)])\*\*|\*\*(?![A-Za-z0-9_(+\-])")

# 匹配破折号 —— / — 与正文中作连接符用的 --（保留 CLI 参数如 --chat）
_EM_DASH_RE = re.compile(r"[ \t]*[—–]{1,2}[ \t]*")
_PROSE_DOUBLE_HYPHEN_RE = re.compile(r"(?<![A-Za-z0-9])--(?![A-Za-z])|[ \t]+--[ \t]+")
_ASCII_DOUBLE_HYPHEN_RE = re.compile(r"(?<=[A-Za-z0-9])--(?=[A-Za-z0-9])")

# 兜底将方括号原始文献引用 [Paper_Name | Section | P.2] 转为书名号《Paper Name》（Section，P.2），并清除《...》内下划线
_BRACKET_CITATION_RE = re.compile(
    r"\[([^\[\]\n|]{2,240})\s*\|\s*([^\[\]\n|]{1,120})(?:\s*\|\s*([^\[\]\n|]{1,40}))?\](?!\()"
)
_BOOK_TITLE_UNDERSCORE_RE = re.compile(r"《([^《》\n]*_[^《》\n]*)》")

# 泄露到正文中的底层模型内部工具调用标记（DeepSeek DSML / tool▁calls / Qwen / MiniMax / XML function_calls）
_LEAKED_TOOL_OPEN_SPECS: list[tuple[re.Pattern[str], re.Pattern[str]]] = [
    (
        re.compile(r"<\s*(?:[|｜]\s*){1,2}DSML\s*(?:[|｜]\s*){1,2}(?:function_)?calls?\b[^>]*>", re.IGNORECASE),
        re.compile(r"</\s*(?:[|｜]\s*){1,2}DSML\s*(?:[|｜]\s*){1,2}(?:function_)?calls?\s*>", re.IGNORECASE),
    ),
    (
        re.compile(r"<\s*(?:[|｜]\s*){1,2}DSML\s*(?:[|｜]\s*){1,2}invoke\b[^>]*>", re.IGNORECASE),
        re.compile(r"</\s*(?:[|｜]\s*){1,2}DSML\s*(?:[|｜]\s*){1,2}invoke\s*>", re.IGNORECASE),
    ),
    (
        re.compile(r"<\s*[|｜]\s*tool[▁_]calls?[▁_]begin\s*[|｜]\s*>", re.IGNORECASE),
        re.compile(r"<\s*[|｜]\s*tool[▁_]calls?[▁_]end\s*[|｜]\s*>", re.IGNORECASE),
    ),
    (
        re.compile(r"<minimax:tool_call\b[^>]*>", re.IGNORECASE),
        re.compile(r"</minimax:tool_call\s*>", re.IGNORECASE),
    ),
    (
        re.compile(r"<tool_call\b[^>]*>", re.IGNORECASE),
        re.compile(r"</tool_call\s*>", re.IGNORECASE),
    ),
    (
        re.compile(r"<function_calls\b[^>]*>", re.IGNORECASE),
        re.compile(r"</function_calls\s*>", re.IGNORECASE),
    ),
]

_LEAKED_TOOL_OPEN_ANY_RE = re.compile(
    r"<\s*(?:[|｜]\s*){1,2}DSML\s*(?:[|｜]\s*){1,2}(?:function_)?calls?\b[^>]*>"
    r"|<\s*(?:[|｜]\s*){1,2}DSML\s*(?:[|｜]\s*){1,2}invoke\b[^>]*>"
    r"|<\s*[|｜]\s*tool[▁_]calls?[▁_]begin\s*[|｜]\s*>"
    r"|<minimax:tool_call\b[^>]*>"
    r"|<tool_call\b[^>]*>"
    r"|<function_calls\b[^>]*>",
    re.IGNORECASE,
)

# 孤立残留的 DSML 内部子标签（例如偶发截断的 parameter/invoke 闭合标签）
_STRAY_DSML_TAG_RE = re.compile(
    r"</?\s*(?:[|｜]\s*){1,2}DSML\s*(?:[|｜]\s*){1,2}[a-zA-Z_]+(?:\s+[^>]*)?>",
    re.IGNORECASE,
)

# 可能处于流式分块边界的未闭合工具标记前缀（用于缓冲等待下一块，绝不提前漏出 "< | | DSML"）
_LEAKED_XML_PREFIX_TARGETS: tuple[str, ...] = ("minimax:tool_call", "tool_call", "function_calls")


def _find_partial_leaked_tool_prefix(buf: str) -> int:
    """若 buf 末尾存在未闭合的 DSML/XML 伪工具调用起始前缀，返回 `<` 索引；否则返回 -1。"""
    lt = buf.rfind("<")
    if lt == -1 or len(buf) - lt > 64:
        return -1
    tail = buf[lt:]
    if ">" in tail or "\n" in tail:
        return -1
    inner = tail[1:].lstrip()
    if not inner:
        return lt
    if inner[0] in ("|", "｜"):
        return lt
    low = inner.lstrip("/").lstrip().lower()
    if not low:
        return lt
    for target in _LEAKED_XML_PREFIX_TARGETS:
        if target.startswith(low) or low.startswith(target):
            return lt
    return -1


def strip_leaked_tool_markup(text: str) -> tuple[str, bool]:
    """剥离正文（非围栏代码块）中泄露的 DSML / XML 伪工具调用块，返回 (清洗后文本, 是否检测到泄露)。"""
    if not text:
        return "", False

    # 保护围栏代码块 ```...```，避免误伤技术文档中的示例代码
    saved_fences: list[str] = []

    def _stash_fence(m: re.Match[str]) -> str:
        idx = len(saved_fences)
        saved_fences.append(m.group(0))
        return f"\x00FENCE{idx}\x00"

    work = re.sub(r"```[\s\S]*?```", _stash_fence, text)
    found = False

    while True:
        earliest_match: Optional[re.Match[str]] = None
        earliest_end_re: Optional[re.Pattern[str]] = None
        for open_re, close_re in _LEAKED_TOOL_OPEN_SPECS:
            m = open_re.search(work)
            if m is not None and (earliest_match is None or m.start() < earliest_match.start()):
                earliest_match = m
                earliest_end_re = close_re
        if earliest_match is None or earliest_end_re is None:
            break
        found = True
        close_m = earliest_end_re.search(work, earliest_match.end())
        if close_m is not None:
            work = work[: earliest_match.start()] + work[close_m.end() :]
        else:
            work = work[: earliest_match.start()]
            break

    if _STRAY_DSML_TAG_RE.search(work):
        found = True
        work = _STRAY_DSML_TAG_RE.sub("", work)

    if found:
        work = re.sub(r"\n{3,}", "\n\n", work).strip()

    for idx, original in enumerate(saved_fences):
        work = work.replace(f"\x00FENCE{idx}\x00", original)

    return work, found


def has_leaked_tool_markup(text: str) -> bool:
    """判断文本中是否存在泄露到正文的 DSML / XML 伪工具调用标记。"""
    if not text:
        return False
    _, found = strip_leaked_tool_markup(text)
    return found


def _clean_citation_title(raw: str) -> str:
    return re.sub(r"\s+", " ", raw.replace("_", " ")).strip()


def _replace_bracket_citation(m: re.Match[str]) -> str:
    title = _clean_citation_title(m.group(1))
    sec = _clean_citation_title(m.group(2))
    page = (m.group(3) or "").strip()
    meta = "，".join(part for part in (sec, page) if part)
    return f"《{title}》（{meta}）" if meta else f"《{title}》"


def _replace_book_title_underscores(m: re.Match[str]) -> str:
    return f"《{_clean_citation_title(m.group(1))}》"


def with_human_style(base_instructions: str) -> str:
    """将统一的人类自然表达约束拼接到 Agent 系统提示词末尾。"""
    cleaned = base_instructions.rstrip()
    if HUMAN_WRITING_STYLE_PROMPT in cleaned:
        return cleaned
    return f"{cleaned}\n\n{HUMAN_WRITING_STYLE_PROMPT}"


_MD_LINK_RE = re.compile(r"\[([^\]\n]+)\]\(([^)\n]+)\)")


def _clean_prose_text(text: str, *, at_line_start: bool = True) -> str:
    """清洗普通正文中的 AI 味排版符号，保留数学幂次、命令行参数与 Markdown 超链接目标。"""
    if not text:
        return ""
    # 临时保护 Markdown 超链接 [label](target)，防止文件名/URL 中的 --、_、# 被正文清洗误伤
    saved_links: list[str] = []

    def _stash_link(m: re.Match[str]) -> str:
        idx = len(saved_links)
        saved_links.append(m.group(0))
        return f"\x00MDLINK{idx}\x00"

    out = _MD_LINK_RE.sub(_stash_link, text)
    if _STRAY_DSML_TAG_RE.search(out):
        out = _STRAY_DSML_TAG_RE.sub("", out)
    if at_line_start:
        out = _HR_LINE_RE.sub("", out)
        out = _MD_HEADING_PREFIX_RE.sub("", out)
    else:
        # 非行首片段（例如紧跟在行内公式 $...$ 之后）只对内部换行之后的行首生效
        out = re.sub(r"(?<=\n)[ \t]*(?:[-*_]{3,})[ \t]*(?:\n|$)", "", out)
        out = re.sub(r"(?<=\n)[ \t]{0,3}#{1,6}[ \t]+", "", out)
    out = _DECORATIVE_EMOJI_RE.sub("", out)
    # 文献引用兜底规范化：[File_Name | Section | P.2] -> 《File Name》（Section，P.2），并去除《...》里的下划线
    out = _BRACKET_CITATION_RE.sub(_replace_bracket_citation, out)
    out = _BOOK_TITLE_UNDERSCORE_RE.sub(_replace_book_title_underscores, out)
    # 清除 Markdown 装饰粗体 **，同时保护 x**2 / (T-t)**2 这类公式幂次
    out = _MD_BOLD_RE.sub("", out)
    # 将英文双连字符如 HJB--FPK 规整为单连字符 HJB-FPK
    out = _ASCII_DOUBLE_HYPHEN_RE.sub("-", out)
    # 清理中文破折号 —— / — 及正文里的 --，按语境换成逗号或留空
    out = _EM_DASH_RE.sub("，", out)
    out = _PROSE_DOUBLE_HYPHEN_RE.sub("，", out)
    # 合并清洗后可能产生的重复标点或真正位于行首的孤立逗号（绝不误删行内公式后的正常逗号！）
    out = re.sub(r"[，,]{2,}", "，", out)
    out = re.sub(r"([：:；;。！？!?])[，,]", r"\1", out)
    if at_line_start:
        out = re.sub(r"(?m)^[ \t]*，[ \t]*", "", out)
    else:
        out = re.sub(r"(?<=\n)[ \t]*，[ \t]*", "", out)
    out = re.sub(r"\n{3,}", "\n\n", out)
    for idx, original in enumerate(saved_links):
        out = out.replace(f"\x00MDLINK{idx}\x00", original)
    return out


def clean_human_style_text(text: str) -> str:
    """对完整文本执行公式与代码保护的去 AI 味清洗（单次处理入口）。"""
    flt = HumanStyleStreamFilter()
    return flt.feed(text) + flt.flush()


class HumanStyleStreamFilter:
    """状态机式流式文本清洗器：逐块吐出人类自然文本，完整保护代码块与数学公式。

    保护区域（原样透传，不做任何修改）：
        - 围栏代码块 ```` ```...``` ````
        - 行内代码 `` `...` ``
        - 块级公式 `$$...$$`、`\\[...\\]` 与 `\\begin{equation/align/gather/...}...\\end{...}`
        - 行内公式 `$...$` 与 `\\(...\\)`
    """

    def __init__(self) -> None:
        self._buf: str = ""
        self._mode: str = "prose"  # prose / fence / inline_code / display_dollar / display_bracket / inline_paren / latex_env / inline_math / leaked_tool_markup
        self._env_end_marker: str = ""
        self._leaked_end_re: Optional[re.Pattern[str]] = None
        self._at_line_start: bool = True
        self.saw_leaked_tool_markup: bool = False
        self.leaked_tool_preview: str = ""

    def feed(self, chunk: str) -> str:
        """喂入一段新的流式增量，立刻返回当前可安全输出的部分。"""
        if not chunk:
            return ""
        self._buf += chunk
        return self._drain(final=False)

    def flush(self) -> str:
        """流结束时冲刷剩余缓冲内容。"""
        return self._drain(final=True)

    def _drain(self, *, final: bool) -> str:
        emitted: list[str] = []

        while self._buf:
            if self._mode == "fence":
                end_idx = self._buf.find("```")
                if end_idx != -1:
                    emitted.append(self._buf[: end_idx + 3])
                    self._buf = self._buf[end_idx + 3 :]
                    self._mode = "prose"
                    self._at_line_start = False
                    continue
                if final:
                    emitted.append(self._buf)
                    self._buf = ""
                    break
                # 保留末尾 2 字符防止 ``` 被拆在两个 chunk 之间
                if len(self._buf) > 2:
                    emitted.append(self._buf[:-2])
                    self._buf = self._buf[-2:]
                break

            if self._mode == "inline_code":
                end_idx = self._buf.find("`")
                if end_idx != -1:
                    emitted.append(self._buf[: end_idx + 1])
                    self._buf = self._buf[end_idx + 1 :]
                    self._mode = "prose"
                    self._at_line_start = False
                    continue
                emitted.append(self._buf)
                self._buf = ""
                break

            if self._mode == "display_dollar":
                end_idx = self._buf.find("$$")
                if end_idx != -1:
                    emitted.append(self._buf[: end_idx + 2])
                    self._buf = self._buf[end_idx + 2 :]
                    self._mode = "prose"
                    self._at_line_start = False
                    continue
                if final:
                    emitted.append(self._buf)
                    self._buf = ""
                    break
                if len(self._buf) > 1:
                    emitted.append(self._buf[:-1])
                    self._buf = self._buf[-1:]
                break

            if self._mode == "display_bracket":
                end_idx = self._buf.find(r"\]")
                if end_idx != -1:
                    emitted.append(self._buf[: end_idx + 2])
                    self._buf = self._buf[end_idx + 2 :]
                    self._mode = "prose"
                    self._at_line_start = False
                    continue
                if final:
                    emitted.append(self._buf)
                    self._buf = ""
                    break
                if len(self._buf) > 1:
                    emitted.append(self._buf[:-1])
                    self._buf = self._buf[-1:]
                break

            if self._mode == "inline_paren":
                end_idx = self._buf.find(r"\)")
                if end_idx != -1:
                    emitted.append(self._buf[: end_idx + 2])
                    self._buf = self._buf[end_idx + 2 :]
                    self._mode = "prose"
                    self._at_line_start = False
                    continue
                if final:
                    emitted.append(self._buf)
                    self._buf = ""
                    break
                if len(self._buf) > 1:
                    emitted.append(self._buf[:-1])
                    self._buf = self._buf[-1:]
                break

            if self._mode == "latex_env":
                marker_end = self._env_end_marker
                end_idx = self._buf.find(marker_end) if marker_end else -1
                if end_idx != -1:
                    stop = end_idx + len(marker_end)
                    emitted.append(self._buf[:stop])
                    self._buf = self._buf[stop:]
                    self._mode = "prose"
                    self._env_end_marker = ""
                    self._at_line_start = False
                    continue
                if final:
                    emitted.append(self._buf)
                    self._buf = ""
                    self._env_end_marker = ""
                    break
                keep = max(1, len(marker_end) - 1)
                if len(self._buf) > keep:
                    emitted.append(self._buf[:-keep])
                    self._buf = self._buf[-keep:]
                break

            if self._mode == "leaked_tool_markup":
                end_re = self._leaked_end_re
                close_m = end_re.search(self._buf) if end_re is not None else None
                if close_m is not None:
                    swallowed = self._buf[: close_m.end()]
                    if len(self.leaked_tool_preview) < 400:
                        self.leaked_tool_preview = (self.leaked_tool_preview + swallowed)[:400]
                    self._buf = self._buf[close_m.end() :]
                    self._mode = "prose"
                    self._leaked_end_re = None
                    continue
                if final:
                    if len(self.leaked_tool_preview) < 400:
                        self.leaked_tool_preview = (self.leaked_tool_preview + self._buf)[:400]
                    self._buf = ""
                    self._mode = "prose"
                    self._leaked_end_re = None
                    break
                # 仅保留末尾 48 字符以防闭合标签跨分块，前段直接静默丢弃
                if len(self._buf) > 48:
                    chunk_drop = self._buf[:-48]
                    if len(self.leaked_tool_preview) < 400:
                        self.leaked_tool_preview = (self.leaked_tool_preview + chunk_drop)[:400]
                    self._buf = self._buf[-48:]
                break

            if self._mode == "inline_math":
                # 行内公式遇到闭合 $ 或换行（容错）结束
                m = re.search(r"(?<!\\)\$|\n", self._buf)
                if m:
                    emitted.append(self._buf[: m.end()])
                    self._at_line_start = self._buf[m.end() - 1] == "\n"
                    self._buf = self._buf[m.end() :]
                    self._mode = "prose"
                    continue
                if final:
                    emitted.append(self._buf)
                    self._buf = ""
                    break
                if len(self._buf) > 1:
                    emitted.append(self._buf[:-1])
                    self._buf = self._buf[-1:]
                break

            # ---------- 当前处于普通正文模式 (prose) ----------
            # 先检查是否出现泄露到正文的 DSML / XML 伪工具调用块，与普通保护区标记比较最早起点
            leaked_open: Optional[re.Match[str]] = None
            leaked_close_re: Optional[re.Pattern[str]] = None
            for open_re, close_re in _LEAKED_TOOL_OPEN_SPECS:
                lm = open_re.search(self._buf)
                if lm is not None and (leaked_open is None or lm.start() < leaked_open.start()):
                    leaked_open = lm
                    leaked_close_re = close_re

            # 查找最早出现的保护区起始标记：``` / ` / $$ / \[ / \( / \begin{...} / $
            tok = re.search(
                r"```|`|\\\[|\\\(|\\begin\{(equation\*?|align\*?|aligned|gather\*?|cases|bmatrix|pmatrix)\}|\$\$|(?<!\\)\$",
                self._buf,
            )

            if leaked_open is not None and (tok is None or leaked_open.start() < tok.start()):
                if leaked_open.start() > 0:
                    prose_before = self._buf[: leaked_open.start()]
                    emitted.append(self._emit_prose_chunk(prose_before, final=True))
                self.saw_leaked_tool_markup = True
                if len(self.leaked_tool_preview) < 400:
                    self.leaked_tool_preview = (self.leaked_tool_preview + leaked_open.group(0))[:400]
                self._buf = self._buf[leaked_open.end() :]
                self._mode = "leaked_tool_markup"
                self._leaked_end_re = leaked_close_re
                continue

            if tok:
                # 若命中单字符 ` 或 $ 恰好在缓冲区末尾，且流未结束，先等下一块确认是不是 ``` 或 $$
                if not final and tok.end() == len(self._buf) and tok.group(0) in ("`", "$"):
                    if tok.start() > 0:
                        safe_prefix = self._buf[: tok.start()]
                        emitted.append(self._emit_prose_chunk(safe_prefix, final=False))
                        self._buf = self._buf[tok.start() :]
                    break

                if tok.start() > 0:
                    prose_before = self._buf[: tok.start()]
                    emitted.append(self._emit_prose_chunk(prose_before, final=True))

                marker = tok.group(0)
                emitted.append(marker)
                self._buf = self._buf[tok.end() :]
                self._at_line_start = False
                if marker == "```":
                    self._mode = "fence"
                elif marker == "`":
                    self._mode = "inline_code"
                elif marker == "$$":
                    self._mode = "display_dollar"
                elif marker == r"\[":
                    self._mode = "display_bracket"
                elif marker == r"\(":
                    self._mode = "inline_paren"
                elif marker.startswith(r"\begin{"):
                    self._mode = "latex_env"
                    self._env_end_marker = f"\\end{{{tok.group(1)}}}"
                else:
                    self._mode = "inline_math"
                continue

            # 没有保护区标记：按行或安全尾留白流式吐出正文
            if final:
                emitted.append(self._emit_prose_chunk(self._buf, final=True))
                self._buf = ""
                break

            # 若缓冲末尾出现未闭合的 DSML / XML 伪工具调用开头前缀（如 "<｜" / "< | | DSML" / "<tool_call"），先暂留等待下一分块确认
            if not final:
                partial_lt = _find_partial_leaked_tool_prefix(self._buf)
                if partial_lt != -1:
                    if partial_lt > 0:
                        ready = self._buf[:partial_lt]
                        self._buf = self._buf[partial_lt:]
                        emitted.append(self._emit_prose_chunk(ready, final=False))
                    break

            # 遇到换行时立刻把整行清洗并吐出，保证终端低延迟响应且不破坏行级规则（如 --- 和 ###）
            nl_idx = self._buf.rfind("\n")
            if nl_idx != -1:
                ready = self._buf[: nl_idx + 1]
                self._buf = self._buf[nl_idx + 1 :]
                emitted.append(self._emit_prose_chunk(ready, final=True))
                continue

            # 行内较长时，若缓冲区里存在未闭合的引用方括号 `[`、Markdown 链接 `](` 或书名号 `《`，短暂等待闭合（上限 320 字符）避免跨片割裂
            open_br = self._buf.rfind("[")
            close_br = self._buf.rfind("]")
            open_link = self._buf.rfind("](")
            close_paren = self._buf.rfind(")")
            open_bk = self._buf.rfind("《")
            close_bk = self._buf.rfind("》")
            has_unclosed_link = open_link != -1 and open_link > close_paren
            has_unclosed_cite = (open_br > close_br) or (open_bk > close_bk) or has_unclosed_link
            if has_unclosed_cite and len(self._buf) < 320:
                starts = [len(self._buf)]
                if open_br > close_br:
                    starts.append(open_br)
                if open_bk > close_bk:
                    starts.append(open_bk)
                if has_unclosed_link:
                    # 回退到该 Markdown 链接的 `[` 起点
                    link_br = self._buf.rfind("[", 0, open_link)
                    starts.append(link_br if link_br != -1 else open_link)
                earliest = min(starts)
                if earliest > 4:
                    ready = self._buf[:earliest]
                    self._buf = self._buf[earliest:]
                    emitted.append(self._emit_prose_chunk(ready, final=False))
                    continue
                break

            # 行内较长时，留足 4 个安全字符处理可能跨块的 ** / -- / —— / ###，前段立刻流式打印
            if len(self._buf) > 10 and not self._at_line_start:
                cut = len(self._buf) - 4
                # 避免切在敏感符号中间，也避免把已闭合的《...》、[...] 或 [...](...) 拦腰截断
                while cut > 0 and self._buf[cut - 1] in ("*", "-", "—", "–", "#", "`", "$", "\\", " "):
                    cut -= 1
                prefix_cand = self._buf[:cut]
                if prefix_cand.rfind("《") > prefix_cand.rfind("》"):
                    cut = prefix_cand.rfind("《")
                prefix_cand = self._buf[:cut]
                if prefix_cand.rfind("[") > prefix_cand.rfind("]"):
                    cut = prefix_cand.rfind("[")
                prefix_cand = self._buf[:cut]
                if prefix_cand.rfind("](") > prefix_cand.rfind(")"):
                    lb = prefix_cand.rfind("[", 0, prefix_cand.rfind("]("))
                    cut = lb if lb != -1 else prefix_cand.rfind("](")
                if cut > 0:
                    ready = self._buf[:cut]
                    self._buf = self._buf[cut:]
                    emitted.append(self._emit_prose_chunk(ready, final=False))
                    continue
            break

        return "".join(emitted)

    def _emit_prose_chunk(self, raw: str, *, final: bool) -> str:
        if not raw:
            return ""
        cleaned = _clean_prose_text(raw, at_line_start=self._at_line_start)
        if raw.endswith("\n"):
            self._at_line_start = True
        elif cleaned.strip():
            self._at_line_start = False
        return cleaned


@dataclass
class StreamedRunSummary:
    """一次流式 Agent 运行的完整结构化结果（供 CLI 交互与自动化验收复用）。"""

    final_text: str
    raw_final_text: str
    called_tools: list[dict[str, str]] = field(default_factory=list)
    input_list: list[Any] = field(default_factory=list)
    streamed_chunk_count: int = 0


async def run_agent_streamed(
    agent: Agent,
    run_input: str | list[Any],
    *,
    context: Any = None,
    max_turns: int = 200,
    print_to_console: bool = True,
    assistant_label: str | None = None,
    on_text_delta: Optional[Callable[[str], None]] = None,
    on_tool_call: Optional[Callable[[str, str], None]] = None,
    apply_human_style_filter: bool = True,
) -> StreamedRunSummary:
    """统一流式运行入口：逐字实时打印文本，即时提示工具调用，并过滤 AI 味符号。"""
    streamed = Runner.run_streamed(
        agent,
        run_input,
        context=context,
        max_turns=max_turns,
        run_config=RunConfig(tool_not_found_behavior="return_error_to_model"),
    )

    text_filter = HumanStyleStreamFilter() if apply_human_style_filter else None
    emitted_parts: list[str] = []
    raw_parts: list[str] = []
    called_tools: list[dict[str, str]] = []
    chunk_count = 0
    header_printed = False

    def _write_text(piece: str) -> None:
        nonlocal header_printed
        if not piece:
            return
        emitted_parts.append(piece)
        if on_text_delta is not None:
            on_text_delta(piece)
        elif print_to_console:
            if not header_printed and assistant_label:
                sys.stdout.write(f"\n{assistant_label}: ")
                header_printed = True
            sys.stdout.write(piece)
            sys.stdout.flush()

    async for event in streamed.stream_events():
        if isinstance(event, RawResponsesStreamEvent) and isinstance(event.data, ResponseTextDeltaEvent):
            delta = event.data.delta or ""
            if not delta:
                continue
            chunk_count += 1
            raw_parts.append(delta)
            clean_piece = text_filter.feed(delta) if text_filter is not None else delta
            _write_text(clean_piece)

        elif isinstance(event, RunItemStreamEvent) and event.name == "tool_called":
            # 若工具调用前已打印了一半流式文字，先刷新缓冲并换行，避免提示和正文粘在一起
            if text_filter is not None:
                _write_text(text_filter.flush())
            item = event.item
            if isinstance(item, ToolCallItem):
                raw = item.raw_item
                t_name = str(getattr(raw, "name", None) or getattr(item, "_resolved_tool_name", "unknown_tool"))
                t_args = str(getattr(raw, "arguments", ""))
                called_tools.append({"tool": t_name, "arguments": t_args})
                preview = t_args if len(t_args) <= 180 else t_args[:180] + "..."
                if on_tool_call is not None:
                    on_tool_call(t_name, preview)
                elif print_to_console:
                    if header_printed:
                        sys.stdout.write("\n")
                        header_printed = False
                    sys.stdout.write(f"[调用工具 {t_name}] 参数: {preview}\n")
                    sys.stdout.flush()

    # 冲刷流末尾残余字符
    if text_filter is not None:
        _write_text(text_filter.flush())

    if print_to_console and header_printed:
        sys.stdout.write("\n")
        sys.stdout.flush()

    raw_final = "".join(raw_parts).strip() or str(streamed.final_output or "").strip()
    final_clean = "".join(emitted_parts).strip()
    if not final_clean and raw_final:
        final_clean = clean_human_style_text(raw_final) if apply_human_style_filter else raw_final
        if print_to_console and on_text_delta is None:
            prefix = f"\n{assistant_label}: " if assistant_label else ""
            sys.stdout.write(f"{prefix}{final_clean}\n")
            sys.stdout.flush()

    return StreamedRunSummary(
        final_text=final_clean,
        raw_final_text=raw_final,
        called_tools=called_tools,
        input_list=streamed.to_input_list(),
        streamed_chunk_count=chunk_count,
    )
