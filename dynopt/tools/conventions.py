"""统一数学约定规范（docs/MATH_CONVENTIONS.md）按需分章读取工具。

设计原则（渐进式披露、零上下文膨胀）：
    - `docs/MATH_CONVENTIONS.md` 作为项目唯一数学根基规范（Single Source of Truth），
      绝不将全量 15 章一次性灌入 Agent 系统提示词；
    - 仅在涉及脉冲控制/QVI、非零和博弈、PDE 伴随、MFG/MFC、RL、PINN/PIOL 或航天器轨道姿态等
      专项建模与排障时，由智能体按章节编号或关键词按需调用 `load_math_convention_section`。
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from agents import function_tool

_CHAPTER_HEADING_RE = re.compile(r"^##\s+(\d+)\.\s+(.+?)\s*$")

_SECTION_ALIASES: dict[str, str] = {
    "0": "0",
    "global": "0",
    "core": "0",
    "conventions": "0",
    "1": "1",
    "symbols": "1",
    "notation": "1",
    "2": "2",
    "dynamics": "2",
    "hybrid": "2",
    "3": "3",
    "optimal_control": "3",
    "oc": "3",
    "lqr": "3",
    "pmp": "3",
    "hjb": "3",
    "pde": "3",
    "bsde": "3",
    "stochastic": "3",
    "smp": "3",
    "4": "4",
    "impulse": "4",
    "impulsive": "4",
    "qvi": "4",
    "icmp": "4",
    "5": "5",
    "game": "5",
    "games": "5",
    "differential_game": "5",
    "hji": "5",
    "nash": "5",
    "6": "6",
    "mfg": "6",
    "mfc": "6",
    "mean_field": "6",
    "fpk": "6",
    "7": "7",
    "rl": "7",
    "mdp": "7",
    "ppo": "7",
    "sac": "7",
    "pamdp": "7",
    "8": "8",
    "pinn": "8",
    "piol": "8",
    "operator": "8",
    "deeponet": "8",
    "fno": "8",
    "9": "9",
    "spacecraft": "9",
    "orbit": "9",
    "hcw": "9",
    "roe": "9",
    "attitude": "9",
    "lvlh": "9",
    "10": "10",
    "tasks": "10",
    "matrix": "10",
    "11": "11",
    "mapping": "11",
    "bridges": "11",
    "12": "12",
    "verification": "12",
    "verifier": "12",
    "artifacts": "12",
    "13": "13",
    "pitfalls": "13",
    "failures": "13",
    "debug": "13",
    "14": "14",
    "reporting": "14",
    "output": "14",
}


def get_math_conventions_path() -> Path:
    """定位项目根基数学约定文件 `docs/MATH_CONVENTIONS.md`。"""
    return Path(__file__).resolve().parents[2] / "docs" / "MATH_CONVENTIONS.md"


def _parse_chapters(text: str) -> list[dict[str, str]]:
    """按二级标题 `## N. 标题` 切分全部章节。"""
    lines = text.splitlines()
    starts: list[tuple[int, str, str]] = []
    for idx, line in enumerate(lines):
        m = _CHAPTER_HEADING_RE.match(line)
        if m:
            starts.append((idx, m.group(1), m.group(2).strip()))

    chapters: list[dict[str, str]] = []
    for pos, (start_idx, num, title) in enumerate(starts):
        end_idx = starts[pos + 1][0] if pos + 1 < len(starts) else len(lines)
        body = "\n".join(lines[start_idx:end_idx]).strip()
        chapters.append({"chapter_id": num, "title": title, "content": body})
    return chapters


def list_math_convention_sections() -> list[dict[str, Any]]:
    """列出 `docs/MATH_CONVENTIONS.md` 全部章节的紧凑索引（不返回正文）。"""
    path = get_math_conventions_path()
    if not path.is_file():
        return []
    chapters = _parse_chapters(path.read_text(encoding="utf-8"))
    return [
        {
            "chapter_id": ch["chapter_id"],
            "title": ch["title"],
            "chars": len(ch["content"]),
        }
        for ch in chapters
    ]


def read_math_convention_section(section: str = "index") -> dict[str, Any]:
    """按章节号、英文别名或中文关键词精准读取 `docs/MATH_CONVENTIONS.md` 对应章节。"""
    path = get_math_conventions_path()
    if not path.is_file():
        return {"status": "error", "message": f"未找到数学约定文件：{path}"}

    chapters = _parse_chapters(path.read_text(encoding="utf-8"))
    index_items = [
        {"chapter_id": ch["chapter_id"], "title": ch["title"], "chars": len(ch["content"])}
        for ch in chapters
    ]

    key = (section or "index").strip().lower()
    if key in ("", "index", "toc", "list", "catalog"):
        ch0 = next((c for c in chapters if c["chapter_id"] == "0"), None)
        return {
            "status": "ok",
            "source_path": str(path),
            "mode": "index",
            "sections": index_items,
            "chapter_0_summary": ch0["content"] if ch0 else "",
        }

    # 1. 精确编号或英文别名命中
    norm_key = re.sub(r"[\s\-]+", "_", key)
    mapped_id = _SECTION_ALIASES.get(norm_key)
    if mapped_id is not None:
        hit = next((c for c in chapters if c["chapter_id"] == mapped_id), None)
        if hit is not None:
            return {
                "status": "ok",
                "source_path": str(path),
                "chapter_id": hit["chapter_id"],
                "title": hit["title"],
                "content": hit["content"],
            }

    # 2. 按标题或正文关键词模糊命中（支持中文如 "航天器"、"脉冲"、"平均场"、"失效"）
    raw_q = (section or "").strip().lower()
    for ch in chapters:
        if raw_q in ch["title"].lower():
            return {
                "status": "ok",
                "source_path": str(path),
                "chapter_id": ch["chapter_id"],
                "title": ch["title"],
                "content": ch["content"],
            }
    for ch in chapters:
        if raw_q in ch["content"].lower():
            return {
                "status": "ok",
                "source_path": str(path),
                "chapter_id": ch["chapter_id"],
                "title": ch["title"],
                "content": ch["content"],
            }

    return {
        "status": "error",
        "message": f"未匹配到章节 '{section}'，请使用章节编号 0-14 或常见关键词。",
        "sections": index_items,
    }


@function_tool(strict_mode=False)
def load_math_convention_section(section: str = "index") -> str:
    """按需读取项目根基规范 docs/MATH_CONVENTIONS.md 的目录或单个章节细则（极省上下文）。

    Args:
        section: 目标章节，可传 `"index"`（目录 + 第 0 章全局约定）、章节号 `"0"` 到 `"14"`，
            或关键词（如 `"impulse"` / `"qvi"` / `"game"` / `"mfg"` / `"rl"` / `"pinn"` /
            `"piol"` / `"spacecraft"` / `"pde"` / `"verification"` / `"pitfalls"` / `"航天器"` / `"脉冲"`）。

    Returns:
        包含匹配章节标题与完整数学规范正文的 JSON 字符串。
    """
    return json.dumps(read_math_convention_section(section), ensure_ascii=False, indent=2)
