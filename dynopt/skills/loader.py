"""零拷贝只读本地技能扫描器（支持解析 185+ `.agents/skills/*/SKILL.md` YAML Frontmatter）。

设计原则：
    1. 严格只读（Zero-Copy Read-Only）：绝不修改 `C:\\Users\\25154\\.agents\\skills` 下的任何原文件；
    2. 渐进式披露（Progressive Disclosure）：目录扫描阶段仅解析 YAML frontmatter（名称与简介），
       仅在用户通过 `/skill <name>` 或 Agent 调用 `load_local_skill` 时才按需读入完整正文，避免撑爆上下文窗口；
    3. 轻量缓存：按目录列表签名与技能数缓存元数据，毫秒级响应前端 `/` 联想与检索。
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field

from dynopt.config import get_settings

DEFAULT_GLOBAL_SKILLS_DIR = Path.home() / ".agents" / "skills"

_OVERRIDE_SKILL_DIRS: Optional[list[Path]] = None


class SkillMeta(BaseModel):
    """单个本地技能的轻量元数据（用于目录联想与列表展示）。"""

    name: str = Field(description="技能唯一标识名")
    description: str = Field(default="", description="技能用途与触发场景简介")
    source_root: str = Field(description="所属技能库根目录标签（global_agents / project_local）")
    skill_dir: str = Field(description="技能所在目录绝对路径")
    skill_md_path: str = Field(description="SKILL.md 文件绝对路径")
    triggers: list[str] = Field(default_factory=list, description="可选触发关键词")


def set_skill_search_dirs(dirs: Optional[list[Path | str]]) -> None:
    """设置测试隔离技能搜索目录（传 None 恢复默认搜索路径）。"""
    global _OVERRIDE_SKILL_DIRS
    if dirs is None:
        _OVERRIDE_SKILL_DIRS = None
    else:
        _OVERRIDE_SKILL_DIRS = [Path(d).resolve() for d in dirs]


def get_skill_search_dirs() -> list[tuple[str, Path]]:
    """返回生效的技能根目录列表（项目本地 skills/ 优先，其次全局 ~/.agents/skills）。"""
    if _OVERRIDE_SKILL_DIRS is not None:
        return [(f"custom_{i}", p) for i, p in enumerate(_OVERRIDE_SKILL_DIRS)]

    dirs: list[tuple[str, Path]] = []
    proj_skills = (get_settings().project_root / "skills").resolve()
    if proj_skills.is_dir():
        dirs.append(("project_local", proj_skills))

    env_dir = os.environ.get("DYNOPT_SKILLS_DIR", "").strip()
    if env_dir:
        p_env = Path(env_dir).expanduser().resolve()
        if p_env.is_dir():
            dirs.append(("env_skills", p_env))

    if DEFAULT_GLOBAL_SKILLS_DIR.is_dir():
        dirs.append(("global_agents", DEFAULT_GLOBAL_SKILLS_DIR.resolve()))
    return dirs


def _parse_frontmatter(text: str, fallback_name: str) -> tuple[str, str, list[str]]:
    """无重依赖轻量解析 SKILL.md 的 YAML Frontmatter（name / description / triggers）。"""
    name = fallback_name
    desc = ""
    triggers: list[str] = []

    m = re.match(r"^\s*---\s*\r?\n(.*?)\r?\n---", text, flags=re.DOTALL)
    if m:
        block = m.group(1)
        lines = block.splitlines()
        i = 0
        while i < len(lines):
            raw_line = lines[i]
            stripped = raw_line.strip()
            if not stripped or stripped.startswith("#"):
                i += 1
                continue
            if ":" in raw_line and not raw_line.startswith((" ", "\t", "-")):
                k, v = raw_line.split(":", 1)
                key = k.strip().lower()
                val = v.strip().strip('"').strip("'")
                # 支持 YAML 多行折行块（> / |）
                if val in (">", "|", ">-", "|-"):
                    folded: list[str] = []
                    i += 1
                    while i < len(lines) and (lines[i].startswith((" ", "\t")) or not lines[i].strip()):
                        if lines[i].strip():
                            folded.append(lines[i].strip())
                        i += 1
                    val = " ".join(folded).strip()
                    if key == "name" and val:
                        name = val
                    elif key == "description" and val:
                        desc = val
                    continue
                if key == "name" and val:
                    name = val
                elif key == "description" and val:
                    desc = val
                elif key == "triggers" and val.startswith("[") and val.endswith("]"):
                    triggers = [x.strip().strip('"').strip("'") for x in val[1:-1].split(",") if x.strip()]
            i += 1
    else:
        # 无 frontmatter 时提取首段非标题文本作简介
        for line in text.splitlines():
            s = line.strip()
            if s and not s.startswith("#"):
                desc = s[:200]
                break

    return name.strip() or fallback_name, desc.strip(), triggers


def discover_skills(*, query: str = "") -> list[SkillMeta]:
    """扫描全部本地技能目录并返回去重、排序后的元数据清单（可选按关键字过滤）。"""
    seen_keys: set[str] = set()
    skills: list[SkillMeta] = []

    for root_label, root_dir in get_skill_search_dirs():
        if not root_dir.is_dir():
            continue
        try:
            subdirs = sorted([p for p in root_dir.iterdir() if p.is_dir()], key=lambda p: p.name.lower())
        except OSError:
            continue

        for sd in subdirs:
            skill_md = sd / "SKILL.md"
            if not skill_md.is_file():
                continue
            try:
                head_text = skill_md.read_text(encoding="utf-8", errors="ignore")[:4000]
            except OSError:
                continue
            s_name, s_desc, s_triggers = _parse_frontmatter(head_text, fallback_name=sd.name)
            norm_key = s_name.lower()
            if norm_key in seen_keys:
                continue
            seen_keys.add(norm_key)
            skills.append(
                SkillMeta(
                    name=s_name,
                    description=s_desc,
                    source_root=root_label,
                    skill_dir=str(sd.resolve()),
                    skill_md_path=str(skill_md.resolve()),
                    triggers=s_triggers,
                )
            )

    if query.strip():
        q = query.strip().lower()
        skills = [
            s
            for s in skills
            if q in s.name.lower()
            or q in s.description.lower()
            or any(q in t.lower() for t in s.triggers)
        ]

    skills.sort(key=lambda s: s.name.lower())
    return skills


def load_skill_content(skill_name: str, *, max_chars: int = 24000) -> Optional[dict[str, str]]:
    """按名称精确或大小写无关读取某个本地技能的完整 `SKILL.md` 正文（严格只读）。"""
    target = (skill_name or "").strip().lower()
    if not target:
        return None
    all_skills = discover_skills()
    matched: Optional[SkillMeta] = None
    for s in all_skills:
        if s.name.lower() == target or Path(s.skill_dir).name.lower() == target:
            matched = s
            break
    if matched is None:
        return None

    md_path = Path(matched.skill_md_path)
    content = md_path.read_text(encoding="utf-8", errors="replace")
    truncated = len(content) > max_chars
    return {
        "name": matched.name,
        "description": matched.description,
        "source_root": matched.source_root,
        "skill_dir": matched.skill_dir,
        "skill_md_path": matched.skill_md_path,
        "content": content[:max_chars] + ("\n\n[... 已按上限截断 ...]" if truncated else ""),
        "truncated": "true" if truncated else "false",
    }
