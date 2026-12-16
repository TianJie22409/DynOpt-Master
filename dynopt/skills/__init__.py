"""本地技能库零拷贝发现与渐进式加载模块（自动扫描 C:\\Users\\...\\.agents\\skills 与项目 skills/）。"""

from dynopt.skills.loader import (
    DEFAULT_GLOBAL_SKILLS_DIR,
    SkillMeta,
    discover_skills,
    get_skill_search_dirs,
    load_skill_content,
    set_skill_search_dirs,
)
from dynopt.skills.tools import list_local_skills, load_local_skill

__all__ = [
    "DEFAULT_GLOBAL_SKILLS_DIR",
    "SkillMeta",
    "get_skill_search_dirs",
    "set_skill_search_dirs",
    "discover_skills",
    "load_skill_content",
    "list_local_skills",
    "load_local_skill",
]
