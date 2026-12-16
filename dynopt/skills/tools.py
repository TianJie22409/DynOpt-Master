"""本地技能库的 MiniMax 兼容 `@function_tool(strict_mode=False)` 渐进式披露工具。"""

from __future__ import annotations

import json

from agents import function_tool

from dynopt.skills.loader import discover_skills, load_skill_content


@function_tool(strict_mode=False)
def list_local_skills(query: str = "", limit: int = 30) -> str:
    """检索本机 `.agents/skills` 与项目技能库中的可用技能目录（仅返回名称与简介，不撑爆上下文）。

    Args:
        query: 可选过滤关键词（支持中英文子串，如 `paper`、`diagram`、`pdf`、`research`）。留空返回前 limit 条。
        limit: 最多返回条数（1~100，默认 30）。

    Returns:
        包含总数与技能摘要列表的 JSON 字符串。
    """
    safe_limit = max(1, min(100, int(limit)))
    all_hits = discover_skills(query=query)
    return json.dumps(
        {
            "status": "ok",
            "total_matched": len(all_hits),
            "skills": [
                {
                    "name": s.name,
                    "description": s.description[:180],
                    "source_root": s.source_root,
                }
                for s in all_hits[:safe_limit]
            ],
        },
        ensure_ascii=False,
        indent=2,
    )


@function_tool(strict_mode=False)
def load_local_skill(skill_name: str) -> str:
    """按需加载指定本地技能的完整 `SKILL.md` 操作指令（严格只读，零拷贝挂载）。

    Args:
        skill_name: 技能名称或目录名（如 `dl_framework`、`nature-writing`、`scientific-writing`）。

    Returns:
        包含技能元数据与完整操作规范的 JSON 字符串。
    """
    data = load_skill_content(skill_name)
    if data is None:
        return json.dumps(
            {
                "status": "not_found",
                "message": f"未找到名为 '{skill_name}' 的本地技能，请先调用 list_local_skills 查询准确名称。",
            },
            ensure_ascii=False,
        )
    return json.dumps({"status": "ok", **data}, ensure_ascii=False)
