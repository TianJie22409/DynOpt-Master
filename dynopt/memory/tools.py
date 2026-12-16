"""长期科研记忆库的 Agent 工具封装（严格遵守 MiniMax strict_mode=False 与纯英文 ASCII 铁律）。"""

from __future__ import annotations

import json
from typing import Optional

from agents import function_tool

from dynopt.memory.store import MemoryCategory, ResearchMemoryStore

_DEFAULT_MEMORY_STORE: Optional[ResearchMemoryStore] = None


def set_default_memory_store(store: Optional[ResearchMemoryStore]) -> None:
    """注入全局默认记忆库实例（CLI 启动挂载真实 data/memory.sqlite，单元测试隔离至 tmp_path）。"""
    global _DEFAULT_MEMORY_STORE
    _DEFAULT_MEMORY_STORE = store


def get_default_memory_store() -> ResearchMemoryStore:
    """获取当前生效的长期科研记忆库实例（未显式设置时按 config.py 懒加载）。"""
    global _DEFAULT_MEMORY_STORE
    if _DEFAULT_MEMORY_STORE is None:
        _DEFAULT_MEMORY_STORE = ResearchMemoryStore.from_settings()
    return _DEFAULT_MEMORY_STORE


@function_tool(strict_mode=False)
def save_research_memory(
    key: str,
    content: str,
    category: MemoryCategory = "preference",
    importance: int = 3,
) -> str:
    """将用户的长期科研习惯、数学符号约定、课题背景或排障经验持久化写入本地 SQLite 记忆库。

    当用户说“记住我以后默认……”、“保存我的偏好”或确认了一条值得跨会话保留的科研约定时调用。
    相同的 key 会幂等覆盖更新。

    Args:
        key: 简洁唯一的英文或下划线标识键，例如 `target_journal`、`cost_convention`、`gpu_budget`。
        content: 清晰具体的记忆正文内容。
        category: 分类，可选 `preference`（研究偏好）、`convention`（数学/编码约定）、`project_fact`（课题事实）、`pitfall`（排障经验）。
        importance: 重要程度 1 到 5，默认为 3（5 最高，优先动态注入提示词）。
    """
    try:
        entry = get_default_memory_store().upsert(
            key=key,
            content=content,
            category=category,
            importance=importance,
        )
        return json.dumps(
            {
                "status": "ok",
                "saved": entry.model_dump(mode="json"),
            },
            ensure_ascii=False,
            indent=2,
        )
    except Exception as exc:
        return json.dumps(
            {"status": "error", "message": f"{type(exc).__name__}: {exc}"},
            ensure_ascii=False,
        )


@function_tool(strict_mode=False)
def search_research_memory(
    query: str = "",
    category: Optional[MemoryCategory] = None,
    limit: int = 10,
) -> str:
    """从本地 SQLite 长期记忆库中检索用户的科研习惯、数学约定或历史课题事实。

    Args:
        query: 搜索关键词（留空则返回按重要度排序的最近记忆）。
        category: 可选分类过滤（preference / convention / project_fact / pitfall）。
        limit: 最多返回条数，默认 10。
    """
    entries = get_default_memory_store().search(query=query, category=category, limit=limit)
    return json.dumps(
        {
            "count": len(entries),
            "memories": [e.model_dump(mode="json") for e in entries],
        },
        ensure_ascii=False,
        indent=2,
    )


@function_tool(strict_mode=False)
def delete_research_memory(key: str) -> str:
    """按唯一 key 从本地 SQLite 长期记忆库删除过时或用户要求遗忘的记忆条目。

    Args:
        key: 待删除记忆的唯一键名。
    """
    deleted = get_default_memory_store().delete(key)
    return json.dumps(
        {"status": "ok" if deleted else "not_found", "deleted": deleted, "key": key.strip()},
        ensure_ascii=False,
    )
