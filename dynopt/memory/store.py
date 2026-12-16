"""SQLite WAL 长期科研记忆存储引擎（第 7 关核心组件之一）。

设计目标：
    - 零外部数据库依赖：使用 Python 标准库 `sqlite3` 并开启 WAL 日志模式，存放在 `data/memory.sqlite`；
    - 幂等覆盖更新：以规范化的 `key` 作为唯一键，更新同一偏好时直接覆盖，绝不积累互相打架的脏记忆；
    - 中英双语友好召回：按空白/标点切词对 `key`、`content`、`category` 做加权打分检索，兼顾重要性与更新时间；
    - 轻量化动态注入：`render_prompt_block()` 只把高优先级要点拼成紧凑短段落注入 Coordinator 提示词，空库零开销。
"""

from __future__ import annotations

import re
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator, Literal, Optional

from pydantic import BaseModel, Field

from dynopt.config import Settings, get_settings

MemoryCategory = Literal["preference", "convention", "project_fact", "pitfall"]

_VALID_CATEGORIES: set[str] = {"preference", "convention", "project_fact", "pitfall"}

_CATEGORY_LABELS: dict[str, str] = {
    "preference": "研究偏好",
    "convention": "数学与编码约定",
    "project_fact": "课题与环境事实",
    "pitfall": "排障经验",
}


class MemoryEntry(BaseModel):
    """单条持久化长期科研记忆契约。"""

    key: str = Field(description="记忆唯一短键，如 target_journal / cost_convention")
    category: MemoryCategory = Field(default="preference", description="记忆分类")
    content: str = Field(description="记忆正文内容")
    importance: int = Field(default=3, ge=1, le=5, description="优先级 1-5（5 最高，优先注入提示词）")
    created_at: str = Field(description="ISO-8601 UTC 创建时间")
    updated_at: str = Field(description="ISO-8601 UTC 最近更新时间")
    hit_count: int = Field(default=0, ge=0, description="被检索命中的累计次数")
    enabled: bool = Field(default=True, description="是否启用自动注入对话系统提示词（暂停时保留记录但不影响其他任务）")


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _tokenize_query(query: str) -> list[str]:
    """兼容中英文混合检索词的温和分词：拆出英文单词、数字与连续中文片段。"""
    cleaned = (query or "").strip().lower()
    if not cleaned:
        return []
    tokens = re.findall(r"[a-z0-9_.\-]+|[\u4e00-\u9fff]+", cleaned)
    # 对较长中文词段补充 2-gram，提高“投稿期刊”命中“默认投 IEEE 期刊”的召回率
    expanded: list[str] = []
    for tok in tokens:
        expanded.append(tok)
        if re.fullmatch(r"[\u4e00-\u9fff]{3,}", tok):
            for i in range(len(tok) - 1):
                expanded.append(tok[i : i + 2])
    return list(dict.fromkeys(expanded))


class ResearchMemoryStore:
    """基于 SQLite WAL 的跨会话长期科研记忆库。"""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path).resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @classmethod
    def from_settings(
        cls,
        settings: Optional[Settings] = None,
        *,
        db_path: Optional[Path | str] = None,
    ) -> ResearchMemoryStore:
        cfg = settings or get_settings()
        target = Path(db_path) if db_path is not None else (cfg.resolved_data_dir / "memory.sqlite")
        return cls(target)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            conn.execute("PRAGMA busy_timeout=5000;")
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS research_memories (
                    key TEXT PRIMARY KEY,
                    category TEXT NOT NULL DEFAULT 'preference',
                    content TEXT NOT NULL,
                    importance INTEGER NOT NULL DEFAULT 3,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    hit_count INTEGER NOT NULL DEFAULT 0,
                    enabled INTEGER NOT NULL DEFAULT 1
                );
                """
            )
            # 零停机平滑迁移：为已有 memory.sqlite 补齐 enabled 开关列
            cols = {str(r["name"]) for r in conn.execute("PRAGMA table_info(research_memories)").fetchall()}
            if "enabled" not in cols:
                conn.execute("ALTER TABLE research_memories ADD COLUMN enabled INTEGER NOT NULL DEFAULT 1;")
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_memories_rank
                ON research_memories (importance DESC, updated_at DESC);
                """
            )

    @staticmethod
    def _row_to_entry(row: sqlite3.Row) -> MemoryEntry:
        cat = str(row["category"])
        if cat not in _VALID_CATEGORIES:
            cat = "preference"
        raw_enabled = row["enabled"] if "enabled" in row.keys() else 1
        return MemoryEntry(
            key=str(row["key"]),
            category=cat,  # type: ignore[arg-type]
            content=str(row["content"]),
            importance=int(row["importance"]),
            created_at=str(row["created_at"]),
            updated_at=str(row["updated_at"]),
            hit_count=int(row["hit_count"]),
            enabled=bool(raw_enabled),
        )

    def upsert(
        self,
        key: str,
        content: str,
        *,
        category: MemoryCategory = "preference",
        importance: int = 3,
    ) -> MemoryEntry:
        """新增或覆盖更新一条长期记忆（按 key 幂等去重）。"""
        clean_key = re.sub(r"\s+", "_", (key or "").strip())
        clean_content = (content or "").strip()
        if not clean_key:
            raise ValueError("记忆 key 不能为空。")
        if not clean_content:
            raise ValueError("记忆 content 不能为空。")

        safe_cat: str = category if category in _VALID_CATEGORIES else "preference"
        safe_imp = max(1, min(5, int(importance)))
        now = _utc_now_iso()

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO research_memories (key, category, content, importance, created_at, updated_at, hit_count)
                VALUES (?, ?, ?, ?, ?, ?, 0)
                ON CONFLICT(key) DO UPDATE SET
                    category = excluded.category,
                    content = excluded.content,
                    importance = excluded.importance,
                    updated_at = excluded.updated_at;
                """,
                (clean_key, safe_cat, clean_content, safe_imp, now, now),
            )
            row = conn.execute(
                "SELECT * FROM research_memories WHERE key = ?;",
                (clean_key,),
            ).fetchone()
        assert row is not None
        return self._row_to_entry(row)

    def get(self, key: str) -> Optional[MemoryEntry]:
        clean_key = re.sub(r"\s+", "_", (key or "").strip())
        if not clean_key:
            return None
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM research_memories WHERE key = ?;",
                (clean_key,),
            ).fetchone()
        return self._row_to_entry(row) if row is not None else None

    def list_memories(
        self,
        *,
        category: Optional[MemoryCategory] = None,
        limit: int = 50,
        only_enabled: bool = False,
    ) -> list[MemoryEntry]:
        """按重要度与最近更新时间降序返回长期记忆（可按分类或仅已启用条目过滤）。"""
        safe_limit = max(1, min(200, int(limit)))
        clauses: list[str] = []
        params: list[object] = []
        if category and category in _VALID_CATEGORIES:
            clauses.append("category = ?")
            params.append(category)
        if only_enabled:
            clauses.append("enabled = 1")
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(safe_limit)
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT * FROM research_memories
                {where_sql}
                ORDER BY importance DESC, updated_at DESC
                LIMIT ?;
                """,
                tuple(params),
            ).fetchall()
        return [self._row_to_entry(r) for r in rows]

    def search(
        self,
        query: str = "",
        *,
        category: Optional[MemoryCategory] = None,
        limit: int = 10,
        include_disabled: bool = False,
    ) -> list[MemoryEntry]:
        """按中英文关键词与分类检索长期记忆，默认仅检索已启用条目，命中后自动累加 hit_count。"""
        safe_limit = max(1, min(50, int(limit)))
        all_rows = self.list_memories(category=category, limit=200, only_enabled=not include_disabled)
        tokens = _tokenize_query(query)
        if not tokens:
            selected = all_rows[:safe_limit]
        else:
            scored: list[tuple[float, MemoryEntry]] = []
            for entry in all_rows:
                hay_key = entry.key.lower()
                hay_body = f"{entry.category} {entry.content}".lower()
                score = 0.0
                for tok in tokens:
                    if tok in hay_key:
                        score += 2.5
                    if tok in hay_body:
                        score += 1.2
                if score > 0:
                    # 加上轻量重要度偏置，同等命中优先展示重要习惯
                    scored.append((score + 0.15 * entry.importance, entry))
            scored.sort(key=lambda pair: (pair[0], pair[1].updated_at), reverse=True)
            selected = [entry for _, entry in scored[:safe_limit]]

        if selected:
            keys = [e.key for e in selected]
            with self._connect() as conn:
                conn.executemany(
                    "UPDATE research_memories SET hit_count = hit_count + 1 WHERE key = ?;",
                    [(k,) for k in keys],
                )
        return selected

    def delete(self, key: str) -> bool:
        """按唯一 key 删除一条长期记忆。"""
        clean_key = re.sub(r"\s+", "_", (key or "").strip())
        if not clean_key:
            return False
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM research_memories WHERE key = ?;", (clean_key,))
            return cur.rowcount > 0

    def delete_many(self, keys: list[str]) -> int:
        """批量按 key 删除多条长期记忆，返回实际删除条数。"""
        cleaned = [re.sub(r"\s+", "_", (k or "").strip()) for k in keys]
        cleaned = [k for k in dict.fromkeys(cleaned) if k]
        if not cleaned:
            return 0
        placeholders = ",".join("?" for _ in cleaned)
        with self._connect() as conn:
            cur = conn.execute(
                f"DELETE FROM research_memories WHERE key IN ({placeholders});",
                tuple(cleaned),
            )
            return int(cur.rowcount)

    def set_enabled(self, key: str, enabled: bool) -> Optional[MemoryEntry]:
        """启用或暂停一条长期记忆（暂停后保留条目但不再自动注入对话提示词）。"""
        clean_key = re.sub(r"\s+", "_", (key or "").strip())
        if not clean_key:
            return None
        now = _utc_now_iso()
        with self._connect() as conn:
            cur = conn.execute(
                "UPDATE research_memories SET enabled = ?, updated_at = ? WHERE key = ?;",
                (1 if enabled else 0, now, clean_key),
            )
            if cur.rowcount == 0:
                return None
            row = conn.execute(
                "SELECT * FROM research_memories WHERE key = ?;",
                (clean_key,),
            ).fetchone()
        return self._row_to_entry(row) if row is not None else None

    def clear_all(self) -> int:
        """清空全部记忆条目，返回删除条数。"""
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM research_memories;")
            return int(cur.rowcount)

    def render_prompt_block(self, *, limit: int = 12, max_chars: int = 1800) -> str:
        """生成适合动态注入 Coordinator 系统提示词的精简记忆块（仅注入已启用条目，空库返回空串）。"""
        entries = self.list_memories(limit=limit, only_enabled=True)
        if not entries:
            return ""
        lines = [
            "以下是用户跨会话保存的长期科研记忆（优先遵守这些约定和偏好，如有冲突以当前轮次明确指令为准）："
        ]
        used = len(lines[0])
        for entry in entries:
            cat_label = _CATEGORY_LABELS.get(entry.category, entry.category)
            line = f"- [{cat_label} | {entry.key}] {entry.content}"
            if used + len(line) + 1 > max_chars:
                break
            lines.append(line)
            used += len(line) + 1
        return "\n".join(lines)
