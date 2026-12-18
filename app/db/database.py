"""Web 工作台持久化数据库（SQLite WAL + PBKDF2 密码哈希 + HMAC 会话令牌 + 无损 item_json）。"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import secrets
import sqlite3
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Optional


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _normalize_workspace_path(raw: Optional[str]) -> Optional[str]:
    text = str(raw or "").strip()
    if not text:
        return None
    try:
        return str(Path(text).expanduser().resolve())
    except OSError:
        return text


def _workspace_path_key(raw: Optional[str]) -> str:
    norm = _normalize_workspace_path(raw)
    if not norm:
        return ""
    return os.path.normcase(norm)


def hash_password(password: str) -> str:
    """使用 PBKDF2-HMAC-SHA256 与 16 字节随机盐计算安全密码哈希。"""
    salt = secrets.token_bytes(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 120_000)
    return f"pbkdf2_sha256${salt.hex()}${dk.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    """恒定时间比对密码哈希。"""
    try:
        scheme, salt_hex, dk_hex = stored_hash.split("$", 2)
        if scheme != "pbkdf2_sha256":
            return False
        salt = bytes.fromhex(salt_hex)
        expected = bytes.fromhex(dk_hex)
        actual = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 120_000)
        return hmac.compare_digest(actual, expected)
    except Exception:
        return False


def sign_session_token(user_id: str, username: str, secret: str, ttl_seconds: int = 86400 * 7) -> str:
    """签发带过期时间的 HMAC-SHA256 会话令牌（不依赖第三方 JWT 库）。"""
    payload = {"uid": user_id, "usr": username, "exp": int(time.time()) + int(ttl_seconds)}
    raw = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    b64 = base64.urlsafe_b64encode(raw).decode("ascii")
    sig = hmac.new(secret.encode("utf-8"), b64.encode("ascii"), hashlib.sha256).hexdigest()
    return f"{b64}.{sig}"


def verify_session_token(token: str, secret: str) -> Optional[dict[str, Any]]:
    """校验 HMAC 签名与有效期，合法时返回 `{user_id, username}`。"""
    try:
        b64, sig = token.rsplit(".", 1)
        expected = hmac.new(secret.encode("utf-8"), b64.encode("ascii"), hashlib.sha256).hexdigest()
        if not hmac.compare_digest(sig, expected):
            return None
        payload = json.loads(base64.urlsafe_b64decode(b64.encode("ascii")).decode("utf-8"))
        if int(payload.get("exp", 0)) < int(time.time()):
            return None
        return {"user_id": str(payload["uid"]), "username": str(payload["usr"])}
    except Exception:
        return None


class AppDatabase:
    """管理 Web 用户账号、多科研会话、以及无损 `item_json` 轨迹存储的 SQLite WAL 引擎。"""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            conn.execute("PRAGMA foreign_keys=ON;")
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS users (
                    user_id TEXT PRIMARY KEY,
                    username TEXT UNIQUE NOT NULL,
                    password_hash TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS chats (
                    chat_id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
                    title TEXT NOT NULL,
                    mode TEXT NOT NULL DEFAULT 'chat',
                    workspace_id TEXT DEFAULT NULL,
                    workspace_root TEXT DEFAULT NULL,
                    is_pinned INTEGER NOT NULL DEFAULT 0,
                    pinned_at TEXT DEFAULT NULL,
                    run_state_json TEXT NOT NULL DEFAULT '{}',
                    history_json TEXT NOT NULL DEFAULT '[]',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS chat_items (
                    item_id TEXT PRIMARY KEY,
                    chat_id TEXT NOT NULL REFERENCES chats(chat_id) ON DELETE CASCADE,
                    seq INTEGER NOT NULL,
                    role TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    item_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_chats_user ON chats(user_id, updated_at DESC);
                CREATE INDEX IF NOT EXISTS idx_items_chat_seq ON chat_items(chat_id, seq ASC);

                CREATE TABLE IF NOT EXISTS model_configs (
                    config_id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
                    name TEXT NOT NULL,
                    provider TEXT NOT NULL DEFAULT '自定义',
                    protocol TEXT NOT NULL DEFAULT 'chat_completions',
                    base_url TEXT NOT NULL,
                    api_key TEXT NOT NULL,
                    model TEXT NOT NULL,
                    reasoning_effort TEXT,
                    context_window INTEGER NOT NULL DEFAULT 128000,
                    is_default INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_models_user ON model_configs(user_id, is_default DESC, created_at ASC);

                CREATE TABLE IF NOT EXISTS workspaces (
                    workspace_id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
                    name TEXT NOT NULL,
                    root_path TEXT NOT NULL,
                    is_active INTEGER NOT NULL DEFAULT 0,
                    is_pinned INTEGER NOT NULL DEFAULT 0,
                    pinned_at TEXT DEFAULT NULL,
                    permission_mode TEXT DEFAULT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_ws_user ON workspaces(user_id, is_active DESC, created_at ASC);

                CREATE TABLE IF NOT EXISTS user_settings (
                    user_id TEXT PRIMARY KEY REFERENCES users(user_id) ON DELETE CASCADE,
                    default_permission_mode TEXT NOT NULL DEFAULT 'default',
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS background_jobs (
                    job_id TEXT PRIMARY KEY,
                    chat_id TEXT NOT NULL DEFAULT '',
                    user_id TEXT NOT NULL DEFAULT '',
                    label TEXT NOT NULL,
                    command TEXT NOT NULL,
                    cwd TEXT NOT NULL,
                    log_path TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'running',
                    pid INTEGER,
                    exit_code INTEGER,
                    auto_resume INTEGER NOT NULL DEFAULT 1,
                    auto_resume_depth INTEGER NOT NULL DEFAULT 0,
                    max_auto_resume_depth INTEGER NOT NULL DEFAULT 3,
                    duration_seconds REAL NOT NULL DEFAULT 0.0,
                    started_at TEXT NOT NULL,
                    finished_at TEXT,
                    payload_json TEXT NOT NULL DEFAULT '{}',
                    updated_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_bg_jobs_chat ON background_jobs(chat_id, started_at DESC);
                CREATE INDEX IF NOT EXISTS idx_bg_jobs_user ON background_jobs(user_id, started_at DESC);
                """
            )
            # 零停机平滑迁移：为既有历史库的 workspaces / chats 表补齐新列
            ws_cols = {str(r["name"]) for r in conn.execute("PRAGMA table_info(workspaces)").fetchall()}
            if "permission_mode" not in ws_cols:
                conn.execute("ALTER TABLE workspaces ADD COLUMN permission_mode TEXT DEFAULT NULL")
            if "is_pinned" not in ws_cols:
                conn.execute("ALTER TABLE workspaces ADD COLUMN is_pinned INTEGER NOT NULL DEFAULT 0")
            if "pinned_at" not in ws_cols:
                conn.execute("ALTER TABLE workspaces ADD COLUMN pinned_at TEXT DEFAULT NULL")

            chat_cols = {str(r["name"]) for r in conn.execute("PRAGMA table_info(chats)").fetchall()}
            if "workspace_id" not in chat_cols:
                conn.execute("ALTER TABLE chats ADD COLUMN workspace_id TEXT DEFAULT NULL")
            if "workspace_root" not in chat_cols:
                conn.execute("ALTER TABLE chats ADD COLUMN workspace_root TEXT DEFAULT NULL")
            if "is_pinned" not in chat_cols:
                conn.execute("ALTER TABLE chats ADD COLUMN is_pinned INTEGER NOT NULL DEFAULT 0")
            if "pinned_at" not in chat_cols:
                conn.execute("ALTER TABLE chats ADD COLUMN pinned_at TEXT DEFAULT NULL")

            # 为既有会话无损补齐 workspace_root 物理路径快照（仅补空值，绝不改动既有值与对话内容）
            conn.execute(
                """
                UPDATE chats
                SET workspace_root = (
                    SELECT w.root_path FROM workspaces w
                    WHERE w.workspace_id = chats.workspace_id AND w.user_id = chats.user_id
                )
                WHERE (workspace_root IS NULL OR TRIM(workspace_root) = '')
                  AND workspace_id IS NOT NULL
                  AND TRIM(workspace_id) != ''
                """
            )

            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_ws_user_pinned ON workspaces(user_id, is_pinned DESC, pinned_at DESC, created_at ASC)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_chats_user_pinned ON chats(user_id, is_pinned DESC, updated_at DESC)"
            )

    # ---------------- 用户管理 ----------------

    def create_user(self, username: str, password: str) -> dict[str, Any]:
        clean = username.strip()
        if len(clean) < 2 or len(clean) > 48:
            raise ValueError("用户名长度需在 2 到 48 个字符之间。")
        if len(password) < 4:
            raise ValueError("密码长度至少为 4 个字符。")
        uid = f"usr_{uuid.uuid4().hex[:12]}"
        now = _utc_now()
        pw_hash = hash_password(password)
        try:
            with self._connect() as conn:
                conn.execute(
                    "INSERT INTO users(user_id, username, password_hash, created_at) VALUES (?, ?, ?, ?)",
                    (uid, clean, pw_hash, now),
                )
        except sqlite3.IntegrityError as exc:
            raise ValueError(f"用户名 '{clean}' 已被注册。") from exc
        return {"user_id": uid, "username": clean, "created_at": now}

    def authenticate_user(self, username: str, password: str) -> Optional[dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT user_id, username, password_hash, created_at FROM users WHERE username = ?",
                (username.strip(),),
            ).fetchone()
        if row is None or not verify_password(password, str(row["password_hash"])):
            return None
        return {
            "user_id": str(row["user_id"]),
            "username": str(row["username"]),
            "created_at": str(row["created_at"]),
        }

    def get_user(self, user_id: str) -> Optional[dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT user_id, username, created_at FROM users WHERE user_id = ?",
                (user_id,),
            ).fetchone()
        return dict(row) if row else None

    def get_or_create_default_local_user(self, default_username: str = "local") -> dict[str, Any]:
        """本机免密直连模式：优先复用已存在的首个本地账号（保留全部历史对话/模型/工作区），空库时自动创建。"""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT user_id, username, created_at FROM users ORDER BY created_at ASC LIMIT 1"
            ).fetchone()
            if row is not None:
                return dict(row)
        try:
            return self.create_user(default_username, secrets.token_hex(24))
        except ValueError:
            with self._connect() as conn:
                row = conn.execute(
                    "SELECT user_id, username, created_at FROM users ORDER BY created_at ASC LIMIT 1"
                ).fetchone()
            if row is not None:
                return dict(row)
            raise

    # ---------------- 多会话与无损 item_json 管理 ----------------

    @staticmethod
    def _chat_has_messages_conn(conn: sqlite3.Connection, chat_id: str) -> bool:
        row = conn.execute(
            """
            SELECT (
                EXISTS (SELECT 1 FROM chat_items ci WHERE ci.chat_id = c.chat_id)
                OR TRIM(COALESCE(c.history_json, '')) NOT IN ('', '[]')
            ) AS has_msg
            FROM chats c
            WHERE c.chat_id = ?
            """,
            (chat_id,),
        ).fetchone()
        return bool(row and row["has_msg"])

    def chat_has_messages(self, user_id: str, chat_id: str) -> bool:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT chat_id FROM chats WHERE user_id = ? AND chat_id = ?",
                (user_id, chat_id),
            ).fetchone()
            if row is None:
                return False
            return self._chat_has_messages_conn(conn, chat_id)

    def create_chat(
        self,
        user_id: str,
        title: str = "新科研会话",
        mode: str = "chat",
        workspace_id: Optional[str] = None,
        workspace_root: Optional[str] = None,
    ) -> dict[str, Any]:
        cid = f"chat_{uuid.uuid4().hex[:12]}"
        now = _utc_now()
        clean_ws = str(workspace_id).strip() if workspace_id and str(workspace_id).strip() else None
        clean_root = _normalize_workspace_path(workspace_root)
        with self._connect() as conn:
            if clean_ws and not clean_root:
                ws_row = conn.execute(
                    "SELECT root_path FROM workspaces WHERE user_id = ? AND workspace_id = ?",
                    (user_id, clean_ws),
                ).fetchone()
                if ws_row is not None:
                    clean_root = _normalize_workspace_path(str(ws_row["root_path"]))
            conn.execute(
                """
                INSERT INTO chats(
                    chat_id, user_id, title, mode, workspace_id, workspace_root, is_pinned, pinned_at,
                    run_state_json, history_json, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, 0, NULL, '{}', '[]', ?, ?)
                """,
                (cid, user_id, title.strip() or "新科研会话", mode, clean_ws, clean_root, now, now),
            )
        return {
            "chat_id": cid,
            "user_id": user_id,
            "title": title.strip() or "新科研会话",
            "mode": mode,
            "workspace_id": clean_ws,
            "workspace_root": clean_root,
            "has_messages": False,
            "is_pinned": False,
            "pinned_at": None,
            "created_at": now,
            "updated_at": now,
        }

    def list_chats(self, user_id: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT
                    c.chat_id,
                    c.user_id,
                    c.title,
                    c.mode,
                    c.workspace_id,
                    c.workspace_root,
                    c.is_pinned,
                    c.pinned_at,
                    c.created_at,
                    c.updated_at,
                    (
                        EXISTS (SELECT 1 FROM chat_items ci WHERE ci.chat_id = c.chat_id)
                        OR TRIM(COALESCE(c.history_json, '')) NOT IN ('', '[]')
                    ) AS has_messages
                FROM chats c
                WHERE c.user_id = ?
                ORDER BY c.is_pinned DESC, c.pinned_at DESC, c.updated_at DESC
                """,
                (user_id,),
            ).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            d = dict(r)
            d["is_pinned"] = bool(d.get("is_pinned"))
            d["has_messages"] = bool(d.get("has_messages"))
            out.append(d)
        return out

    def set_chat_pinned(self, user_id: str, chat_id: str, pinned: bool) -> Optional[dict[str, Any]]:
        now = _utc_now() if pinned else None
        with self._connect() as conn:
            row = conn.execute(
                "SELECT chat_id FROM chats WHERE user_id = ? AND chat_id = ?",
                (user_id, chat_id),
            ).fetchone()
            if row is None:
                return None
            conn.execute(
                "UPDATE chats SET is_pinned = ?, pinned_at = ? WHERE user_id = ? AND chat_id = ?",
                (1 if pinned else 0, now, user_id, chat_id),
            )
            updated = conn.execute(
                """
                SELECT chat_id, user_id, title, mode, workspace_id, workspace_root, is_pinned, pinned_at, created_at, updated_at
                FROM chats WHERE chat_id = ?
                """,
                (chat_id,),
            ).fetchone()
            has_msg = self._chat_has_messages_conn(conn, chat_id)
        if updated is None:
            return None
        d = dict(updated)
        d["is_pinned"] = bool(d.get("is_pinned"))
        d["has_messages"] = has_msg
        return d

    def set_chat_workspace(
        self,
        user_id: str,
        chat_id: str,
        workspace_id: Optional[str],
        *,
        allow_locked: bool = False,
    ) -> Optional[dict[str, Any]]:
        """更新会话归属项目目录；已有消息记录的旧对话默认严格锁死原目录，禁止迁移漂移。"""
        clean_ws = str(workspace_id).strip() if workspace_id and str(workspace_id).strip() else None
        with self._connect() as conn:
            row = conn.execute(
                "SELECT chat_id, workspace_id, workspace_root FROM chats WHERE user_id = ? AND chat_id = ?",
                (user_id, chat_id),
            ).fetchone()
            if row is None:
                return None

            cur_ws = str(row["workspace_id"]).strip() if row["workspace_id"] else None
            cur_root = _normalize_workspace_path(row["workspace_root"])
            has_msg = self._chat_has_messages_conn(conn, chat_id)

            new_root: Optional[str] = None
            if clean_ws is not None:
                ws_row = conn.execute(
                    "SELECT root_path FROM workspaces WHERE user_id = ? AND workspace_id = ?",
                    (user_id, clean_ws),
                ).fetchone()
                if ws_row is not None:
                    new_root = _normalize_workspace_path(str(ws_row["root_path"]))

            if has_msg and not allow_locked:
                if clean_ws is not None and clean_ws == cur_ws:
                    # 幂等绑定原目录：仅补齐缺失的 workspace_root
                    if not cur_root and new_root:
                        conn.execute(
                            "UPDATE chats SET workspace_root = ? WHERE user_id = ? AND chat_id = ?",
                            (new_root, user_id, chat_id),
                        )
                elif (
                    clean_ws is not None
                    and cur_ws is None
                    and cur_root
                    and new_root
                    and _workspace_path_key(cur_root) == _workspace_path_key(new_root)
                ):
                    # 卸载后重新挂载同一物理目录：允许无损恢复原 workspace_id
                    conn.execute(
                        "UPDATE chats SET workspace_id = ?, workspace_root = ? WHERE user_id = ? AND chat_id = ?",
                        (clean_ws, new_root, user_id, chat_id),
                    )
                elif cur_ws is not None or cur_root is not None:
                    raise ValueError("该对话已有消息记录，归属项目目录已锁定，不能移动到其他项目目录。")
                else:
                    conn.execute(
                        "UPDATE chats SET workspace_id = ?, workspace_root = ? WHERE user_id = ? AND chat_id = ?",
                        (clean_ws, new_root, user_id, chat_id),
                    )
            else:
                conn.execute(
                    "UPDATE chats SET workspace_id = ?, workspace_root = ? WHERE user_id = ? AND chat_id = ?",
                    (clean_ws, new_root, user_id, chat_id),
                )

            updated = conn.execute(
                """
                SELECT chat_id, user_id, title, mode, workspace_id, workspace_root, is_pinned, pinned_at, created_at, updated_at
                FROM chats WHERE chat_id = ?
                """,
                (chat_id,),
            ).fetchone()
        if updated is None:
            return None
        d = dict(updated)
        d["is_pinned"] = bool(d.get("is_pinned"))
        d["has_messages"] = has_msg
        return d

    def lock_chat_workspace(
        self,
        user_id: str,
        chat_id: str,
        *,
        workspace_id: Optional[str],
        workspace_root: Optional[str],
        allow_rebind_if_blank: bool = True,
    ) -> Optional[dict[str, Any]]:
        """在发送消息前原子对齐或锁定会话归属目录：空白新对话允许对齐目标目录，已有消息的旧对话绝不改写原归属。"""
        clean_ws = str(workspace_id).strip() if workspace_id and str(workspace_id).strip() else None
        clean_root = _normalize_workspace_path(workspace_root)
        with self._connect() as conn:
            row = conn.execute(
                "SELECT chat_id, workspace_id, workspace_root FROM chats WHERE user_id = ? AND chat_id = ?",
                (user_id, chat_id),
            ).fetchone()
            if row is None:
                return None

            cur_ws = str(row["workspace_id"]).strip() if row["workspace_id"] else None
            cur_root = _normalize_workspace_path(row["workspace_root"])
            has_msg = self._chat_has_messages_conn(conn, chat_id)

            if not has_msg and allow_rebind_if_blank:
                conn.execute(
                    "UPDATE chats SET workspace_id = ?, workspace_root = ? WHERE user_id = ? AND chat_id = ?",
                    (clean_ws, clean_root, user_id, chat_id),
                )
            else:
                next_ws = cur_ws
                next_root = cur_root
                if not next_root and clean_root:
                    next_root = clean_root
                if not next_ws and clean_ws:
                    if not cur_root or (clean_root and _workspace_path_key(cur_root) == _workspace_path_key(clean_root)):
                        next_ws = clean_ws
                if next_ws != cur_ws or next_root != cur_root:
                    conn.execute(
                        "UPDATE chats SET workspace_id = ?, workspace_root = ? WHERE user_id = ? AND chat_id = ?",
                        (next_ws, next_root, user_id, chat_id),
                    )

            updated = conn.execute(
                """
                SELECT chat_id, user_id, title, mode, workspace_id, workspace_root, is_pinned, pinned_at, created_at, updated_at
                FROM chats WHERE chat_id = ?
                """,
                (chat_id,),
            ).fetchone()
        if updated is None:
            return None
        d = dict(updated)
        d["is_pinned"] = bool(d.get("is_pinned"))
        d["has_messages"] = has_msg
        return d

    def get_chat(self, chat_id: str, user_id: str) -> Optional[dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM chats WHERE chat_id = ? AND user_id = ?",
                (chat_id, user_id),
            ).fetchone()
            if row is None:
                return None
            items = conn.execute(
                "SELECT item_id, seq, role, event_type, item_json, created_at FROM chat_items WHERE chat_id = ? ORDER BY seq ASC",
                (chat_id,),
            ).fetchall()
        parsed_items = []
        for it in items:
            try:
                payload = json.loads(str(it["item_json"]))
            except Exception:
                payload = {"raw": str(it["item_json"])}
            parsed_items.append(
                {
                    "item_id": str(it["item_id"]),
                    "seq": int(it["seq"]),
                    "role": str(it["role"]),
                    "event_type": str(it["event_type"]),
                    "payload": payload,
                    "created_at": str(it["created_at"]),
                }
            )
        parsed_history = json.loads(str(row["history_json"] or "[]"))
        return {
            "chat_id": str(row["chat_id"]),
            "user_id": str(row["user_id"]),
            "title": str(row["title"]),
            "mode": str(row["mode"]),
            "workspace_id": row["workspace_id"],
            "workspace_root": row["workspace_root"] if "workspace_root" in row.keys() else None,
            "has_messages": bool(parsed_items or parsed_history),
            "is_pinned": bool(row["is_pinned"]) if "is_pinned" in row.keys() else False,
            "pinned_at": row["pinned_at"] if "pinned_at" in row.keys() else None,
            "run_state": json.loads(str(row["run_state_json"] or "{}")),
            "history": parsed_history,
            "items": parsed_items,
            "created_at": str(row["created_at"]),
            "updated_at": str(row["updated_at"]),
        }

    def append_item(
        self,
        chat_id: str,
        *,
        role: str,
        event_type: str,
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        """无损写入单条对话/工具/阶段/校验/出图事件 JSON。"""
        iid = f"item_{uuid.uuid4().hex[:12]}"
        now = _utc_now()
        raw_json = json.dumps(payload, ensure_ascii=False)
        with self._connect() as conn:
            row = conn.execute(
                "SELECT COALESCE(MAX(seq), 0) AS max_seq FROM chat_items WHERE chat_id = ?",
                (chat_id,),
            ).fetchone()
            seq = int(row["max_seq"]) + 1 if row else 1
            conn.execute(
                """
                INSERT INTO chat_items(item_id, chat_id, seq, role, event_type, item_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (iid, chat_id, seq, role, event_type, raw_json, now),
            )
            conn.execute("UPDATE chats SET updated_at = ? WHERE chat_id = ?", (now, chat_id))
        return {"item_id": iid, "seq": seq, "role": role, "event_type": event_type, "payload": payload, "created_at": now}

    def update_chat_state(
        self,
        chat_id: str,
        *,
        title: Optional[str] = None,
        mode: Optional[str] = None,
        run_state: Optional[dict[str, Any]] = None,
        history: Optional[list[Any]] = None,
    ) -> None:
        now = _utc_now()
        with self._connect() as conn:
            if title is not None:
                conn.execute("UPDATE chats SET title = ?, updated_at = ? WHERE chat_id = ?", (title[:80], now, chat_id))
            if mode is not None:
                conn.execute("UPDATE chats SET mode = ?, updated_at = ? WHERE chat_id = ?", (mode, now, chat_id))
            if run_state is not None:
                conn.execute(
                    "UPDATE chats SET run_state_json = ?, updated_at = ? WHERE chat_id = ?",
                    (json.dumps(run_state, ensure_ascii=False), now, chat_id),
                )
            if history is not None:
                # 只保存可安全 JSON 序列化的历史列表
                safe_hist = json.loads(json.dumps(history, default=str, ensure_ascii=False))
                conn.execute(
                    "UPDATE chats SET history_json = ?, updated_at = ? WHERE chat_id = ?",
                    (json.dumps(safe_hist, ensure_ascii=False), now, chat_id),
                )

    def delete_chat(self, chat_id: str, user_id: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM chats WHERE chat_id = ? AND user_id = ?", (chat_id, user_id))
            return cur.rowcount > 0

    # ---------------- zrtagent 同款自定义模型配置 CRUD ----------------

    def list_model_configs(self, user_id: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM model_configs
                WHERE user_id = ?
                ORDER BY is_default DESC, created_at ASC
                """,
                (user_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_model_config(self, user_id: str, config_id: str) -> Optional[dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM model_configs WHERE user_id = ? AND config_id = ?",
                (user_id, config_id),
            ).fetchone()
        return dict(row) if row else None

    def get_default_model_config(self, user_id: str) -> Optional[dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM model_configs WHERE user_id = ? AND is_default = 1 LIMIT 1",
                (user_id,),
            ).fetchone()
        return dict(row) if row else None

    def create_model_config(
        self,
        user_id: str,
        *,
        name: str,
        provider: str,
        protocol: str,
        base_url: str,
        api_key: str,
        model: str,
        reasoning_effort: Optional[str],
        context_window: int,
    ) -> dict[str, Any]:
        if not api_key.strip():
            raise ValueError("新增模型配置必须填写 API Key。")
        cid = f"mdl_{uuid.uuid4().hex[:12]}"
        now = _utc_now()
        is_first = 1 if not self.list_model_configs(user_id) else 0
        with self._connect() as conn:
            if is_first:
                conn.execute("UPDATE model_configs SET is_default = 0 WHERE user_id = ?", (user_id,))
            conn.execute(
                """
                INSERT INTO model_configs(
                    config_id, user_id, name, provider, protocol, base_url,
                    api_key, model, reasoning_effort, context_window, is_default, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    cid,
                    user_id,
                    name.strip(),
                    provider.strip() or "自定义",
                    protocol,
                    base_url.strip(),
                    api_key.strip(),
                    model.strip(),
                    reasoning_effort.strip() if reasoning_effort and reasoning_effort.strip() else None,
                    int(context_window),
                    is_first,
                    now,
                ),
            )
        rec = self.get_model_config(user_id, cid)
        assert rec is not None
        return rec

    def update_model_config(
        self,
        user_id: str,
        config_id: str,
        *,
        name: str,
        provider: str,
        protocol: str,
        base_url: str,
        api_key: str,
        model: str,
        reasoning_effort: Optional[str],
        context_window: int,
    ) -> Optional[dict[str, Any]]:
        existing = self.get_model_config(user_id, config_id)
        if existing is None:
            return None
        new_key = api_key.strip() if api_key.strip() else str(existing["api_key"])
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE model_configs
                SET name = ?, provider = ?, protocol = ?, base_url = ?, api_key = ?,
                    model = ?, reasoning_effort = ?, context_window = ?
                WHERE user_id = ? AND config_id = ?
                """,
                (
                    name.strip(),
                    provider.strip() or "自定义",
                    protocol,
                    base_url.strip(),
                    new_key,
                    model.strip(),
                    reasoning_effort.strip() if reasoning_effort and reasoning_effort.strip() else None,
                    int(context_window),
                    user_id,
                    config_id,
                ),
            )
        return self.get_model_config(user_id, config_id)

    def delete_model_config(self, user_id: str, config_id: str) -> bool:
        existing = self.get_model_config(user_id, config_id)
        if existing is None:
            return False
        was_default = bool(existing["is_default"])
        with self._connect() as conn:
            conn.execute("DELETE FROM model_configs WHERE user_id = ? AND config_id = ?", (user_id, config_id))
            if was_default:
                nxt = conn.execute(
                    "SELECT config_id FROM model_configs WHERE user_id = ? ORDER BY created_at ASC LIMIT 1",
                    (user_id,),
                ).fetchone()
                if nxt:
                    conn.execute("UPDATE model_configs SET is_default = 1 WHERE config_id = ?", (nxt["config_id"],))
        return True

    def set_default_model_config(self, user_id: str, config_id: str) -> bool:
        if self.get_model_config(user_id, config_id) is None:
            return False
        with self._connect() as conn:
            conn.execute("UPDATE model_configs SET is_default = 0 WHERE user_id = ?", (user_id,))
            conn.execute(
                "UPDATE model_configs SET is_default = 1 WHERE user_id = ? AND config_id = ?",
                (user_id, config_id),
            )
        return True

    # ---------------- 全局默认与多项目工作区权限管理 ----------------

    def get_default_permission_mode(self, user_id: str) -> str:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT default_permission_mode FROM user_settings WHERE user_id = ?",
                (user_id,),
            ).fetchone()
        if row is None:
            return "default"
        val = str(row["default_permission_mode"] or "default").strip().lower()
        return val if val in ("request_review", "default", "auto", "turbo") else "default"

    def set_default_permission_mode(self, user_id: str, mode: str) -> str:
        clean = str(mode or "").strip().lower()
        if clean not in ("request_review", "default", "auto", "turbo"):
            raise ValueError(f"不支持的全局权限模式：{mode!r}")
        now = _utc_now()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO user_settings(user_id, default_permission_mode, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(user_id) DO UPDATE SET
                    default_permission_mode = excluded.default_permission_mode,
                    updated_at = excluded.updated_at
                """,
                (user_id, clean, now),
            )
        return clean

    def _enrich_workspace_row(self, row_dict: dict[str, Any], default_mode: str) -> dict[str, Any]:
        raw = row_dict.get("permission_mode")
        clean_override = str(raw).strip().lower() if raw is not None and str(raw).strip() else None
        if clean_override not in ("request_review", "default", "auto", "turbo"):
            clean_override = None
        enriched = dict(row_dict)
        enriched["is_active"] = bool(enriched.get("is_active"))
        enriched["is_pinned"] = bool(enriched.get("is_pinned"))
        enriched["pinned_at"] = enriched.get("pinned_at") or None
        enriched["permission_mode"] = clean_override
        enriched["effective_permission_mode"] = clean_override or default_mode
        enriched["permission_source"] = "workspace" if clean_override is not None else "settings"
        enriched["default_permission_mode"] = default_mode
        return enriched

    def list_workspaces(self, user_id: str) -> list[dict[str, Any]]:
        """列出用户全部项目目录：仅按置顶与创建时间固定排序，切换激活项目时绝不跳动。"""
        default_mode = self.get_default_permission_mode(user_id)
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM workspaces WHERE user_id = ? ORDER BY is_pinned DESC, pinned_at DESC, created_at ASC, workspace_id ASC",
                (user_id,),
            ).fetchall()
        return [self._enrich_workspace_row(dict(r), default_mode) for r in rows]

    def get_workspace(self, user_id: str, workspace_id: str) -> Optional[dict[str, Any]]:
        default_mode = self.get_default_permission_mode(user_id)
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM workspaces WHERE user_id = ? AND workspace_id = ?",
                (user_id, workspace_id),
            ).fetchone()
        return self._enrich_workspace_row(dict(row), default_mode) if row else None

    def find_workspace_by_root(self, user_id: str, root_path: str) -> Optional[dict[str, Any]]:
        """按规范化物理目录路径反查已挂载的工作区（Windows 大小写不敏感）。"""
        target_key = _workspace_path_key(root_path)
        if not target_key:
            return None
        default_mode = self.get_default_permission_mode(user_id)
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM workspaces WHERE user_id = ? ORDER BY created_at ASC, workspace_id ASC",
                (user_id,),
            ).fetchall()
        for r in rows:
            if _workspace_path_key(str(r["root_path"])) == target_key:
                return self._enrich_workspace_row(dict(r), default_mode)
        return None

    def set_workspace_pinned(
        self,
        user_id: str,
        workspace_id: str,
        pinned: bool,
    ) -> Optional[dict[str, Any]]:
        default_mode = self.get_default_permission_mode(user_id)
        now = _utc_now() if pinned else None
        with self._connect() as conn:
            row = conn.execute(
                "SELECT workspace_id FROM workspaces WHERE user_id = ? AND workspace_id = ?",
                (user_id, workspace_id),
            ).fetchone()
            if row is None:
                return None
            conn.execute(
                "UPDATE workspaces SET is_pinned = ?, pinned_at = ? WHERE user_id = ? AND workspace_id = ?",
                (1 if pinned else 0, now, user_id, workspace_id),
            )
            updated = conn.execute(
                "SELECT * FROM workspaces WHERE workspace_id = ?",
                (workspace_id,),
            ).fetchone()
        return self._enrich_workspace_row(dict(updated), default_mode) if updated else None

    def get_active_workspace(self, user_id: str) -> Optional[dict[str, Any]]:
        default_mode = self.get_default_permission_mode(user_id)
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM workspaces WHERE user_id = ? AND is_active = 1 LIMIT 1",
                (user_id,),
            ).fetchone()
        return self._enrich_workspace_row(dict(row), default_mode) if row else None

    def set_workspace_permission_mode(
        self,
        user_id: str,
        workspace_id: str,
        mode: Optional[str],
    ) -> Optional[dict[str, Any]]:
        clean: Optional[str] = None
        if mode is not None and str(mode).strip() != "":
            cand = str(mode).strip().lower()
            if cand not in ("request_review", "default", "auto", "turbo"):
                raise ValueError(f"不支持的项目权限模式：{mode!r}")
            clean = cand
        default_mode = self.get_default_permission_mode(user_id)
        with self._connect() as conn:
            row = conn.execute(
                "SELECT workspace_id FROM workspaces WHERE user_id = ? AND workspace_id = ?",
                (user_id, workspace_id),
            ).fetchone()
            if row is None:
                return None
            conn.execute(
                "UPDATE workspaces SET permission_mode = ? WHERE user_id = ? AND workspace_id = ?",
                (clean, user_id, workspace_id),
            )
            updated = conn.execute(
                "SELECT * FROM workspaces WHERE workspace_id = ?",
                (workspace_id,),
            ).fetchone()
        return self._enrich_workspace_row(dict(updated), default_mode) if updated else None

    def register_workspace(self, user_id: str, *, name: str, root_path: str, activate: bool = True) -> dict[str, Any]:
        resolved = str(Path(root_path).resolve())
        target_key = _workspace_path_key(resolved)
        default_mode = self.get_default_permission_mode(user_id)
        with self._connect() as conn:
            all_ws = conn.execute(
                "SELECT * FROM workspaces WHERE user_id = ?",
                (user_id,),
            ).fetchall()
            dup = next((r for r in all_ws if _workspace_path_key(str(r["root_path"])) == target_key), None)
            if dup is not None:
                wid = str(dup["workspace_id"])
                if activate:
                    conn.execute("UPDATE workspaces SET is_active = 0 WHERE user_id = ?", (user_id,))
                    conn.execute("UPDATE workspaces SET is_active = 1 WHERE workspace_id = ?", (wid,))
                self._relink_detached_chats_conn(conn, user_id, wid, resolved)
                dup = conn.execute("SELECT * FROM workspaces WHERE workspace_id = ?", (wid,)).fetchone()
                return self._enrich_workspace_row(dict(dup), default_mode)  # type: ignore[arg-type]

            wid = f"ws_{uuid.uuid4().hex[:12]}"
            now = _utc_now()
            if activate:
                conn.execute("UPDATE workspaces SET is_active = 0 WHERE user_id = ?", (user_id,))
            conn.execute(
                """
                INSERT INTO workspaces(workspace_id, user_id, name, root_path, is_active, permission_mode, created_at)
                VALUES (?, ?, ?, ?, ?, NULL, ?)
                """,
                (wid, user_id, name.strip() or Path(resolved).name, resolved, 1 if activate else 0, now),
            )
            self._relink_detached_chats_conn(conn, user_id, wid, resolved)
            row = conn.execute("SELECT * FROM workspaces WHERE workspace_id = ?", (wid,)).fetchone()
        assert row is not None
        return self._enrich_workspace_row(dict(row), default_mode)

    @staticmethod
    def _relink_detached_chats_conn(
        conn: sqlite3.Connection,
        user_id: str,
        workspace_id: str,
        resolved_root: str,
    ) -> None:
        """重新挂载曾卸载的项目目录时，将锁死该物理路径的历史会话自动恢复归属。"""
        target_key = _workspace_path_key(resolved_root)
        if not target_key:
            return
        orphan_rows = conn.execute(
            """
            SELECT chat_id, workspace_root FROM chats
            WHERE user_id = ? AND (workspace_id IS NULL OR TRIM(workspace_id) = '')
              AND workspace_root IS NOT NULL AND TRIM(workspace_root) != ''
            """,
            (user_id,),
        ).fetchall()
        matched_ids = [
            str(r["chat_id"])
            for r in orphan_rows
            if _workspace_path_key(str(r["workspace_root"])) == target_key
        ]
        if matched_ids:
            conn.executemany(
                "UPDATE chats SET workspace_id = ?, workspace_root = ? WHERE user_id = ? AND chat_id = ?",
                [(workspace_id, resolved_root, user_id, cid) for cid in matched_ids],
            )

    def activate_workspace(self, user_id: str, workspace_id: str) -> Optional[dict[str, Any]]:
        default_mode = self.get_default_permission_mode(user_id)
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM workspaces WHERE user_id = ? AND workspace_id = ?",
                (user_id, workspace_id),
            ).fetchone()
            if row is None:
                return None
            conn.execute("UPDATE workspaces SET is_active = 0 WHERE user_id = ?", (user_id,))
            conn.execute("UPDATE workspaces SET is_active = 1 WHERE workspace_id = ?", (workspace_id,))
            updated = conn.execute("SELECT * FROM workspaces WHERE workspace_id = ?", (workspace_id,)).fetchone()
        return self._enrich_workspace_row(dict(updated), default_mode) if updated else None

    def detach_workspace(self, user_id: str, workspace_id: str) -> bool:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT is_active FROM workspaces WHERE user_id = ? AND workspace_id = ?",
                (user_id, workspace_id),
            ).fetchone()
            if row is None:
                return False
            was_active = bool(row["is_active"])
            conn.execute(
                "UPDATE chats SET workspace_id = NULL WHERE user_id = ? AND workspace_id = ?",
                (user_id, workspace_id),
            )
            conn.execute("DELETE FROM workspaces WHERE user_id = ? AND workspace_id = ?", (user_id, workspace_id))
            if was_active:
                nxt = conn.execute(
                    "SELECT workspace_id FROM workspaces WHERE user_id = ? ORDER BY is_pinned DESC, pinned_at DESC, created_at ASC LIMIT 1",
                    (user_id,),
                ).fetchone()
                if nxt:
                    conn.execute("UPDATE workspaces SET is_active = 1 WHERE workspace_id = ?", (nxt["workspace_id"],))
        return True

    # ---------------- 后台长任务持久化（PyTorch 训练 / 长时间仿真） ----------------

    def upsert_background_job(self, record: dict[str, Any]) -> None:
        now = _utc_now()
        payload_str = json.dumps(record, ensure_ascii=False, default=str)
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO background_jobs (
                    job_id, chat_id, user_id, label, command, cwd, log_path,
                    status, pid, exit_code, auto_resume, auto_resume_depth,
                    max_auto_resume_depth, duration_seconds, started_at,
                    finished_at, payload_json, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(job_id) DO UPDATE SET
                    status = excluded.status,
                    pid = excluded.pid,
                    exit_code = excluded.exit_code,
                    duration_seconds = excluded.duration_seconds,
                    finished_at = excluded.finished_at,
                    payload_json = excluded.payload_json,
                    updated_at = excluded.updated_at
                """,
                (
                    str(record.get("job_id") or ""),
                    str(record.get("chat_id") or ""),
                    str(record.get("user_id") or ""),
                    str(record.get("label") or ""),
                    str(record.get("command") or ""),
                    str(record.get("cwd") or ""),
                    str(record.get("log_path") or ""),
                    str(record.get("status") or "running"),
                    record.get("pid"),
                    record.get("exit_code"),
                    1 if record.get("auto_resume", True) else 0,
                    int(record.get("auto_resume_depth") or 0),
                    int(record.get("max_auto_resume_depth") or 3),
                    float(record.get("duration_seconds") or 0.0),
                    str(record.get("started_at") or now),
                    record.get("finished_at"),
                    payload_str,
                    now,
                ),
            )

    def list_background_jobs(
        self,
        *,
        user_id: Optional[str] = None,
        chat_id: Optional[str] = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if user_id is not None:
            clauses.append("user_id = ?")
            params.append(user_id)
        if chat_id is not None:
            clauses.append("chat_id = ?")
            params.append(chat_id)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(max(1, int(limit)))
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT payload_json FROM background_jobs {where} ORDER BY started_at DESC LIMIT ?",
                params,
            ).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            try:
                out.append(json.loads(r["payload_json"]))
            except Exception:
                continue
        return out

    def get_background_job(self, job_id: str) -> Optional[dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT payload_json FROM background_jobs WHERE job_id = ?",
                (job_id,),
            ).fetchone()
        if row is None:
            return None
        try:
            return json.loads(row["payload_json"])
        except Exception:
            return None
