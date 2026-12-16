"""多项目工作区管理与文件树侧边栏路由（插入已有目录 / 新建项目目录 / 浏览、预览与编辑文件）。"""

from __future__ import annotations

import asyncio
import mimetypes
import os
import shutil
import string
import subprocess
import sys
import uuid
from pathlib import Path
from typing import Any, Literal, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from app.routers.auth import get_current_user
from dynopt.hitl import PERMISSION_MODE_CATALOG, normalize_permission_mode

router = APIRouter(prefix="/api/workspace", tags=["workspace"])

SKIP_DIR_NAMES = {".git", "__pycache__", "node_modules", ".pytest_cache", ".mypy_cache", ".ruff_cache", ".venv"}
SKIP_BROWSE_SYSTEM_DIRS = {"$recycle.bin", "system volume information", "recovery", "config.msi", "msocache"}
MAX_PREVIEW_BYTES = 512 * 1024  # 512 KB 文本预览/编辑上限


class AttachWorkspaceBody(BaseModel):
    root_path: str = Field(default="", max_length=600)
    name: str = Field(default="", max_length=100)


class CreateWorkspaceBody(BaseModel):
    parent_dir: str = Field(default="", max_length=600)
    folder_name: str = Field(default="", max_length=160)
    init_readme: bool = True


_WIN_ILLEGAL_FOLDER_CHARS = set('<>:"|?*')
_PROTECTED_SENSITIVE_NAMES = {".env", ".env.local", ".env.production", "id_rsa", "id_ed25519"}


class DeleteEntriesBody(BaseModel):
    rel_paths: list[str] = Field(min_length=1, max_length=200)


class RenameEntryBody(BaseModel):
    rel_path: str = Field(min_length=1, max_length=500)
    new_name: str = Field(min_length=1, max_length=200)


class CopyMoveEntriesBody(BaseModel):
    src_paths: list[str] = Field(min_length=1, max_length=200)
    dest_dir: str = Field(default="", max_length=500)
    mode: Literal["copy", "cut"] = "copy"


class RevealEntryBody(BaseModel):
    rel_path: str = Field(default="", max_length=500)


def _strip_quotes(raw: str) -> str:
    s = (raw or "").strip()
    if len(s) >= 2 and s[0] == s[-1] and s[0] in ('"', "'"):
        s = s[1:-1].strip()
    return s


class SaveFileBody(BaseModel):
    rel_path: str = Field(min_length=1, max_length=400)
    content: str = Field(default="")
    is_dir: bool = False


class NativePickBody(BaseModel):
    initial_dir: str = Field(default="", max_length=500)
    title: str = Field(default="选择本机文件夹", max_length=120)


class DefaultPermissionBody(BaseModel):
    permission_mode: str = Field(min_length=1, max_length=32)


class WorkspacePermissionBody(BaseModel):
    permission_mode: Optional[str] = Field(
        default=None,
        max_length=32,
        description="本项目权限档位（request_review/default/auto/turbo）；传 null 或空串表示恢复继承全局默认设置",
    )


class PinWorkspaceBody(BaseModel):
    pinned: bool = True


def _list_host_drives() -> list[str]:
    if os.name == "nt":
        drives: list[str] = []
        for ch in string.ascii_uppercase:
            root = f"{ch}:\\"
            if os.path.exists(root):
                drives.append(root)
        return drives
    return ["/"]


def _build_host_shortcuts(active_root: Path) -> list[dict[str, str]]:
    cands: list[tuple[str, Path]] = [
        ("当前工作区", active_root),
        ("工作区上级", active_root.parent),
        ("用户目录", Path.home()),
        ("桌面", Path.home() / "Desktop"),
        ("文档", Path.home() / "Documents"),
    ]
    seen: set[str] = set()
    out: list[dict[str, str]] = []
    for label, p in cands:
        try:
            rp = p.expanduser().resolve()
            key = str(rp).lower()
            if rp.is_dir() and key not in seen:
                seen.add(key)
                out.append({"label": label, "path": str(rp)})
        except OSError:
            continue
    return out


def _open_native_folder_dialog(initial_dir: str, title: str) -> tuple[bool, str, str]:
    """尝试调起本机系统文件夹选择弹窗（Windows/桌面环境可用，无图形界面时优雅降级）。"""
    try:
        import tkinter as tk
        from tkinter import filedialog
    except Exception as exc:
        return False, "", f"当前 Python 环境不可用系统弹窗：{exc}"

    try:
        root = tk.Tk()
        root.withdraw()
        try:
            root.attributes("-topmost", True)
            root.lift()
        except Exception:
            pass
        init = initial_dir if (initial_dir and Path(initial_dir).is_dir()) else str(Path.home())
        chosen = filedialog.askdirectory(initialdir=init, title=title, mustexist=True)
        root.destroy()
        return True, str(Path(chosen).resolve()) if chosen else "", ""
    except Exception as exc:
        return False, "", f"系统弹窗未能打开：{exc}"


def ensure_active_workspace_for_app(app: Any, user_id: str) -> dict[str, Any]:
    """无需 HTTP Request 对象，直接基于 FastAPI app.state 确保当前用户有生效项目目录（供后台自动唤醒续跑复用）。"""
    db = app.state.db
    active = db.get_active_workspace(user_id)
    if active is not None and Path(active["root_path"]).is_dir():
        return active
    default_root = app.state.web_settings.resolved_default_workspace
    default_root.mkdir(parents=True, exist_ok=True)
    return db.register_workspace(
        user_id,
        name=default_root.name,
        root_path=str(default_root),
        activate=True,
    )


def ensure_active_workspace(request: Request, user_id: str) -> dict[str, Any]:
    """确保当前用户至少有一个生效的项目目录；首次进入自动绑定默认工程目录。"""
    return ensure_active_workspace_for_app(request.app, user_id)


def _resolve_in_workspace(root: Path, rel_path: str) -> Path:
    """严格 Path-Jail：禁止通过 `..` 或绝对路径越出当前激活的项目根目录。"""
    root_res = root.resolve()
    clean_rel = (rel_path or "").strip().lstrip("/\\")
    if not clean_rel or clean_rel == ".":
        return root_res
    cand = (root_res / clean_rel).resolve()
    try:
        cand.relative_to(root_res)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="禁止读写当前项目根目录之外的路径。",
        ) from exc
    return cand


@router.get("/list")
def list_workspaces(
    request: Request,
    user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    active = ensure_active_workspace(request, user["user_id"])
    db = request.app.state.db
    all_ws = db.list_workspaces(user["user_id"])
    default_mode = db.get_default_permission_mode(user["user_id"])
    return {
        "status": "ok",
        "active": active,
        "workspaces": all_ws,
        "default_permission_mode": default_mode,
        "permission_modes": PERMISSION_MODE_CATALOG,
    }


@router.get("/permissions")
def get_workspace_permissions(
    request: Request,
    user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    """查询全局默认权限与当前激活项目的本地权限生效状态。"""
    active = ensure_active_workspace(request, user["user_id"])
    default_mode = request.app.state.db.get_default_permission_mode(user["user_id"])
    return {
        "status": "ok",
        "default_permission_mode": default_mode,
        "active_workspace_id": active["workspace_id"],
        "active_workspace_name": active["name"],
        "workspace_permission_mode": active.get("permission_mode"),
        "effective_permission_mode": active.get("effective_permission_mode", default_mode),
        "permission_source": active.get("permission_source", "settings"),
        "modes": PERMISSION_MODE_CATALOG,
    }


@router.put("/permissions/default")
def update_default_permission(
    body: DefaultPermissionBody,
    request: Request,
    user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    """设置当前用户的全局默认项目权限（From settings）。"""
    try:
        mode = normalize_permission_mode(body.permission_mode, allow_none=False)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    assert mode is not None
    db = request.app.state.db
    db.set_default_permission_mode(user["user_id"], mode)
    active = ensure_active_workspace(request, user["user_id"])
    all_ws = db.list_workspaces(user["user_id"])
    return {
        "status": "ok",
        "default_permission_mode": mode,
        "active": active,
        "workspaces": all_ws,
    }


@router.put("/{workspace_id}/permission")
def update_workspace_permission(
    workspace_id: str,
    body: WorkspacePermissionBody,
    request: Request,
    user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    """为单个项目工作区设置本地权限覆盖（传 null 恢复继承全局默认 From settings）。"""
    try:
        mode = normalize_permission_mode(body.permission_mode, allow_none=True)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    db = request.app.state.db
    ws = db.set_workspace_permission_mode(user["user_id"], workspace_id, mode)
    if ws is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="工作区不存在。")
    default_mode = db.get_default_permission_mode(user["user_id"])
    return {
        "status": "ok",
        "workspace": ws,
        "default_permission_mode": default_mode,
        "workspaces": db.list_workspaces(user["user_id"]),
    }


@router.get("/browse")
def browse_host_directories(
    request: Request,
    path: str = Query(default="", description="要浏览的本机目录路径；留空则返回本机磁盘驱动器列表"),
    user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    """只读浏览本机目录结构，供新建项目与插入已有目录时可视化逐级点选。"""
    active = ensure_active_workspace(request, user["user_id"])
    active_root = Path(active["root_path"]).resolve()
    drives = _list_host_drives()
    shortcuts = _build_host_shortcuts(active_root)

    raw = _strip_quotes(path)
    if not raw:
        return {
            "status": "ok",
            "current_path": "",
            "parent_path": "",
            "drives": drives,
            "shortcuts": shortcuts,
            "dirs": [{"name": d, "path": d, "is_drive": True} for d in drives],
        }

    try:
        target = Path(raw).expanduser().resolve()
    except OSError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=f"无效路径：{exc}") from exc

    if not target.is_dir():
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=f"目录不存在：{target}")

    parent_path = "" if target.parent == target else str(target.parent)
    dirs: list[dict[str, Any]] = []
    try:
        children = list(target.iterdir())
    except OSError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=f"无权读取该目录：{exc}") from exc

    for ch in sorted(children, key=lambda item: item.name.lower()):
        if ch.name.lower() in SKIP_BROWSE_SYSTEM_DIRS:
            continue
        try:
            if not ch.is_dir():
                continue
        except OSError:
            continue
        dirs.append({"name": ch.name, "path": str(ch), "is_drive": False})
        if len(dirs) >= 400:
            break

    return {
        "status": "ok",
        "current_path": str(target),
        "parent_path": parent_path,
        "drives": drives,
        "shortcuts": shortcuts,
        "dirs": dirs,
    }


@router.post("/pick-native")
async def pick_native_directory(
    body: NativePickBody,
    request: Request,
    user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    """在本地桌面环境下调起系统原生文件夹选择框（不可用时返回降级提示，不影响内置目录浏览器）。"""
    active = ensure_active_workspace(request, user["user_id"])
    init_dir = body.initial_dir.strip() or str(Path(active["root_path"]).resolve().parent)
    available, chosen, err = await asyncio.to_thread(_open_native_folder_dialog, init_dir, body.title)
    return {
        "status": "ok",
        "available": available,
        "cancelled": available and not chosen,
        "path": chosen,
        "detail": err,
    }


@router.post("/attach")
def attach_workspace(
    body: AttachWorkspaceBody,
    request: Request,
    user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    """插入（挂载）本机任意已有项目目录并切换为当前活动工作区。"""
    clean_root = _strip_quotes(body.root_path)
    if not clean_root:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="请先选择或输入本机项目文件夹路径。")
    try:
        p = Path(clean_root).expanduser().resolve()
    except OSError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=f"目录路径无效：{exc}") from exc
    if not p.is_dir():
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=f"目录不存在：{p}")
    ws = request.app.state.db.register_workspace(
        user["user_id"],
        name=body.name.strip() or p.name,
        root_path=str(p),
        activate=True,
    )
    # 同步刷新该用户的终端工作目录
    term_cwds = getattr(request.app.state, "terminal_cwds", None)
    if isinstance(term_cwds, dict):
        term_cwds[user["user_id"]] = str(p)
    return {"status": "ok", "workspace": ws}


@router.post("/create")
def create_workspace(
    body: CreateWorkspaceBody,
    request: Request,
    user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    """在指定父目录（留空则默认当前工作区父目录）新建项目文件夹并自动挂载激活。"""
    safe_folder = _strip_quotes(body.folder_name).replace("\\", "/").strip("/")
    if not safe_folder:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="请输入新项目文件夹名称（例如 mfg_experiment_02）。",
        )
    if (
        ".." in safe_folder
        or "/" in safe_folder
        or safe_folder in (".", "..")
        or any(ch in _WIN_ILLEGAL_FOLDER_CHARS for ch in safe_folder)
    ):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="项目文件夹名称不能包含路径分隔符或非法字符（<>:\"|?*）。",
        )

    clean_parent = _strip_quotes(body.parent_dir)
    try:
        if clean_parent:
            parent = Path(clean_parent).expanduser().resolve()
        else:
            active = ensure_active_workspace(request, user["user_id"])
            parent = Path(active["root_path"]).resolve().parent
    except OSError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=f"目标父目录路径无效：{exc}") from exc

    if not parent.is_dir():
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=f"父目录不存在：{parent}")

    try:
        new_dir = (parent / safe_folder).resolve()
        new_dir.mkdir(parents=True, exist_ok=True)
        if body.init_readme and not (new_dir / "README.md").exists():
            (new_dir / "README.md").write_text(
                f"# {safe_folder}\n\nCreated in DynOpt-Master Scientific Workbench.\n",
                encoding="utf-8",
            )
    except OSError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=f"创建项目目录失败：{exc}") from exc

    ws = request.app.state.db.register_workspace(
        user["user_id"],
        name=safe_folder,
        root_path=str(new_dir),
        activate=True,
    )
    term_cwds = getattr(request.app.state, "terminal_cwds", None)
    if isinstance(term_cwds, dict):
        term_cwds[user["user_id"]] = str(new_dir)
    return {"status": "ok", "workspace": ws}


@router.post("/{workspace_id}/activate")
def activate_workspace(
    workspace_id: str,
    request: Request,
    user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    ws = request.app.state.db.activate_workspace(user["user_id"], workspace_id)
    if ws is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="工作区不存在。")
    term_cwds = getattr(request.app.state, "terminal_cwds", None)
    if isinstance(term_cwds, dict):
        term_cwds[user["user_id"]] = str(ws["root_path"])
    return {"status": "ok", "workspace": ws}


@router.put("/{workspace_id}/pin")
def pin_workspace(
    workspace_id: str,
    body: PinWorkspaceBody,
    request: Request,
    user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    """置顶或取消置顶指定项目目录，排序状态持久化至 SQLite。"""
    db = request.app.state.db
    ws = db.set_workspace_pinned(user["user_id"], workspace_id, body.pinned)
    if ws is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="工作区不存在。")
    return {
        "status": "ok",
        "workspace": ws,
        "workspaces": db.list_workspaces(user["user_id"]),
    }


@router.delete("/{workspace_id}")
def detach_workspace(
    workspace_id: str,
    request: Request,
    user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    """仅从侧边工作区列表移除挂载记录，绝不删除磁盘上的实际项目文件。"""
    ok = request.app.state.db.detach_workspace(user["user_id"], workspace_id)
    if not ok:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="工作区不存在。")
    return {"status": "ok", "detached": workspace_id}


@router.get("/tree")
def get_workspace_tree(
    request: Request,
    rel_path: str = Query(default="", description="相对当前活动项目根目录的子目录路径"),
    user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    active = ensure_active_workspace(request, user["user_id"])
    root = Path(active["root_path"]).resolve()
    target = _resolve_in_workspace(root, rel_path)
    if not target.is_dir():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="目标目录不存在。")

    entries: list[dict[str, Any]] = []
    try:
        children = list(target.iterdir())
    except OSError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=f"无法读取目录：{exc}") from exc

    children.sort(key=lambda p: (not p.is_dir(), p.name.lower()))
    for ch in children:
        if ch.is_dir() and ch.name in SKIP_DIR_NAMES:
            continue
        rel = ch.relative_to(root).as_posix()
        size = 0
        if ch.is_file():
            try:
                size = ch.stat().st_size
            except OSError:
                size = 0
        entries.append(
            {
                "name": ch.name,
                "rel_path": rel,
                "abs_path": str(ch.resolve()),
                "is_dir": ch.is_dir(),
                "size": size,
            }
        )

    return {
        "status": "ok",
        "workspace": active,
        "rel_path": target.relative_to(root).as_posix() if target != root else "",
        "abs_path": str(target.resolve()),
        "entries": entries[:300],
    }


@router.get("/file")
def read_workspace_file(
    request: Request,
    rel_path: str = Query(..., description="相对项目根目录的文件路径"),
    user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    active = ensure_active_workspace(request, user["user_id"])
    root = Path(active["root_path"]).resolve()
    target = _resolve_in_workspace(root, rel_path)
    if not target.is_file():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="文件不存在。")

    size = target.stat().st_size
    if size > MAX_PREVIEW_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"文件大小 {size} 字节超过在线文本编辑器上限（512 KB）。",
        )
    raw = target.read_bytes()
    if b"\x00" in raw[:4096]:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="该文件为二进制文件，暂不支持文本编辑。")

    return {
        "status": "ok",
        "rel_path": target.relative_to(root).as_posix(),
        "name": target.name,
        "size": size,
        "content": raw.decode("utf-8", errors="replace"),
    }


@router.post("/file")
def save_workspace_file(
    body: SaveFileBody,
    request: Request,
    user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    """在当前活动项目目录内新建文件夹或保存文本/代码文件（受严格 Path-Jail 保护）。"""
    active = ensure_active_workspace(request, user["user_id"])
    root = Path(active["root_path"]).resolve()
    target = _resolve_in_workspace(root, body.rel_path)

    if body.is_dir:
        target.mkdir(parents=True, exist_ok=True)
        return {"status": "ok", "rel_path": target.relative_to(root).as_posix(), "is_dir": True}

    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(body.content, encoding="utf-8")
    return {
        "status": "ok",
        "rel_path": target.relative_to(root).as_posix(),
        "size": target.stat().st_size,
        "is_dir": False,
    }


def _assert_safe_workspace_entry(root: Path, target: Path, *, allow_root: bool = False) -> None:
    """阻止越权修改/删除工作区根目录、.git 元数据及敏感密钥文件。"""
    root_res = root.resolve()
    target_res = target.resolve()
    if not allow_root and target_res == root_res:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="禁止对项目根目录执行此操作。")
    rel_parts = target_res.relative_to(root_res).parts if target_res != root_res else ()
    if any(p.lower() == ".git" for p in rel_parts):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="安全拦截：禁止操作 .git 版本库内部文件。")
    lower_name = target_res.name.lower()
    if lower_name in _PROTECTED_SENSITIVE_NAMES or (lower_name.startswith(".env.") and lower_name != ".env.example"):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=f"安全拦截：禁止操作敏感凭证文件 `{target_res.name}`。")


def _validate_entry_name(raw_name: str) -> str:
    clean = (raw_name or "").strip()
    if not clean or clean in (".", ".."):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="名称不能为空或为保留目录名。")
    if "/" in clean or "\\" in clean or any(ch in _WIN_ILLEGAL_FOLDER_CHARS for ch in clean):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail='名称不能包含路径分隔符或非法字符（<>:"|?*）。')
    return clean


def _next_non_conflicting_path(dest_dir: Path, name: str, is_dir: bool) -> Path:
    """复制/创建副本时若目标同名已存在，自动追加 _copy、_copy_2 ... 避免静默覆盖。"""
    cand = dest_dir / name
    if not cand.exists():
        return cand
    if is_dir:
        stem, suffix = name, ""
    else:
        p = Path(name)
        stem, suffix = p.stem, p.suffix
    idx = 1
    while True:
        tag = "_copy" if idx == 1 else f"_copy_{idx}"
        trial = dest_dir / f"{stem}{tag}{suffix}"
        if not trial.exists():
            return trial
        idx += 1


@router.post("/entry/delete")
def delete_workspace_entries(
    body: DeleteEntriesBody,
    request: Request,
    user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    """在当前活动项目内删除单个或批量选中的文件/文件夹（严格 Path-Jail 与敏感文件保护）。"""
    active = ensure_active_workspace(request, user["user_id"])
    root = Path(active["root_path"]).resolve()
    deleted: list[str] = []

    # 先完整校验全部目标，再执行删除
    targets: list[Path] = []
    seen_lower: set[str] = set()
    for raw_rel in body.rel_paths:
        target = _resolve_in_workspace(root, raw_rel)
        _assert_safe_workspace_entry(root, target, allow_root=False)
        key = str(target).lower()
        if key in seen_lower:
            continue
        seen_lower.add(key)
        if not target.exists():
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"目标不存在：{raw_rel}")
        targets.append(target)

    for target in targets:
        if not target.exists():
            continue
        rel = target.relative_to(root).as_posix()
        try:
            if target.is_dir():
                shutil.rmtree(target)
            else:
                target.unlink()
            deleted.append(rel)
        except OSError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=f"删除 `{rel}` 失败：{exc}") from exc

    return {"status": "ok", "deleted": deleted}


@router.post("/entry/rename")
def rename_workspace_entry(
    body: RenameEntryBody,
    request: Request,
    user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    """在当前活动项目内重命名单个文件或文件夹（支持 Windows 仅改大小写重命名）。"""
    active = ensure_active_workspace(request, user["user_id"])
    root = Path(active["root_path"]).resolve()
    src = _resolve_in_workspace(root, body.rel_path)
    _assert_safe_workspace_entry(root, src, allow_root=False)
    if not src.exists():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="目标文件或目录不存在。")

    new_name = _validate_entry_name(body.new_name)
    # 仅解析父目录，避免 Windows NTFS 上 Path.resolve() 把仅改大小写的新文件名还原成磁盘旧大小写
    dst = src.parent.resolve() / new_name
    try:
        dst.relative_to(root)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="禁止重命名到当前项目目录之外。") from exc
    _assert_safe_workspace_entry(root, dst, allow_root=False)

    old_rel = src.relative_to(root).as_posix()
    if src.name == new_name:
        return {
            "status": "ok",
            "old_rel_path": old_rel,
            "new_rel_path": old_rel,
            "name": dst.name,
            "abs_path": str(dst),
        }

    same_case_insensitive = str(src).lower() == str(dst).lower()
    if dst.exists() and not same_case_insensitive:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=f"同名文件或目录 `{new_name}` 已存在。")

    try:
        if same_case_insensitive:
            tmp_hop = src.parent / f".dynopt_ren_{uuid.uuid4().hex[:8]}"
            src.rename(tmp_hop)
            tmp_hop.rename(dst)
        else:
            src.rename(dst)
    except OSError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=f"重命名失败：{exc}") from exc

    return {
        "status": "ok",
        "old_rel_path": old_rel,
        "new_rel_path": dst.relative_to(root).as_posix(),
        "name": dst.name,
        "abs_path": str(dst),
    }


@router.post("/entry/copy")
def copy_or_move_workspace_entries(
    body: CopyMoveEntriesBody,
    request: Request,
    user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    """在当前活动项目内执行文件/文件夹的复制（copy）或剪切移动（cut）粘贴操作。"""
    active = ensure_active_workspace(request, user["user_id"])
    root = Path(active["root_path"]).resolve()
    dest_dir = _resolve_in_workspace(root, body.dest_dir)
    _assert_safe_workspace_entry(root, dest_dir, allow_root=True)
    if not dest_dir.is_dir():
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="目标粘贴路径不是有效目录。")

    results: list[dict[str, Any]] = []
    seen_lower: set[str] = set()
    for raw_src in body.src_paths:
        src = _resolve_in_workspace(root, raw_src)
        _assert_safe_workspace_entry(root, src, allow_root=False)
        key = str(src).lower()
        if key in seen_lower:
            continue
        seen_lower.add(key)
        if not src.exists():
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"源文件或目录不存在：{raw_src}")

        is_dir = src.is_dir()
        if is_dir:
            try:
                dest_dir.relative_to(src)
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"不能将文件夹 `{src.name}` 复制或移动到其自身子目录中。",
                )
            except ValueError:
                pass

        src_rel = src.relative_to(root).as_posix()
        if body.mode == "copy":
            dst = _next_non_conflicting_path(dest_dir, src.name, is_dir)
            _assert_safe_workspace_entry(root, dst, allow_root=False)
            try:
                if is_dir:
                    shutil.copytree(src, dst)
                else:
                    shutil.copy2(src, dst)
            except OSError as exc:
                raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=f"复制 `{src.name}` 失败：{exc}") from exc
        else:
            dst = (dest_dir / src.name).resolve()
            _assert_safe_workspace_entry(root, dst, allow_root=False)
            if str(dst).lower() == str(src).lower():
                results.append(
                    {
                        "src_rel_path": src_rel,
                        "dest_rel_path": src_rel,
                        "name": src.name,
                        "abs_path": str(src),
                        "is_dir": is_dir,
                    }
                )
                continue
            if dst.exists():
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail=f"目标目录已存在同名项 `{src.name}`，已取消移动以避免覆盖。",
                )
            try:
                shutil.move(str(src), str(dst))
            except OSError as exc:
                raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=f"移动 `{src.name}` 失败：{exc}") from exc

        results.append(
            {
                "src_rel_path": src_rel,
                "dest_rel_path": dst.relative_to(root).as_posix(),
                "name": dst.name,
                "abs_path": str(dst.resolve()),
                "is_dir": is_dir,
            }
        )

    return {
        "status": "ok",
        "mode": body.mode,
        "dest_dir": dest_dir.relative_to(root).as_posix() if dest_dir != root else "",
        "items": results,
    }


@router.post("/entry/reveal")
def reveal_workspace_entry(
    body: RevealEntryBody,
    request: Request,
    user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    """在本机系统文件管理器中定位并高亮选中目标文件或文件夹。"""
    active = ensure_active_workspace(request, user["user_id"])
    root = Path(active["root_path"]).resolve()
    target = _resolve_in_workspace(root, body.rel_path)
    if not target.exists():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="目标文件或目录不存在。")

    try:
        if os.name == "nt":
            if target == root:
                subprocess.Popen(["explorer.exe", str(target)])
            else:
                # Windows explorer.exe expects `/select,"<path>"` so paths with spaces highlight properly.
                subprocess.Popen(f'explorer.exe /select,"{target}"')
        elif sys.platform == "darwin":
            subprocess.Popen(["open", "-R", str(target)])
        else:
            open_dir = target if target.is_dir() else target.parent
            subprocess.Popen(["xdg-open", str(open_dir)])
    except OSError as exc:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=f"打开系统文件夹失败：{exc}") from exc

    return {"status": "ok", "abs_path": str(target)}


@router.get("/entry/download")
def download_workspace_entry(
    request: Request,
    rel_path: str = Query(..., description="相对当前活动项目根目录的文件路径"),
    user: dict[str, Any] = Depends(get_current_user),
) -> FileResponse:
    """从当前活动项目下载单个文件到本地浏览器（严格 Path-Jail 与敏感文件保护）。"""
    active = ensure_active_workspace(request, user["user_id"])
    root = Path(active["root_path"]).resolve()
    target = _resolve_in_workspace(root, rel_path)
    _assert_safe_workspace_entry(root, target, allow_root=False)
    if not target.is_file():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="文件不存在或目标是文件夹。")
    mime, _ = mimetypes.guess_type(str(target))
    return FileResponse(path=str(target), media_type=mime or "application/octet-stream", filename=target.name)


@router.post("/{workspace_id}/reveal")
def reveal_workspace_root(
    workspace_id: str,
    request: Request,
    user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    """直接在系统文件管理器中打开指定项目目录（必须定义在 /entry/reveal 静态路由之后）。"""
    ws = request.app.state.db.get_workspace(user["user_id"], workspace_id)
    if ws is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="工作区不存在。")
    target = Path(ws["root_path"]).resolve()
    if not target.exists():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="项目目录在磁盘上不存在。")
    try:
        if os.name == "nt":
            subprocess.Popen(["explorer.exe", str(target)])
        elif sys.platform == "darwin":
            subprocess.Popen(["open", str(target)])
        else:
            subprocess.Popen(["xdg-open", str(target)])
    except OSError as exc:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=f"打开系统文件夹失败：{exc}") from exc
    return {"status": "ok", "abs_path": str(target)}
