"""三层渐进式私有科研代码库与算法骨架复用工具（面向 Coder 科研工程研发专员）。

设计原则（与 nature_figure / writing_norms / review_rules 一致的渐进披露架构）：
    - L1 轻量索引（`list_code_recipes` / `render_code_library_l1_block`）：
      仅暴露分类统计、recipe_id、算法族、框架与可调参数摘要，几乎不消耗上下文 Token；
    - L2 架构与改参指南（`inspect_code_recipe`）：
      命中相似课题后，按需读取该条目的 `recipe.md`、目录树与入口文件清单；
    - L3 源码读取与一键脚手架克隆（`read_code_recipe_file` / `clone_code_recipe_to_workspace`）：
      仅读取所需文件指定行区间，或把成熟代码骨架安全拷贝到当前项目工作区 `code/` 下，
      由 Coder 精准修改动力学方程、状态/动作空间、损失/奖励函数与超参配置后跑冒烟测试。
    - 双向沉淀（`register_local_code_recipe`）：
      支持把用户在当前工作区跑通验证的新课题代码回存进私有 `data/code_library/custom/`，越用越强。

安全边界：
    - 私有代码库默认位于 `data/code_library/`（已在 `.gitignore` 中隔离，绝不提交到公共仓库），
      同时兼容项目内置公共模板目录 `templates/code_recipes/`；
    - 严格 Path-Jail 校验，禁止任何 `..` 路径穿越或读写敏感文件（`.env` / `.sqlite` / 私钥）；
    - `clone_code_recipe_to_workspace` 与 `register_local_code_recipe` 接入 HITL 审批钩子。
"""

from __future__ import annotations

import contextvars
import json
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from agents import function_tool

from dynopt.config import get_settings
from dynopt.hitl import HitlPolicy, make_sdk_needs_approval_hook
from dynopt.tools.workspace import get_active_workspace_root

# 协程级覆盖路径（供零 Token 单元测试完全隔离真实 data/code_library/）
_CODE_LIBRARY_ROOT_OVERRIDE: contextvars.ContextVar[Optional[Path]] = contextvars.ContextVar(
    "_CODE_LIBRARY_ROOT_OVERRIDE", default=None
)

CATEGORY_LABELS: dict[str, str] = {
    "pinn": "PINN 与物理信息神经算子（Raissi PINN / DeepXDE / PINNacle / FNO）",
    "rl": "经典强化学习算法（DQN / A2C / PPO / TRPO / TD3 / SAC / Offline RL / Safe RL）",
    "parameterized_rl": "参数化/混合动作空间强化学习（P-DQN / MP-DQN / HyAR / H-PPO / H-SAC）",
    "optimal_control": "最优控制、微分博弈与脉冲轨道交会（LQR / iLQR / SCvx / HJI / DeepReach / 脉冲交会）",
    "ode_pde_fem": "动力系统 ODE / PDE 与有限元/有限体积/谱方法/SINDy/Koopman",
    "deep_learning": "深度学习经典骨架（Transformer / ResNet / Neural ODE / Diffusion / GCN）",
    "custom": "个人自定义沉淀课题代码",
}

_SKIP_COPY_DIRS: frozenset[str] = frozenset(
    {".git", "__pycache__", ".pytest_cache", "node_modules", ".venv", "venv", ".mypy_cache"}
)
_SENSITIVE_NAMES: frozenset[str] = frozenset(
    {".env", ".env.local", ".env.production", "id_rsa", "id_ed25519"}
)
_SENSITIVE_EXTS: frozenset[str] = frozenset({".sqlite", ".sqlite3", ".db", ".pem", ".key"})


def set_code_library_root(root: Optional[Path | str]) -> contextvars.Token[Optional[Path]]:
    """在当前协程覆盖私有代码库根目录（便于测试隔离）。"""
    resolved = Path(root).expanduser().resolve() if root is not None else None
    return _CODE_LIBRARY_ROOT_OVERRIDE.set(resolved)


def reset_code_library_root(token: contextvars.Token[Optional[Path]]) -> None:
    _CODE_LIBRARY_ROOT_OVERRIDE.reset(token)


def get_code_library_root() -> Path:
    override = _CODE_LIBRARY_ROOT_OVERRIDE.get()
    if override is not None:
        return override
    cfg = get_settings()
    return (cfg.resolved_data_dir / "code_library").resolve()


def get_builtin_recipes_root() -> Path:
    cfg = get_settings()
    return (cfg.project_root / "templates" / "code_recipes").resolve()


def _is_within(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def _load_catalog_entries() -> list[dict[str, Any]]:
    """合并加载私有 `data/code_library/catalog.json` 与内置 `templates/code_recipes/catalog.json`。"""
    entries: list[dict[str, Any]] = []
    seen: set[str] = set()
    roots = [
        ("private", get_code_library_root()),
        ("builtin", get_builtin_recipes_root()),
    ]
    for scope, root in roots:
        cat_file = root / "catalog.json"
        if not cat_file.is_file():
            continue
        try:
            raw = json.loads(cat_file.read_text(encoding="utf-8"))
        except Exception:
            continue
        raw_list = raw.get("recipes", []) if isinstance(raw, dict) else (raw if isinstance(raw, list) else [])
        for item in raw_list:
            if not isinstance(item, dict):
                continue
            rid = str(item.get("recipe_id") or "").strip()
            if not rid or rid in seen:
                continue
            rel = str(item.get("rel_path") or "").strip()
            abs_dir = (root / rel).resolve() if rel else (root / rid).resolve()
            if not _is_within(abs_dir, root):
                continue
            rec = dict(item)
            rec["scope"] = scope
            rec["_root"] = str(root)
            rec["_abs_dir"] = str(abs_dir)
            rec["exists_locally"] = abs_dir.is_dir()
            seen.add(rid)
            entries.append(rec)
    return entries


def _public_recipe_summary(item: dict[str, Any]) -> dict[str, Any]:
    return {
        "recipe_id": item.get("recipe_id"),
        "title": item.get("title"),
        "category": item.get("category"),
        "algorithms": item.get("algorithms", []),
        "framework": item.get("framework", "PyTorch"),
        "source_repo": item.get("source_repo", ""),
        "official_status": item.get("official_status", ""),
        "entry_files": item.get("entry_files", [])[:6],
        "editable_params": item.get("editable_params", [])[:6],
        "summary": item.get("summary", ""),
        "exists_locally": bool(item.get("exists_locally", False)),
        "scope": item.get("scope", "private"),
    }


def render_code_library_l1_block() -> str:
    """生成注入 Coder 系统提示词的极轻量 L1 索引摘要（约 150-300 字，绝不展开源码）。"""
    entries = [e for e in _load_catalog_entries() if e.get("exists_locally")]
    if not entries:
        return (
            "【L1 科研代码库状态】当前本地 `data/code_library/` 尚未同步模板；"
            "可按需从零搭建模块化工程，或提示用户运行 `scripts/sync_code_library.py` 同步经典算法代码库。"
        )
    by_cat: dict[str, list[str]] = {}
    for e in entries:
        cat = str(e.get("category") or "custom")
        by_cat.setdefault(cat, []).append(str(e.get("recipe_id") or ""))
    lines = [
        f"【L1 本地私有科研代码库索引（已就绪 {len(entries)} 套可复用算法骨架，按需检索严禁盲目全读）】",
        "写新课题代码前，务必先调 `list_code_recipes(category=..., query=...)` 查找最相似基线；命中后按 `inspect_code_recipe` -> `read_code_recipe_file` / `clone_code_recipe_to_workspace` 复用改参：",
    ]
    for cat, ids in by_cat.items():
        label = CATEGORY_LABELS.get(cat, cat)
        preview = ", ".join(ids[:8]) + (" ..." if len(ids) > 8 else "")
        lines.append(f"- `{cat}` ({len(ids)}套 · {label}): {preview}")
    return "\n".join(lines)


def search_code_recipes(
    *,
    category: str = "",
    query: str = "",
    limit: int = 20,
) -> dict[str, Any]:
    """L1 代码库检索核心函数（零副作用）。"""
    entries = _load_catalog_entries()
    cat_q = (category or "").strip().lower()
    raw_q = (query or "").strip().lower()
    tokens = [t for t in re.split(r"[\s,，、;/|+-]+", raw_q) if len(t) >= 2]

    scored: list[tuple[int, dict[str, Any]]] = []
    for item in entries:
        if not item.get("exists_locally"):
            continue
        item_cat = str(item.get("category") or "").lower()
        if cat_q and cat_q != "all" and item_cat != cat_q:
            continue
        if not raw_q:
            scored.append((1, item))
            continue
        haystack = " ".join(
            [
                str(item.get("recipe_id") or ""),
                str(item.get("title") or ""),
                item_cat,
                str(item.get("framework") or ""),
                str(item.get("source_repo") or ""),
                str(item.get("summary") or ""),
                " ".join(str(x) for x in (item.get("algorithms") or [])),
                " ".join(str(x) for x in (item.get("tags") or [])),
            ]
        ).lower()
        score = 0
        if raw_q in haystack:
            score += 6
        for tok in tokens:
            if tok in haystack:
                score += 2
        if score > 0:
            scored.append((score, item))

    scored.sort(key=lambda pair: (-pair[0], str(pair[1].get("recipe_id") or "")))
    cap = max(1, min(50, int(limit)))
    matched = [_public_recipe_summary(it) for _, it in scored[:cap]]
    return {
        "status": "ok",
        "total_indexed": sum(1 for e in entries if e.get("exists_locally")),
        "matched_count": len(scored),
        "returned_count": len(matched),
        "categories": list(CATEGORY_LABELS.keys()),
        "recipes": matched,
    }


def _find_recipe(recipe_id: str) -> dict[str, Any]:
    clean = (recipe_id or "").strip()
    if not clean:
        raise ValueError("recipe_id 不能为空。")
    for item in _load_catalog_entries():
        if str(item.get("recipe_id") or "").lower() == clean.lower():
            if not item.get("exists_locally"):
                raise FileNotFoundError(f"代码配方 `{clean}` 的本地目录尚未下载就绪。")
            return item
    raise FileNotFoundError(f"未在本地代码库中找到 recipe_id=`{clean}`，请先调用 list_code_recipes 查看清单。")


def _list_recipe_files(recipe_dir: Path, max_files: int = 120) -> list[dict[str, Any]]:
    files_out: list[dict[str, Any]] = []
    for p in sorted(recipe_dir.rglob("*")):
        if any(part in _SKIP_COPY_DIRS for part in p.parts):
            continue
        if not p.is_file():
            continue
        if p.name.lower() in _SENSITIVE_NAMES or p.suffix.lower() in _SENSITIVE_EXTS:
            continue
        rel = p.relative_to(recipe_dir).as_posix()
        try:
            sz = p.stat().st_size
        except OSError:
            sz = 0
        files_out.append({"rel_path": rel, "size": sz})
        if len(files_out) >= max_files:
            break
    return files_out


def inspect_code_recipe_detail(recipe_id: str, *, include_tree: bool = True, max_files: int = 80) -> dict[str, Any]:
    """L2 查看单个代码配方的架构说明 `recipe.md`、可调参数表与核心文件树。"""
    item = _find_recipe(recipe_id)
    r_dir = Path(item["_abs_dir"]).resolve()
    guide_path = r_dir / "recipe.md"
    guide_text = ""
    if guide_path.is_file():
        guide_text = guide_path.read_text(encoding="utf-8", errors="replace")[:8000]
    else:
        readme = next((r_dir / name for name in ("README.md", "readme.md") if (r_dir / name).is_file()), None)
        if readme is not None:
            guide_text = readme.read_text(encoding="utf-8", errors="replace")[:5000]

    res: dict[str, Any] = {
        "status": "ok",
        **_public_recipe_summary(item),
        "guide_markdown": guide_text,
    }
    if include_tree:
        files = _list_recipe_files(r_dir, max_files=max(10, min(200, int(max_files))))
        res["file_count_shown"] = len(files)
        res["files"] = files
    return res


def read_code_recipe_source(
    recipe_id: str,
    relative_path: str,
    *,
    start_line: int = 1,
    end_line: int = 240,
    max_chars: int = 14000,
) -> dict[str, Any]:
    """L3 按精确行号只读查看代码库中某个源文件内容（严格 Path-Jail）。"""
    item = _find_recipe(recipe_id)
    r_dir = Path(item["_abs_dir"]).resolve()
    rel = (relative_path or "").strip().replace("\\", "/").lstrip("/")
    if not rel or ".." in rel.split("/"):
        raise PermissionError("非法相对路径：禁止路径穿越。")
    target = (r_dir / rel).resolve()
    if not _is_within(target, r_dir):
        raise PermissionError("安全拦截：目标路径越出该代码配方目录。")
    if target.name.lower() in _SENSITIVE_NAMES or target.suffix.lower() in _SENSITIVE_EXTS:
        raise PermissionError("安全拦截：禁止读取敏感文件。")
    if not target.is_file():
        raise FileNotFoundError(f"代码配方 `{recipe_id}` 内不存在文件 `{rel}`。")
    sample = target.read_bytes()[:2048]
    if b"\x00" in sample:
        raise ValueError(f"`{rel}` 为二进制文件，无法按文本读取。")

    raw = target.read_text(encoding="utf-8", errors="replace")
    lines = raw.splitlines()
    total = len(lines)
    if total == 0:
        return {
            "status": "ok",
            "recipe_id": item["recipe_id"],
            "relative_path": rel,
            "total_lines": 0,
            "content": "",
        }
    s = max(1, min(total, int(start_line)))
    e = min(total, max(s, min(s + 599, int(end_line))))
    limit = max(1000, min(30000, int(max_chars)))
    numbered = "\n".join(f"{i}: {lines[i - 1]}" for i in range(s, e + 1))
    return {
        "status": "ok",
        "recipe_id": item["recipe_id"],
        "relative_path": rel,
        "total_lines": total,
        "start_line": s,
        "end_line": e,
        "has_more": e < total,
        "truncated": len(numbered) > limit,
        "content": numbered[:limit],
    }


def clone_recipe_into_workspace(
    recipe_id: str,
    *,
    target_subdir: str = "",
    files_only: Optional[list[str]] = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """L3 将指定代码配方（或精选核心文件子集）安全拷贝到当前项目工作区目录，便于就地改参开发。"""
    item = _find_recipe(recipe_id)
    r_dir = Path(item["_abs_dir"]).resolve()
    ws_root = get_active_workspace_root().resolve()

    clean_sub = (target_subdir or "").strip().replace("\\", "/").lstrip("/")
    if not clean_sub:
        clean_sub = f"code/{item['recipe_id']}"
    if ".." in clean_sub.split("/"):
        raise PermissionError("非法目标子目录：禁止路径穿越到工作区之外。")
    dest_dir = (ws_root / clean_sub).resolve()
    if not _is_within(dest_dir, ws_root):
        raise PermissionError("安全拦截：克隆目标目录必须位于当前激活项目工作区内。")

    dest_dir.mkdir(parents=True, exist_ok=True)
    copied: list[str] = []
    skipped: list[str] = []

    if files_only:
        rel_targets = [f.strip().replace("\\", "/").lstrip("/") for f in files_only if str(f).strip()]
        sources: list[tuple[Path, str]] = []
        for rel in rel_targets:
            if ".." in rel.split("/"):
                continue
            sp = (r_dir / rel).resolve()
            if _is_within(sp, r_dir) and sp.is_file():
                sources.append((sp, rel))
    else:
        sources = []
        for sp in sorted(r_dir.rglob("*")):
            if any(part in _SKIP_COPY_DIRS for part in sp.parts):
                continue
            if not sp.is_file():
                continue
            if sp.name.lower() in _SENSITIVE_NAMES or sp.suffix.lower() in _SENSITIVE_EXTS:
                continue
            rel = sp.relative_to(r_dir).as_posix()
            sources.append((sp, rel))

    for sp, rel in sources[:300]:
        dp = (dest_dir / rel).resolve()
        if not _is_within(dp, dest_dir):
            continue
        if dp.exists() and not overwrite:
            skipped.append(dp.relative_to(ws_root).as_posix())
            continue
        dp.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(sp, dp)
        copied.append(dp.relative_to(ws_root).as_posix())

    return {
        "status": "ok",
        "recipe_id": item["recipe_id"],
        "source_repo": item.get("source_repo", ""),
        "workspace_target_dir": dest_dir.relative_to(ws_root).as_posix(),
        "copied_count": len(copied),
        "skipped_count": len(skipped),
        "copied_files": copied[:60],
        "skipped_files": skipped[:20],
        "next_step_hint": "请仅修改新课题对应的动力学方程、状态/动作维度、奖励/损失函数与超参配置，随后用 run_workspace_command 跑短步数冒烟测试验证无报错。",
    }


def register_workspace_as_code_recipe(
    recipe_id: str,
    title: str,
    source_subdir: str,
    *,
    category: str = "custom",
    algorithms: Optional[list[str]] = None,
    framework: str = "PyTorch",
    summary: str = "",
    editable_params: Optional[list[str]] = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """将当前项目工作区中已验证跑通的代码目录沉淀保存到本地私有 `data/code_library/`，供未来课题一键复用。"""
    clean_id = re.sub(r"[^a-zA-Z0-9_-]+", "_", (recipe_id or "").strip()).strip("_").lower()
    if not clean_id or len(clean_id) < 2:
        raise ValueError("recipe_id 必须包含至少 2 个字母或数字。")
    clean_cat = category if category in CATEGORY_LABELS else "custom"

    ws_root = get_active_workspace_root().resolve()
    rel_src = (source_subdir or "").strip().replace("\\", "/").lstrip("/")
    if not rel_src or ".." in rel_src.split("/"):
        raise PermissionError("非法源目录路径。")
    src_dir = (ws_root / rel_src).resolve()
    if not _is_within(src_dir, ws_root) or not src_dir.is_dir():
        raise FileNotFoundError(f"当前项目工作区内不存在目录 `{rel_src}`。")

    lib_root = get_code_library_root()
    dest_dir = (lib_root / clean_cat / clean_id).resolve()
    if not _is_within(dest_dir, lib_root):
        raise PermissionError("越权访问代码库目录。")
    if dest_dir.exists() and not overwrite:
        raise FileExistsError(f"代码库中已存在 `{clean_id}`，若要覆盖请设 overwrite=True。")
    if dest_dir.exists():
        shutil.rmtree(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)

    saved_files: list[str] = []
    for sp in sorted(src_dir.rglob("*")):
        if any(part in _SKIP_COPY_DIRS for part in sp.parts):
            continue
        if not sp.is_file():
            continue
        if sp.name.lower() in _SENSITIVE_NAMES or sp.suffix.lower() in _SENSITIVE_EXTS:
            continue
        if sp.stat().st_size > 2 * 1024 * 1024:
            continue
        rel = sp.relative_to(src_dir).as_posix()
        dp = (dest_dir / rel).resolve()
        if not _is_within(dp, dest_dir):
            continue
        dp.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(sp, dp)
        saved_files.append(rel)

    entry_files = [f for f in saved_files if f.endswith(".py")][:6]
    algos = list(algorithms or [])
    params = list(editable_params or [])

    recipe_md = dest_dir / "recipe.md"
    if not recipe_md.is_file():
        md_lines = [
            f"# {title.strip() or clean_id}",
            "",
            f"- recipe_id: `{clean_id}`",
            f"- 分类: `{clean_cat}`",
            f"- 框架: `{framework}`",
            f"- 算法标签: {', '.join(algos) if algos else '自定义课题代码'}",
            f"- 沉淀时间: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}",
            "",
            "## 简介与适用课题",
            summary.strip() or "用户从已验证项目沉淀的可复用科研代码骨架。",
            "",
            "## 建议优先调整参数",
            "\n".join(f"- `{p}`" for p in params) if params else "- 动力学方程、状态/动作维度、训练超参与随机种子",
            "",
            "## 入口文件",
            "\n".join(f"- `{ef}`" for ef in entry_files) if entry_files else "- 见目录内源码文件",
        ]
        recipe_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    # 更新 catalog.json
    cat_file = lib_root / "catalog.json"
    if cat_file.is_file():
        try:
            cat_data = json.loads(cat_file.read_text(encoding="utf-8"))
        except Exception:
            cat_data = {"version": 1, "recipes": []}
    else:
        cat_data = {"version": 1, "recipes": []}
    recipes = [r for r in cat_data.get("recipes", []) if r.get("recipe_id") != clean_id]
    new_record = {
        "recipe_id": clean_id,
        "title": title.strip() or clean_id,
        "category": clean_cat,
        "algorithms": algos,
        "framework": framework,
        "source_repo": "local_custom",
        "official_status": "用户已验证私有课题代码",
        "rel_path": f"{clean_cat}/{clean_id}",
        "entry_files": entry_files,
        "editable_params": params,
        "summary": summary.strip(),
        "tags": algos + [clean_cat, framework.lower()],
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    recipes.append(new_record)
    cat_data["recipes"] = recipes
    cat_data["updated_at"] = datetime.now(timezone.utc).isoformat()
    cat_file.write_text(json.dumps(cat_data, ensure_ascii=False, indent=2), encoding="utf-8")

    return {
        "status": "ok",
        "recipe_id": clean_id,
        "saved_dir": str(dest_dir),
        "files_saved": len(saved_files),
        "entry_files": entry_files,
    }


@function_tool(strict_mode=False)
def list_code_recipes(category: str = "", query: str = "", limit: int = 20) -> str:
    """L1 轻量检索本地私有科研代码库与算法模板清单（按分类或关键词过滤，不展开源码）。

    Args:
        category: 可选分类过滤：pinn / rl / parameterized_rl / optimal_control / ode_pde_fem / deep_learning / custom（留空查全部）。
        query: 可选算法或课题关键词，例如 'MP-DQN'、'PINN'、'PPO'、'SCvx'、'FEM'、'rendezvous'、'HJI'。
        limit: 最大返回条目数（默认 20）。
    """
    try:
        data = search_code_recipes(category=category, query=query, limit=limit)
    except Exception as exc:
        data = {"status": "error", "message": f"{type(exc).__name__}: {exc}"}
    return json.dumps(data, ensure_ascii=False, indent=2)


@function_tool(strict_mode=False)
def inspect_code_recipe(recipe_id: str, include_tree: bool = True) -> str:
    """L2 查看单个代码配方的 `recipe.md` 改参指南、算法说明与目录文件树。

    Args:
        recipe_id: 从 `list_code_recipes` 获得的唯一编号（如 `cleanrl`、`mp_dqn_official`、`raissi_pinns`）。
        include_tree: 是否一并返回该配方的核心文件清单（默认 True）。
    """
    try:
        data = inspect_code_recipe_detail(recipe_id, include_tree=include_tree)
    except Exception as exc:
        data = {"status": "error", "recipe_id": recipe_id, "message": f"{type(exc).__name__}: {exc}"}
    return json.dumps(data, ensure_ascii=False, indent=2)


@function_tool(strict_mode=False)
def read_code_recipe_file(
    recipe_id: str,
    relative_path: str,
    start_line: int = 1,
    end_line: int = 240,
) -> str:
    """L3 按精确行号只读查看代码库中某个算法文件的源码实现（便于参考网络结构、损失函数或训练循环）。

    Args:
        recipe_id: 代码配方唯一编号。
        relative_path: 配方内的相对文件路径（从 `inspect_code_recipe` 的 files 列表获取）。
        start_line: 起始行号（1-based，默认 1）。
        end_line: 结束行号（含，默认 240，单次最多 600 行）。
    """
    try:
        data = read_code_recipe_source(
            recipe_id,
            relative_path,
            start_line=start_line,
            end_line=end_line,
        )
    except Exception as exc:
        data = {"status": "error", "recipe_id": recipe_id, "message": f"{type(exc).__name__}: {exc}"}
    return json.dumps(data, ensure_ascii=False, indent=2)


def make_clone_code_recipe_tool(hitl_policy: Optional[HitlPolicy] = None):
    """构造受项目权限 HITL 保护的一键克隆代码骨架工具（写入当前工作区）。"""

    @function_tool(
        strict_mode=False,
        needs_approval=make_sdk_needs_approval_hook("clone_code_recipe_to_workspace", hitl_policy),
    )
    def clone_code_recipe_to_workspace(
        recipe_id: str,
        target_subdir: str = "",
        files_only: Optional[list[str]] = None,
        overwrite: bool = False,
    ) -> str:
        """将本地私有代码库中的成熟算法骨架拷贝到当前项目工作区，随后只需针对新课题修改方程、环境与超参。

        Args:
            recipe_id: 代码配方唯一编号（如 `cleanrl`、`mp_dqn_official`、`pinns_torch`、`scikit_fem`）。
            target_subdir: 拷贝到工作区内的目标子目录（默认 `code/<recipe_id>`）。
            files_only: 可选只拷贝配方中的指定相对文件列表（如从 `cleanrl` 仅拷贝 `cleanrl/ppo_continuous_action.py`）。
            overwrite: 若目标文件已存在是否覆盖（默认 False）。
        """
        try:
            data = clone_recipe_into_workspace(
                recipe_id,
                target_subdir=target_subdir,
                files_only=files_only,
                overwrite=overwrite,
            )
        except Exception as exc:
            data = {"status": "error", "recipe_id": recipe_id, "message": f"{type(exc).__name__}: {exc}"}
        return json.dumps(data, ensure_ascii=False, indent=2)

    return clone_code_recipe_to_workspace


def make_register_code_recipe_tool(hitl_policy: Optional[HitlPolicy] = None):
    """构造受 HITL 保护的代码沉淀入库工具（把已验证课题代码存回本地私有代码库）。"""

    @function_tool(
        strict_mode=False,
        needs_approval=make_sdk_needs_approval_hook("register_local_code_recipe", hitl_policy),
    )
    def register_local_code_recipe(
        recipe_id: str,
        title: str,
        source_subdir: str,
        category: str = "custom",
        algorithms: Optional[list[str]] = None,
        framework: str = "PyTorch",
        summary: str = "",
        editable_params: Optional[list[str]] = None,
        overwrite: bool = False,
    ) -> str:
        """将当前工作区中已验证跑通的代码目录沉淀保存到本地私有 `data/code_library/`，供后续新课题直接复用。

        Args:
            recipe_id: 英文小写唯一标识（如 `cw_impulsive_iopdqn`）。
            title: 中文/英文清晰标题。
            source_subdir: 当前项目工作区内的源码目录相对路径（如 `code/iopdqn_baseline`）。
            category: 归属分类（pinn / rl / parameterized_rl / optimal_control / ode_pde_fem / deep_learning / custom）。
            algorithms: 涉及算法标签列表。
            framework: 主要框架（如 PyTorch / NumPy-SciPy / JAX）。
            summary: 一两句核心用途与适用场景说明。
            editable_params: 复用到新课题时建议修改的参数列表。
            overwrite: 若同名配方已存在是否覆盖（默认 False）。
        """
        try:
            data = register_workspace_as_code_recipe(
                recipe_id,
                title,
                source_subdir,
                category=category,
                algorithms=algorithms,
                framework=framework,
                summary=summary,
                editable_params=editable_params,
                overwrite=overwrite,
            )
        except Exception as exc:
            data = {"status": "error", "recipe_id": recipe_id, "message": f"{type(exc).__name__}: {exc}"}
        return json.dumps(data, ensure_ascii=False, indent=2)

    return register_local_code_recipe
