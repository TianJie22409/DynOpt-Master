"""斜杠命令全量联想与本地技能详情路由（`/api/commands` + `/api/skills`）。

前端输入框键入 `/` 时，本接口一次性返回全部三类候选项：
    1. `builtin` —— 全部 CLI 与工作台内置命令（/solve, /models, /skills, /skill, /workspace, /terminal, /browser, /plugins, /memory, /compact, /mcp, /runs, /traces, /sync, /state, /new, /reset, /help）
    2. `skill`   —— 零拷贝扫描本机 `C:\\Users\\...\\.agents\\skills`（185+ 项）与项目 `skills/` 全部技能
    3. `plugin`  —— 全部外接 Agent 工具插件（codex / qoder / doubao / antigravity / dsh / claude / 自定义）
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, status

from app.routers.auth import get_current_user
from dynopt.plugins import check_plugin_status, load_plugins_registry
from dynopt.skills import discover_skills, load_skill_content

router = APIRouter(prefix="/api", tags=["commands_and_skills"])

BUILTIN_SLASH_COMMANDS: list[dict[str, str]] = [
    {"name": "solve", "usage": "/solve <科研题目>", "description": "启动五阶段确定性科研闭环（建模 -> 路由 -> CUDA 沙盒 -> 六维校验 -> 出图报告）", "kind": "builtin", "action": "solve"},
    {"name": "skill", "usage": "/skill <技能名> [任务]", "description": "加载指定本地 .agents/skills 技能规范并交给智能体执行", "kind": "builtin", "action": "prompt"},
    {"name": "skills", "usage": "/skills", "description": "打开本地技能库浏览器（已导入 185+ .agents/skills）", "kind": "builtin", "action": "tab:skills"},
    {"name": "models", "usage": "/models", "description": "打开模型调配中心（zrtagent 同款：多模型 CRUD / 设默认 / 测连通）", "kind": "builtin", "action": "tab:models"},
    {"name": "workspace", "usage": "/workspace", "description": "管理项目目录（插入已有目录 / 新建项目 / 浏览文件侧边栏）", "kind": "builtin", "action": "tab:files"},
    {"name": "terminal", "usage": "/terminal", "description": "打开集成控制终端（在当前项目目录直接执行命令）", "kind": "builtin", "action": "tab:terminal"},
    {"name": "browser", "usage": "/browser [URL]", "description": "打开内置浏览器（预览网页、截图、一键将网页内容喂给智能体）", "kind": "builtin", "action": "tab:browser"},
    {"name": "plugins", "usage": "/plugins", "description": "打开外接 Agent 插件中心（Codex / Qoder / 豆包工作 / Antigravity / DSH）", "kind": "builtin", "action": "tab:plugins"},
    {"name": "plugin", "usage": "/plugin <插件名> <任务>", "description": "直接将任务委派给指定外接 Agent 插件（如 /plugin dsh 检查测试）", "kind": "builtin", "action": "plugin"},
    {"name": "memory", "usage": "/memory", "description": "查看长期科研记忆与外部 MCP 状态面板", "kind": "builtin", "action": "tab:system"},
    {"name": "compact", "usage": "/compact", "description": "对当前会话提示执行上下文整理与摘要提示", "kind": "builtin", "action": "prompt"},
    {"name": "mcp", "usage": "/mcp", "description": "查看外部科研 MCP（arXiv stdio / Lacuna Streamable HTTP）清单", "kind": "builtin", "action": "tab:system"},
    {"name": "runs", "usage": "/runs", "description": "查看沙盒实验产物、相图与神经算子泛化曲线", "kind": "builtin", "action": "tab:runs"},
    {"name": "papers", "usage": "/papers", "description": "查看学术框架图 (.pptx/.png) 与编译论文 PDF 预览", "kind": "builtin", "action": "tab:papers"},
    {"name": "rag", "usage": "/rag", "description": "打开文献 RAG 上传与混合检索面板", "kind": "builtin", "action": "tab:rag"},
    {"name": "new", "usage": "/new", "description": "新建一个科研会话", "kind": "builtin", "action": "new_chat"},
    {"name": "help", "usage": "/help", "description": "在对话区列出全部可用斜杠命令说明", "kind": "builtin", "action": "help"},
]


@router.get("/commands")
def list_all_slash_commands(
    q: str = Query(default="", description="可选联想过滤词"),
    _user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    """返回全部斜杠命令联想清单（内置命令 + 全部本地技能 + 外接插件）。"""
    skills = discover_skills()
    plugins = [check_plugin_status(cfg) for cfg in load_plugins_registry()]

    items: list[dict[str, Any]] = [dict(c) for c in BUILTIN_SLASH_COMMANDS]
    for sk in skills:
        items.append(
            {
                "name": f"skill {sk.name}",
                "short_name": sk.name,
                "usage": f"/skill {sk.name} <任务说明>",
                "description": sk.description[:140] or f"本地技能 ({sk.source_root})",
                "kind": "skill",
                "source_root": sk.source_root,
                "action": "skill_insert",
            }
        )
    for pl in plugins:
        items.append(
            {
                "name": f"plugin {pl.plugin_id}",
                "short_name": pl.plugin_id,
                "usage": f"/plugin {pl.plugin_id} <子任务>",
                "description": f"[{pl.display_name}] {'已就绪' if pl.available else '待配置'} - {pl.description[:110]}",
                "kind": "plugin",
                "available": pl.available,
                "action": "plugin_insert",
            }
        )

    kw = q.strip().lower().lstrip("/")
    if kw:
        items = [
            it
            for it in items
            if kw in it["name"].lower()
            or kw in it.get("short_name", "").lower()
            or kw in it.get("description", "").lower()
        ]

    return {
        "status": "ok",
        "builtin_count": len(BUILTIN_SLASH_COMMANDS),
        "skill_count": len(skills),
        "plugin_count": len(plugins),
        "count": len(items),
        "commands": items,
    }


@router.get("/skills")
def list_skills_api(
    q: str = Query(default=""),
    _user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    skills = discover_skills(query=q)
    return {
        "status": "ok",
        "total": len(skills),
        "skills": [s.model_dump(mode="json") for s in skills],
    }


@router.get("/skills/{skill_name}")
def get_skill_detail_api(
    skill_name: str,
    _user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    data = load_skill_content(skill_name)
    if data is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"未找到本地技能 '{skill_name}'。")
    return {"status": "ok", "skill": data}
