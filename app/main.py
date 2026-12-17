"""DynOpt-Master 阶段三 FastAPI Web 科研工作台入口（端口 8002，与核心内核 dynopt/ 严格解耦）。

启动方式：
    D:\\anaconda3\\envs\\MyPytorch\\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8002
或直接双击根目录 `start.bat`。
"""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app.config import WebSettings, build_default_web_settings
from app.db import AppDatabase
from app.routers import (
    approvals,
    auth,
    browser,
    chats,
    commands,
    dashboard,
    jobs,
    knowledge,
    models,
    openai_compat,
    plugins,
    terminal,
    uploads,
    workspace,
)
from app.routers.approvals import ApprovalBroker, UserOptionsBroker
from app.routers.chats import CustomRunnerFn
from dynopt.agents import ResearchTeam, build_research_team
from dynopt.mcp_client import ResearchMCPManager


def create_app(
    *,
    web_settings: Optional[WebSettings] = None,
    custom_runner: Optional[CustomRunnerFn] = None,
    model_override: Optional[str] = None,
    enable_mcp: bool = False,
) -> FastAPI:
    """工厂函数：支持生产部署（自动挂载外部 MCP）与测试隔离（注入临时目录 WebSettings 与零 Token 假流）。"""
    settings = web_settings or build_default_web_settings()

    @asynccontextmanager
    async def _lifespan(fastapi_app: FastAPI):
        import asyncio

        fastapi_app.state.event_loop = asyncio.get_running_loop()
        mcp_mgr: Optional[ResearchMCPManager] = None
        if enable_mcp and os.environ.get("DYNOPT_DISABLE_MCP", "").strip() != "1":
            try:
                mcp_mgr = ResearchMCPManager.from_config_file(connect_timeout_seconds=12.0)
                await mcp_mgr.__aenter__()
                fastapi_app.state.mcp_servers = list(mcp_mgr.active_servers)
                fastapi_app.state.mcp_statuses = [s.model_dump(mode="json") for s in mcp_mgr.statuses]
                fastapi_app.state._team_cache = None
            except Exception:
                fastapi_app.state.mcp_servers = []
                fastapi_app.state.mcp_statuses = []
                mcp_mgr = None
        try:
            yield
        finally:
            # 退出前终止仍在运行的后台训练任务，立即释放 GPU 显存，不留僵尸进程
            jm = getattr(fastapi_app.state, "job_manager", None)
            if jm is not None:
                try:
                    jm.shutdown_all()
                except Exception:
                    pass
            wake_tasks = list(getattr(fastapi_app.state, "autonomous_wakeup_tasks", ()) or ())
            for t in wake_tasks:
                if not t.done():
                    t.cancel()
            if wake_tasks:
                try:
                    await asyncio.gather(*wake_tasks, return_exceptions=True)
                except Exception:
                    pass
            fastapi_app.state.mcp_servers = []
            if mcp_mgr is not None:
                try:
                    await mcp_mgr.__aexit__(None, None, None)
                except Exception:
                    pass

    app = FastAPI(
        title="DynOpt-Master Scientific Workbench",
        version="1.0.0",
        description="动力系统最优控制、微分博弈、PDE、随机 BSDE、MFG 与物理信息神经算子科研工作台",
        lifespan=_lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origin_regex=r"^(https?://(localhost|127\.0\.0\.1)(:\d+)?|file://.*|app://.*|null)$",
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.state.web_settings = settings
    app.state.db = AppDatabase(settings.app_db_path)
    app.state.approval_broker = ApprovalBroker()
    app.state.options_broker = UserOptionsBroker()
    app.state.custom_runner = custom_runner
    app.state.active_runs = {}
    app.state.event_loop = None
    app.state.mcp_servers = []
    app.state.mcp_statuses = []
    app.state.terminal_cwds = {}
    app.state.terminal_history = {}
    app.state._team_cache = None
    app.state._kernel_bootstrapped = False
    jobs.attach_background_job_runtime(app, logs_root=settings.data_dir / "jobs")

    def _bootstrap_kernel_once():
        from dynopt.config import get_settings
        from dynopt.knowledge import KnowledgeBase, set_default_knowledge_base
        from dynopt.memory import ResearchMemoryStore, set_default_memory_store
        from dynopt.sandbox import LocalCudaSandbox, set_default_sandbox
        from dynopt.tracing import enable_local_jsonl_tracing
        from dynopt.verifiers import set_default_verifier_runs_dir

        core = get_settings()
        if not app.state._kernel_bootstrapped:
            enable_local_jsonl_tracing(core)
            set_default_knowledge_base(KnowledgeBase.from_settings(core))
            set_default_memory_store(ResearchMemoryStore.from_settings(core))
            set_default_sandbox(LocalCudaSandbox.from_settings(core), templates_dir=core.project_root / "templates")
            set_default_verifier_runs_dir(core.resolved_runs_dir)
            app.state._kernel_bootstrapped = True
        return core

    def _get_or_build_team() -> ResearchTeam:
        if app.state._team_cache is None:
            core = _bootstrap_kernel_once()
            app.state._team_cache = build_research_team(
                settings=core,
                model_name=model_override,
                mcp_servers=list(getattr(app.state, "mcp_servers", []) or []),
            )
        return app.state._team_cache

    def _build_team_with_model(
        custom_model=None,
        custom_model_settings=None,
        *,
        mcp_servers=None,
        local_literature_only: bool = False,
        execution_mode: str = "standard",
        enabled_mcps=None,
    ) -> ResearchTeam:
        core = _bootstrap_kernel_once()
        resolved_mcps = (
            list(getattr(app.state, "mcp_servers", []) or [])
            if mcp_servers is None
            else list(mcp_servers)
        )
        return build_research_team(
            settings=core,
            model=custom_model,
            model_name=model_override if custom_model is None else None,
            model_settings=custom_model_settings,
            mcp_servers=resolved_mcps,
            local_literature_only=local_literature_only,
            execution_mode=execution_mode,  # type: ignore[arg-type]
            enabled_mcps=enabled_mcps,
        )

    app.state.get_or_build_team = _get_or_build_team
    app.state.build_team_with_model = _build_team_with_model

    # 注册全部 REST、SSE 与 Cherry Studio / OpenAI 兼容 /v1 路由
    app.include_router(auth.router)
    app.include_router(openai_compat.router)
    app.include_router(models.router)
    app.include_router(commands.router)
    app.include_router(uploads.router)
    app.include_router(workspace.router)
    app.include_router(terminal.router)
    app.include_router(browser.router)
    app.include_router(plugins.router)
    app.include_router(chats.router)
    app.include_router(jobs.router)
    app.include_router(approvals.router)
    app.include_router(knowledge.router)
    app.include_router(dashboard.router)

    @app.get("/api/health")
    def health() -> JSONResponse:
        return JSONResponse({"status": "ok", "service": "dynopt-master-web", "port": settings.port})

    if settings.static_dir.is_dir():
        app.mount("/static", StaticFiles(directory=str(settings.static_dir)), name="static")

    @app.get("/favicon.ico")
    def serve_favicon():
        ico_path = Path(settings.static_dir) / "logos" / "favicon.ico"
        if ico_path.is_file():
            return FileResponse(str(ico_path), media_type="image/x-icon", headers={"Cache-Control": "no-cache"})
        png_path = Path(settings.static_dir) / "logos" / "favicon-32.png"
        if png_path.is_file():
            return FileResponse(str(png_path), media_type="image/png", headers={"Cache-Control": "no-cache"})
        return JSONResponse(status_code=404, content={"detail": "favicon not found"})

    @app.get("/")
    def serve_index():
        # 优先提供现代 React + Vite 构建产物（static/dist/index.html），缺失时优雅回退旧版单文件
        dist_index = Path(settings.static_dir) / "dist" / "index.html"
        legacy_index = Path(settings.static_dir) / "index.html"
        target = dist_index if dist_index.is_file() else legacy_index
        if target.is_file():
            return FileResponse(
                str(target),
                media_type="text/html; charset=utf-8",
                headers={"Cache-Control": "no-store"},
            )
        return JSONResponse({"status": "ok", "message": "DynOpt-Master API is running (static/dist/index.html not found)."})

    return app


app = create_app(enable_mcp=True)
