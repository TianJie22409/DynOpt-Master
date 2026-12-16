"""Web 外壳专属配置中心（与核心内核 dynopt/config.py 严格解耦）。

铁律：
    - 核心内核 `dynopt/` 严禁导入本文件或任何 Web 依赖；
    - Web 端口、会话签名密钥、用户与会话 SQLite 数据库路径均收敛于此。
"""

from __future__ import annotations

import os
import secrets
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field

from dynopt.config import get_settings


class WebSettings(BaseModel):
    """FastAPI Web 科研工作台运行时配置。"""

    host: str = Field(default="127.0.0.1")
    port: int = Field(default=8002)
    app_db_path: Path
    runs_dir: Path
    data_dir: Path
    papers_upload_dir: Path
    uploads_dir: Optional[Path] = None
    browser_shots_dir: Optional[Path] = None
    default_workspace_root: Optional[Path] = None
    static_dir: Path
    session_secret: str
    cookie_name: str = "dynopt_session"
    session_ttl_seconds: int = 86400 * 7
    require_auth: bool = Field(
        default=True,
        description="是否要求账号密码登录；个人本机桌面/Web 入口在 build_default_web_settings() 中默认 False 免密直进，可通过 DYNOPT_REQUIRE_AUTH=1 重新开启",
    )
    max_upload_mb: int = 50
    openai_bridge_api_key: str = Field(default="", description="可选：给 Cherry Studio / Open WebUI 等外部 OpenAI 客户端校验的 API Key，留空则本地免密放行")

    @property
    def resolved_uploads_dir(self) -> Path:
        return (self.uploads_dir or (self.data_dir / "uploads")).resolve()

    @property
    def resolved_browser_shots_dir(self) -> Path:
        return (self.browser_shots_dir or (self.data_dir / "browser_shots")).resolve()

    @property
    def resolved_default_workspace(self) -> Path:
        if self.default_workspace_root is not None:
            return self.default_workspace_root.resolve()
        return get_settings().project_root.resolve()


def build_default_web_settings() -> WebSettings:
    """从核心 Settings 派生默认目录路径，同时仅由 Web 侧管理端口、密钥与 app.sqlite。"""
    core = get_settings()
    data_dir = core.resolved_data_dir
    runs_dir = core.resolved_runs_dir
    secret = os.environ.get("DYNOPT_WEB_SECRET") or secrets.token_hex(32)
    require_auth = os.environ.get("DYNOPT_REQUIRE_AUTH", "0").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }
    return WebSettings(
        host=os.environ.get("DYNOPT_WEB_HOST", "127.0.0.1"),
        port=int(os.environ.get("DYNOPT_WEB_PORT", "8002")),
        app_db_path=(data_dir / "app.sqlite").resolve(),
        runs_dir=runs_dir.resolve(),
        data_dir=data_dir.resolve(),
        papers_upload_dir=(data_dir / "papers").resolve(),
        uploads_dir=(data_dir / "uploads").resolve(),
        browser_shots_dir=(data_dir / "browser_shots").resolve(),
        default_workspace_root=core.project_root.resolve(),
        static_dir=(core.project_root / "static").resolve(),
        session_secret=secret,
        require_auth=require_auth,
        openai_bridge_api_key=os.environ.get("DYNOPT_API_KEY", "").strip(),
    )
