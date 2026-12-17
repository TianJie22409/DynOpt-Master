"""DynOpt-Master 三层配置中心（第 0 关核心地基）。

设计思想（实验室温控参数类比）：
    1. 最高优先级（第 1 层）：终端/系统环境变量 `os.environ`
       —— 相当于实验员在控制台临时旋钮微调（例如跑多模型横评时临时切模型），无需改文件。
    2. 中间优先级（第 2 层）：项目本地 `.env`（`01DynOpt-Master/.env`）
       —— 相当于本课题专属实验手册，约定本项目默认使用 `MiniMax-M4` 与本机工具链路径。
    3. 基础优先级（第 3 层）：共享密钥文件 `AGENT_ENV_FILE`（默认自动查找父目录 `../.env`）
       —— 相当于实验室公共台账，集中存放多项目共用的 API Key，避免到处复制密钥。

安全与解耦铁律：
    - 所有 API Key 均采用 Pydantic `SecretStr` 封装，直接 `print(settings)` 或打日志不会泄漏明文。
    - 严禁把 FastAPI/Web 端口、Cookie 等外壳配置塞进本模块。
"""

from __future__ import annotations

import os
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any

from dotenv import dotenv_values
from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# 默认项目根目录：dynopt/config.py 的上两级即项目根
DEFAULT_PROJECT_ROOT = Path(__file__).resolve().parent.parent

# 默认第 3 层共享密钥文件路径（自动定位上级工作目录中的 .env，无硬编码私人路径）
DEFAULT_SHARED_ENV_FILE = DEFAULT_PROJECT_ROOT.parent / ".env"

# 默认模型与兼容接口地址常量
DEFAULT_LLM_MODEL = "MiniMax-M4"
DEFAULT_MINIMAX_BASE_URL = "https://api.minimax.cn/v1"
DEFAULT_EMBEDDING_MODEL = "BAAI/bge-m3"
DEFAULT_RERANK_MODEL = "BAAI/bge-reranker-v2-m3"
DEFAULT_SILICONFLOW_BASE_URL = "https://api.siliconflow.cn/v1"

# 内部哨兵值：用于区分调用方“未传参数”与“显式传入 None（禁用共享文件）”
_UNSET: Any = object()


def mask_secret(value: str | SecretStr | None) -> str:
    """将密钥安全脱敏为可读摘要，严禁在日志或终端打印明文。

    例如：`sk-abcdefgh1234` -> `sk-a****1234`。
    """
    if value is None:
        return "<未配置>"
    raw = value.get_secret_value() if isinstance(value, SecretStr) else value
    cleaned = raw.strip()
    if not cleaned:
        return "<未配置>"
    if len(cleaned) <= 8:
        return "*" * len(cleaned)
    return f"{cleaned[:4]}****{cleaned[-4:]}"


class Settings(BaseSettings):
    """DynOpt-Master 核心内核强类型配置对象。"""

    # extra="ignore" 非常关键：共享 .env 中通常还存放了其他项目的环境变量，必须宽容忽略
    model_config = SettingsConfigDict(
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # ---------- 运行期元信息（不从环境变量覆盖，由 load_settings 注入） ----------
    project_root: Path = Field(default=DEFAULT_PROJECT_ROOT, exclude=True)
    loaded_env_files: tuple[Path, ...] = Field(default=(), exclude=True)

    # ---------- 三层配置入口 ----------
    agent_env_file: str | None = Field(
        default=str(DEFAULT_SHARED_ENV_FILE),
        description="第 3 层共享密钥文件路径，留空表示不加载共享文件",
    )

    # ---------- 主对话模型配置（支持 LLM_* 优先、MINIMAX_* 自动回退） ----------
    llm_model: str = Field(
        default=DEFAULT_LLM_MODEL,
        description="主对话大模型名称（默认 MiniMax-M4）",
    )
    llm_base_url: str | None = Field(
        default=None,
        description="显式指定主对话模型 OpenAI 兼容 Base URL；留空时回退 MINIMAX_BASE_URL",
    )
    llm_api_key: SecretStr | None = Field(
        default=None,
        description="显式指定主对话模型 API Key；留空时回退 MINIMAX_API_KEY",
    )
    minimax_base_url: str | None = Field(
        default=None,
        description="共享 .env 中的 MiniMax Base URL 回退项",
    )
    minimax_api_key: SecretStr | None = Field(
        default=None,
        description="共享 .env 中的 MiniMax API Key 回退项",
    )
    llm_timeout_seconds: float = Field(
        default=120.0,
        gt=0.0,
        description="单次大模型请求超时时间（秒）",
    )
    llm_max_retries: int = Field(
        default=2,
        ge=0,
        description="大模型客户端网络瞬断自动重试次数",
    )

    # ---------- RAG 向量与重排配置（支持 EMBEDDING_* 优先、SILICONFLOW_* 自动回退） ----------
    embedding_model: str = Field(
        default=DEFAULT_EMBEDDING_MODEL,
        description="文献向量化模型（默认 BAAI/bge-m3，1024 维）",
    )
    rerank_model: str = Field(
        default=DEFAULT_RERANK_MODEL,
        description="文献精排模型（默认 BAAI/bge-reranker-v2-m3）",
    )
    embedding_base_url: str | None = Field(
        default=None,
        description="显式指定 Embedding/Rerank 服务 Base URL；留空时回退 SILICONFLOW_BASE_URL",
    )
    embedding_api_key: SecretStr | None = Field(
        default=None,
        description="显式指定 Embedding/Rerank API Key；留空时回退 SILICONFLOW_API_KEY",
    )
    siliconflow_base_url: str | None = Field(
        default=None,
        description="共享 .env 中的硅基流动 Base URL 回退项",
    )
    siliconflow_api_key: SecretStr | None = Field(
        default=None,
        description="共享 .env 中的硅基流动 API Key 回退项",
    )

    # ---------- 出版商官方文献 API（校园网订阅合法检索与全文 XML 入库） ----------
    elsevier_api_key: SecretStr | None = Field(
        default=None,
        description="Elsevier ScienceDirect / Scopus 官方 API Key（https://dev.elsevier.com/）",
    )
    elsevier_insttoken: SecretStr | None = Field(
        default=None,
        description="可选：Elsevier 机构令牌（X-ELS-Insttoken，校园网 IP 外访问时使用）",
    )

    # ---------- 本机科研算力与外部工具链路径 ----------
    science_python: Path = Field(
        default_factory=lambda: Path(sys.executable),
        description="具备 CUDA 算力的科学计算 Python 解释器路径（默认使用当前解释器，可在 .env 指定）",
    )
    dl_framework_dir: Path = Field(
        default_factory=lambda: Path.home() / ".agents" / "skills" / "dl_framework",
        description="学术框架图技能库只读挂载目录（零拷贝，默认 ~/.agents/skills/dl_framework）",
    )
    texlive_bin_dir: Path = Field(
        default=Path(r"D:\texlive\2026\bin\windows"),
        description="本机 TeX Live 可执行文件目录（pdflatex/latexmk/bibtex，可在 .env 指定）",
    )

    # ---------- 本地数据与任务产物目录 ----------
    data_dir: Path = Field(
        default=Path("data"),
        description="本地持久化数据目录（相对 project_root 或绝对路径）",
    )
    runs_dir: Path = Field(
        default=Path("runs"),
        description="每次求解落盘产物目录（相对 project_root 或绝对路径）",
    )

    # ---------- 本机跨工作目录只读访问配置 ----------
    allow_global_local_read: bool = Field(
        default=True,
        description="是否允许 Agent 只读读取本机跨工作目录的本地文件（默认开启，始终拦截密钥与系统敏感目录）",
    )
    local_read_allowed_dirs: str = Field(
        default="",
        description="可选：额外允许跨工作区只读访问的本机目录白名单（多目录用分号 ; 分隔）；留空且开启全局读取时放行本机全部非敏感目录",
    )

    # ---------- 可观测性控制 ----------
    disable_openai_tracing: bool = Field(
        default=True,
        description="是否关闭 OpenAI Agents SDK 默认的云端 Tracing 上报",
    )

    # ---------- 字段清洗校验器：将 .env 中留空的字符串优雅转为 None 或默认值 ----------
    @field_validator(
        "agent_env_file",
        "llm_base_url",
        "llm_api_key",
        "minimax_base_url",
        "minimax_api_key",
        "embedding_base_url",
        "embedding_api_key",
        "siliconflow_base_url",
        "siliconflow_api_key",
        "elsevier_api_key",
        "elsevier_insttoken",
        mode="before",
    )
    @classmethod
    def _blank_to_none(cls, value: Any) -> Any:
        if isinstance(value, str):
            stripped = value.strip()
            return stripped if stripped else None
        if isinstance(value, SecretStr):
            stripped = value.get_secret_value().strip()
            return SecretStr(stripped) if stripped else None
        return value

    @field_validator("llm_model", mode="before")
    @classmethod
    def _fallback_llm_model(cls, value: Any) -> Any:
        if value is None or (isinstance(value, str) and not value.strip()):
            return DEFAULT_LLM_MODEL
        return value.strip() if isinstance(value, str) else value

    @field_validator("embedding_model", mode="before")
    @classmethod
    def _fallback_embedding_model(cls, value: Any) -> Any:
        if value is None or (isinstance(value, str) and not value.strip()):
            return DEFAULT_EMBEDDING_MODEL
        return value.strip() if isinstance(value, str) else value

    @field_validator("dl_framework_dir", mode="before")
    @classmethod
    def _expand_dl_framework_dir(cls, value: Any) -> Any:
        if isinstance(value, str):
            cleaned = value.strip()
            if not cleaned:
                return Path.home() / ".agents" / "skills" / "dl_framework"
            return Path(cleaned).expanduser()
        if isinstance(value, Path):
            return value.expanduser()
        return value

    @field_validator("rerank_model", mode="before")
    @classmethod
    def _fallback_rerank_model(cls, value: Any) -> Any:
        if value is None or (isinstance(value, str) and not value.strip()):
            return DEFAULT_RERANK_MODEL
        return value.strip() if isinstance(value, str) else value

    # ---------- 解析后的真实有效配置属性（带清晰回退链） ----------
    @property
    def resolved_llm_base_url(self) -> str:
        """主对话接口地址：LLM_BASE_URL > MINIMAX_BASE_URL > 默认 MiniMax 官方地址。"""
        return self.llm_base_url or self.minimax_base_url or DEFAULT_MINIMAX_BASE_URL

    @property
    def resolved_elsevier_api_key(self) -> str | None:
        return self.elsevier_api_key.get_secret_value() if self.elsevier_api_key is not None else None

    @property
    def resolved_elsevier_insttoken(self) -> str | None:
        return self.elsevier_insttoken.get_secret_value() if self.elsevier_insttoken is not None else None

    @property
    def resolved_llm_api_key(self) -> str | None:
        """主对话密钥明文（仅限构造客户端内部使用，禁止打印）：LLM_API_KEY > MINIMAX_API_KEY。"""
        secret = self.llm_api_key or self.minimax_api_key
        return secret.get_secret_value() if secret is not None else None

    @property
    def resolved_embedding_base_url(self) -> str:
        """RAG 向量接口地址：EMBEDDING_BASE_URL > SILICONFLOW_BASE_URL > 默认硅基流动地址。"""
        return (
            self.embedding_base_url
            or self.siliconflow_base_url
            or DEFAULT_SILICONFLOW_BASE_URL
        )

    @property
    def resolved_embedding_api_key(self) -> str | None:
        """RAG 向量密钥明文（仅限请求客户端内部使用）：EMBEDDING_API_KEY > SILICONFLOW_API_KEY。"""
        secret = self.embedding_api_key or self.siliconflow_api_key
        return secret.get_secret_value() if secret is not None else None

    @property
    def resolved_data_dir(self) -> Path:
        """解析后的本地数据目录绝对路径。"""
        return (
            self.data_dir
            if self.data_dir.is_absolute()
            else (self.project_root / self.data_dir).resolve()
        )

    @property
    def resolved_runs_dir(self) -> Path:
        """解析后的任务运行产物目录绝对路径。"""
        return (
            self.runs_dir
            if self.runs_dir.is_absolute()
            else (self.project_root / self.runs_dir).resolve()
        )

    @property
    def resolved_local_read_allowed_dirs(self) -> tuple[Path, ...]:
        """解析显式配置的额外跨工作区只读目录白名单（多目录用分号或换行分隔）。"""
        raw = (self.local_read_allowed_dirs or "").strip()
        if not raw:
            return ()
        roots: list[Path] = []
        seen: set[str] = set()
        for part in raw.replace("\r", "\n").replace(";", "\n").split("\n"):
            item = part.strip().strip('"').strip("'")
            if not item:
                continue
            resolved = Path(item).expanduser().resolve()
            key = str(resolved).lower()
            if key not in seen:
                seen.add(key)
                roots.append(resolved)
        return tuple(roots)

    def safe_summary(self) -> dict[str, Any]:
        """返回可安全打印到终端或日志的配置摘要（全部密钥已脱敏）。"""
        return {
            "project_root": str(self.project_root),
            "loaded_env_files": [str(p) for p in self.loaded_env_files],
            "llm_model": self.llm_model,
            "llm_base_url": self.resolved_llm_base_url,
            "llm_api_key": mask_secret(self.resolved_llm_api_key),
            "embedding_model": self.embedding_model,
            "rerank_model": self.rerank_model,
            "embedding_base_url": self.resolved_embedding_base_url,
            "embedding_api_key": mask_secret(self.resolved_embedding_api_key),
            "science_python": str(self.science_python),
            "dl_framework_dir": str(self.dl_framework_dir),
            "texlive_bin_dir": str(self.texlive_bin_dir),
            "data_dir": str(self.resolved_data_dir),
            "runs_dir": str(self.resolved_runs_dir),
            "allow_global_local_read": self.allow_global_local_read,
            "local_read_allowed_dirs": [str(p) for p in self.resolved_local_read_allowed_dirs],
            "disable_openai_tracing": self.disable_openai_tracing,
        }


def _resolve_shared_env_path(
    local_env_path: Path | None,
    explicit_shared_env_file: Path | str | None,
) -> Path | None:
    """按三层优先级确定第 3 层共享 `.env` 文件路径。

    判定顺序：
        1. 函数显式传参 `explicit_shared_env_file`（主要用于单元测试隔离）
        2. 终端环境变量 `os.environ["AGENT_ENV_FILE"]`（若显式设为空串则禁用共享文件）
        3. 项目本地 `.env` 中的 `AGENT_ENV_FILE`
        4. 默认值 `DEFAULT_SHARED_ENV_FILE`（上级工作目录 `../.env`）
    """
    if explicit_shared_env_file is not _UNSET:
        if explicit_shared_env_file is None:
            return None
        text = str(explicit_shared_env_file).strip()
        return Path(text) if text else None

    # 终端环境变量优先
    if "AGENT_ENV_FILE" in os.environ:
        env_val = os.environ["AGENT_ENV_FILE"].strip()
        return Path(env_val) if env_val else None

    # 其次读取项目本地 .env 中的 AGENT_ENV_FILE
    if local_env_path is not None and local_env_path.is_file():
        local_values = dotenv_values(local_env_path, encoding="utf-8")
        if "AGENT_ENV_FILE" in local_values:
            raw_val = (local_values.get("AGENT_ENV_FILE") or "").strip()
            return Path(raw_val) if raw_val else None

    return DEFAULT_SHARED_ENV_FILE


def load_settings(
    *,
    project_root: Path | str | None = None,
    local_env_file: Path | str | None = _UNSET,
    shared_env_file: Path | str | None = _UNSET,
) -> Settings:
    """按「终端环境变量 > 项目本地 .env > 共享 .env」三层优先级构建配置对象。

    参数说明（均为可选，主要用于零 Token 单元测试注入临时目录）：
        project_root: 项目根目录，默认为 `01DynOpt-Master/`。
        local_env_file: 指定项目本地 `.env` 路径；传 `None` 表示跳过本地文件。
        shared_env_file: 指定共享 `.env` 路径；传 `None` 表示跳过共享文件。
    """
    resolved_root = (
        Path(project_root).resolve()
        if project_root is not None
        else DEFAULT_PROJECT_ROOT
    )

    if local_env_file is _UNSET:
        local_path: Path | None = resolved_root / ".env"
    elif local_env_file is None:
        local_path = None
    else:
        local_path = Path(local_env_file)

    shared_path = _resolve_shared_env_path(local_path, shared_env_file)

    # pydantic-settings 规则：env_file 元组中靠后的文件覆盖靠前的文件，
    # 而操作系统环境变量 os.environ 始终拥有最高优先级。
    # 因此按 [共享 .env, 本地 .env] 顺序传入，即可严格实现三层优先级！
    env_files_to_load: list[Path] = []
    if shared_path is not None and shared_path.is_file():
        env_files_to_load.append(shared_path)
    if local_path is not None and local_path.is_file():
        # 避免共享路径与本地路径恰好指向同一个文件时重复读取
        if not env_files_to_load or local_path.resolve() != env_files_to_load[0].resolve():
            env_files_to_load.append(local_path)

    return Settings(
        _env_file=tuple(env_files_to_load) if env_files_to_load else None,
        project_root=resolved_root,
        loaded_env_files=tuple(env_files_to_load),
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """获取进程级缓存的全局配置单例（避免重复解析磁盘上的 .env 文件）。"""
    return load_settings()


def clear_settings_cache() -> None:
    """清空全局配置缓存（常用于测试切换环境变量后重新加载）。"""
    get_settings.cache_clear()
