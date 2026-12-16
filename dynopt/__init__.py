"""DynOpt-Master 核心内核包。

架构铁律：
    dynopt/ 是纯科研智能体内核，独立支撑 CLI 与批量 Benchmark 评测，
    严禁在此包中引入任何 FastAPI / Web 外壳依赖。
"""

from dynopt.config import Settings, clear_settings_cache, get_settings, load_settings
from dynopt.llm import build_llm_model, build_openai_client, configure_tracing

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "Settings",
    "load_settings",
    "get_settings",
    "clear_settings_cache",
    "configure_tracing",
    "build_openai_client",
    "build_llm_model",
]
