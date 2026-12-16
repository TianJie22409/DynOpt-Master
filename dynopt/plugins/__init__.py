"""外接第三方 Agent 工具插件注册中心（支持 Codex / Qoder / 豆包工作 / Antigravity / DSH / Claude 与自定义插件）。"""

from dynopt.plugins.registry import (
    DEFAULT_PLUGINS_FILENAME,
    ExternalPluginConfig,
    PluginInvokeResult,
    PluginStatus,
    check_plugin_status,
    get_plugins_config_path,
    invoke_external_plugin,
    load_plugins_registry,
    save_plugins_registry,
    set_plugins_config_path,
)
from dynopt.plugins.tools import delegate_to_external_agent, list_external_agent_plugins

__all__ = [
    "DEFAULT_PLUGINS_FILENAME",
    "ExternalPluginConfig",
    "PluginStatus",
    "PluginInvokeResult",
    "get_plugins_config_path",
    "set_plugins_config_path",
    "load_plugins_registry",
    "save_plugins_registry",
    "check_plugin_status",
    "invoke_external_plugin",
    "list_external_agent_plugins",
    "delegate_to_external_agent",
]
