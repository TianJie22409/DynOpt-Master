"""第 0 关零 Token 隔离单元测试：覆盖三层配置优先级、回退逻辑、密钥脱敏与模型工厂。

工程铁律：
    - 全程使用 pytest `tmp_path` 与 `monkeypatch` 制造假环境，绝不读取真实 `E:\\agentlearning\\.env`；
    - 绝不发起真实网络请求，0 Token 消耗，毫秒级运行。
"""

from __future__ import annotations

from pathlib import Path

import pytest
from agents import OpenAIChatCompletionsModel

from dynopt.config import (
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_LLM_MODEL,
    DEFAULT_MINIMAX_BASE_URL,
    DEFAULT_SILICONFLOW_BASE_URL,
    clear_settings_cache,
    load_settings,
    mask_secret,
)
from dynopt.llm import MINIMAX_COMPAT_DEFAULTS, build_llm_model, build_openai_client

# 所有可能受本机终端环境干扰的变量名，测试前统一清空以保证 100% 可复现
_ENV_KEYS_TO_CLEAR = [
    "AGENT_ENV_FILE",
    "LLM_MODEL",
    "LLM_BASE_URL",
    "LLM_API_KEY",
    "MINIMAX_BASE_URL",
    "MINIMAX_API_KEY",
    "LLM_TIMEOUT_SECONDS",
    "LLM_MAX_RETRIES",
    "EMBEDDING_MODEL",
    "RERANK_MODEL",
    "EMBEDDING_BASE_URL",
    "EMBEDDING_API_KEY",
    "SILICONFLOW_BASE_URL",
    "SILICONFLOW_API_KEY",
    "SCIENCE_PYTHON",
    "DL_FRAMEWORK_DIR",
    "TEXLIVE_BIN_DIR",
    "DATA_DIR",
    "RUNS_DIR",
    "DISABLE_OPENAI_TRACING",
]


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """每个用例运行前清空相关环境变量与配置缓存，避免受到宿主环境污染。"""
    for key in _ENV_KEYS_TO_CLEAR:
        monkeypatch.delenv(key, raising=False)
    clear_settings_cache()
    yield
    clear_settings_cache()


def _write_env(path: Path, lines: list[str]) -> Path:
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_three_layer_priority_env_overrides_local_overrides_shared(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """验证核心铁律：终端环境变量 > 项目本地 .env > 共享 .env。"""
    shared_env = _write_env(
        tmp_path / "shared.env",
        [
            "LLM_MODEL=Shared-Model",
            "LLM_BASE_URL=https://shared.example.com/v1",
            "MINIMAX_API_KEY=sk-shared-minimax-key-0001",
            "LLM_MAX_RETRIES=5",
        ],
    )
    local_env = _write_env(
        tmp_path / ".env",
        [
            f"AGENT_ENV_FILE={shared_env}",
            "LLM_MODEL=MiniMax-M4",
            "LLM_BASE_URL=https://local.example.com/v1",
        ],
    )
    # 第 1 层终端环境变量只覆写 LLM_MODEL，其余项应分别来自第 2 层与第 3 层
    monkeypatch.setenv("LLM_MODEL", "DeepSeek-R1-Override")

    settings = load_settings(project_root=tmp_path, local_env_file=local_env)

    # 1. 终端环境变量胜出
    assert settings.llm_model == "DeepSeek-R1-Override"
    # 2. 项目本地 .env 覆盖共享 .env
    assert settings.resolved_llm_base_url == "https://local.example.com/v1"
    # 3. 共享 .env 提供兜底参数与密钥
    assert settings.resolved_llm_api_key == "sk-shared-minimax-key-0001"
    assert settings.llm_max_retries == 5
    # 4. 加载顺序记录准确（先共享后本地）
    assert settings.loaded_env_files == (shared_env, local_env)


def test_local_env_overrides_shared_when_os_env_absent(tmp_path: Path) -> None:
    """无终端环境变量时，项目本地 .env 应精准覆盖共享 .env 的同名字段。"""
    shared_env = _write_env(
        tmp_path / "shared.env",
        [
            "LLM_MODEL=Old-Shared-Model",
            "MINIMAX_BASE_URL=https://api.minimax.cn/v1",
            "MINIMAX_API_KEY=sk-fake-minimax-9999",
        ],
    )
    local_env = _write_env(
        tmp_path / ".env",
        [
            f"AGENT_ENV_FILE={shared_env}",
            "LLM_MODEL=MiniMax-M4",
        ],
    )

    settings = load_settings(project_root=tmp_path, local_env_file=local_env)

    assert settings.llm_model == "MiniMax-M4"
    assert settings.resolved_llm_base_url == "https://api.minimax.cn/v1"
    assert settings.resolved_llm_api_key == "sk-fake-minimax-9999"


def test_minimax_and_siliconflow_fallback_from_shared_env(tmp_path: Path) -> None:
    """验证主模型自动回退 MINIMAX_*，RAG 向量模型自动回退 SILICONFLOW_*。"""
    shared_env = _write_env(
        tmp_path / "shared.env",
        [
            "MINIMAX_BASE_URL=https://api.minimax.cn/v1",
            "MINIMAX_API_KEY=sk-minimax-shared-1234",
            "SILICONFLOW_BASE_URL=https://api.siliconflow.cn/v1",
            "SILICONFLOW_API_KEY=sk-siliconflow-shared-5678",
            "UNRELATED_OTHER_PROJECT_TOKEN=should_be_ignored",
        ],
    )
    local_env = _write_env(
        tmp_path / ".env",
        [
            f"AGENT_ENV_FILE={shared_env}",
        ],
    )

    settings = load_settings(project_root=tmp_path, local_env_file=local_env)

    assert settings.llm_model == DEFAULT_LLM_MODEL
    assert settings.resolved_llm_base_url == DEFAULT_MINIMAX_BASE_URL
    assert settings.resolved_llm_api_key == "sk-minimax-shared-1234"
    assert settings.embedding_model == DEFAULT_EMBEDDING_MODEL
    assert settings.resolved_embedding_base_url == DEFAULT_SILICONFLOW_BASE_URL
    assert settings.resolved_embedding_api_key == "sk-siliconflow-shared-5678"


def test_blank_values_in_local_env_fall_back_gracefully(tmp_path: Path) -> None:
    """若本地 .env 把可选字段写成了空串，应优雅回退而不把共享密钥冲掉。"""
    shared_env = _write_env(
        tmp_path / "shared.env",
        [
            "MINIMAX_API_KEY=sk-keep-me-8888",
            "SILICONFLOW_API_KEY=sk-sf-keep-7777",
        ],
    )
    local_env = _write_env(
        tmp_path / ".env",
        [
            f"AGENT_ENV_FILE={shared_env}",
            "LLM_MODEL=   ",
            "LLM_API_KEY=",
            "EMBEDDING_API_KEY=   ",
        ],
    )

    settings = load_settings(project_root=tmp_path, local_env_file=local_env)

    assert settings.llm_model == DEFAULT_LLM_MODEL
    assert settings.resolved_llm_api_key == "sk-keep-me-8888"
    assert settings.resolved_embedding_api_key == "sk-sf-keep-7777"


def test_missing_shared_env_file_does_not_crash(tmp_path: Path) -> None:
    """外部开源用户本机没有共享 .env 时，系统不应报错，仍可正常使用本地 .env。"""
    missing_shared = tmp_path / "does_not_exist.env"
    local_env = _write_env(
        tmp_path / ".env",
        [
            f"AGENT_ENV_FILE={missing_shared}",
            "LLM_API_KEY=sk-local-only-key-4321",
        ],
    )

    settings = load_settings(project_root=tmp_path, local_env_file=local_env)

    assert settings.loaded_env_files == (local_env,)
    assert settings.resolved_llm_api_key == "sk-local-only-key-4321"
    assert settings.resolved_llm_base_url == DEFAULT_MINIMAX_BASE_URL


def test_secrets_are_masked_in_repr_and_safe_summary(tmp_path: Path) -> None:
    """安全防线：无论直接打印对象还是调用 safe_summary()，绝不可泄漏明文 API Key。"""
    raw_llm_key = "sk-super-secret-minimax-998877"
    raw_emb_key = "sk-super-secret-silicon-112233"
    local_env = _write_env(
        tmp_path / ".env",
        [
            "AGENT_ENV_FILE=",
            f"LLM_API_KEY={raw_llm_key}",
            f"EMBEDDING_API_KEY={raw_emb_key}",
        ],
    )

    settings = load_settings(project_root=tmp_path, local_env_file=local_env)
    summary = settings.safe_summary()

    assert raw_llm_key not in repr(settings)
    assert raw_emb_key not in repr(settings)
    assert raw_llm_key not in str(summary)
    assert raw_emb_key not in str(summary)
    assert summary["llm_api_key"] == "sk-s****8877"
    assert summary["embedding_api_key"] == "sk-s****2233"
    assert mask_secret(None) == "<未配置>"
    assert mask_secret("short") == "*****"


def test_relative_dirs_resolve_against_project_root(tmp_path: Path) -> None:
    """验证相对路径 data/runs 会自动锚定到 project_root，不污染外部目录。"""
    settings = load_settings(
        project_root=tmp_path,
        local_env_file=None,
        shared_env_file=None,
    )

    assert settings.resolved_data_dir == (tmp_path / "data").resolve()
    assert settings.resolved_runs_dir == (tmp_path / "runs").resolve()


def test_build_llm_model_creates_chat_completions_model_and_disables_tracing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """验证模型工厂构建 OpenAIChatCompletionsModel、支持模型覆写并关闭云端 Tracing。"""
    tracing_calls: list[bool] = []
    monkeypatch.setattr("dynopt.llm.set_tracing_disabled", tracing_calls.append)

    local_env = _write_env(
        tmp_path / ".env",
        [
            "AGENT_ENV_FILE=",
            "LLM_MODEL=MiniMax-M4",
            "LLM_BASE_URL=https://api.minimax.cn/v1",
            "LLM_API_KEY=sk-unit-test-fake-key-0000",
            "DISABLE_OPENAI_TRACING=true",
        ],
    )
    settings = load_settings(project_root=tmp_path, local_env_file=local_env)

    # 默认构造
    model = build_llm_model(settings)
    assert isinstance(model, OpenAIChatCompletionsModel)
    assert model.model == "MiniMax-M4"
    assert str(model._client.base_url).rstrip("/") == "https://api.minimax.cn/v1"
    assert tracing_calls == [True]

    # 按需覆写模型名（用于后续多模型横评）
    override_model = build_llm_model(settings, model_name="MiniMax-M3.1-Flash")
    assert override_model.model == "MiniMax-M3.1-Flash"
    assert tracing_calls == [True, True]

    # 校验 MiniMax 兼容基线常量
    assert MINIMAX_COMPAT_DEFAULTS == {
        "strict_mode": False,
        "strict_json_schema": False,
        "convert_schemas_to_strict": False,
    }


def test_build_openai_client_raises_clear_error_when_api_key_missing(tmp_path: Path) -> None:
    """未配置任何 API Key 时，工厂应抛出带中文排查指引的 ValueError。"""
    settings = load_settings(
        project_root=tmp_path,
        local_env_file=None,
        shared_env_file=None,
    )

    with pytest.raises(ValueError, match="未检测到可用的主对话模型 API Key"):
        build_openai_client(settings)
