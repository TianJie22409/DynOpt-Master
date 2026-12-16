"""DynOpt-Master 多模型工厂与 MiniMax 兼容层（第 0 关核心模块）。

为什么不能直接用 OpenAI Agents SDK 默认的 `model="MiniMax-M4"` 字符串？
    1. SDK 默认会把字符串模型名走 OpenAI 较新的 **Responses API**（`/v1/responses`），
       但 MiniMax / DeepSeek / GLM 等绝大多数国产模型目前兼容的是经典的
       **Chat Completions API**（`/v1/chat/completions`）。
    2. 本模块用 `AsyncOpenAI`（替换 `base_url` 和 `api_key`）+ `OpenAIChatCompletionsModel`
       统一封装“大模型底座”，就像给所有科研 Agent 统一配上了 USB-C 标准接口：
       后续无论是日常科研还是第 15 关 60 题多模型横评，只需改一行 `LLM_MODEL`（和对应 Key），
       7 个科研 Agent 的业务代码一行都不用改。

MiniMax / 国产模型兼容铁律（全项目通用）：
    - 协议固定：`OpenAIChatCompletionsModel` + `AsyncOpenAI`；
    - 后续所有 `@function_tool` 必设 `strict_mode=False`；
    - 后续所有 `as_tool()` / `handoff()` 必设 `strict_json_schema = False`，
      且 `handoff` 工具名必须为纯英文 ASCII；
    - 默认关闭 OpenAI 云端 Tracing，防止无 OpenAI Key 时刷屏报错或上传科研轨迹。
"""

from __future__ import annotations

import contextvars
import dataclasses
from typing import Any, AsyncIterator, Literal, Optional
from urllib.parse import urlparse

from agents import (
    Agent,
    Model,
    OpenAIChatCompletionsModel,
    OpenAIResponsesModel,
    Runner,
    set_tracing_disabled,
)
from openai import AsyncOpenAI
from openai.types.responses.response import IncompleteDetails

from dynopt.config import Settings, get_settings

# 记录给后续关卡（工具、多智能体、MCP）复用的 MiniMax 兼容基线常量
MINIMAX_COMPAT_DEFAULTS: dict[str, bool] = {
    "strict_mode": False,
    "strict_json_schema": False,
    "convert_schemas_to_strict": False,
}

# 协程隔离槽：在流式 Chat Completions 期间捕获原始 finish_reason，弥补 SDK 吞掉“带部分正文时的 length 截断”问题
_STREAM_FINISH_REASON_BOX: contextvars.ContextVar[Optional[dict[str, Optional[str]]]] = contextvars.ContextVar(
    "_STREAM_FINISH_REASON_BOX", default=None
)


class _FinishReasonSpyStream:
    """零拷贝异步流代理：透传全部原始 chunk 与底层流属性，同时记录最后一个非空 finish_reason。"""

    def __init__(self, inner: Any, state_box: dict[str, Optional[str]]) -> None:
        self._inner = inner
        self._state_box = state_box

    def __aiter__(self) -> AsyncIterator[Any]:
        return self._iterate()

    async def _iterate(self) -> AsyncIterator[Any]:
        async for chunk in self._inner:
            choices = getattr(chunk, "choices", None)
            if choices:
                fr = getattr(choices[0], "finish_reason", None)
                if fr:
                    self._state_box["finish_reason"] = str(fr)
            yield chunk

    async def aclose(self) -> None:
        if hasattr(self._inner, "aclose"):
            await self._inner.aclose()
        elif hasattr(self._inner, "close"):
            res = self._inner.close()
            if hasattr(res, "__await__"):
                await res

    async def close(self) -> None:
        await self.aclose()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


class ResilientChatCompletionsModel(OpenAIChatCompletionsModel):
    """增强版 Chat Completions 兼容模型：
    1. 当流式回答中途因 finish_reason='length' 被截断时，显式在终端 Response 上标记
       status='incomplete' 与 incomplete_details(reason='max_output_tokens')，
       使上层 DynOptRunner 能精准触发无缝续写而不静默吐半截回答；
    2. 针对 OpenAI 官方端点上的 o1/o3/o4/gpt-5 推理模型走 Chat Completions 时，
       自动将 max_tokens 转为 max_completion_tokens，避免触发 HTTP 400。
    """

    def _needs_max_completion_tokens(self) -> bool:
        model_leaf = str(getattr(self, "model", "") or "").strip().lower().rsplit("/", 1)[-1]
        if not any(model_leaf.startswith(pfx) for pfx in ("o1", "o3", "o4", "gpt-5")):
            return False
        client = getattr(self, "_client", None)
        base_url = str(getattr(client, "base_url", "") or "").strip().lower()
        host = (urlparse(base_url).hostname or "").lower() if base_url else ""
        return host == "api.openai.com" or host.endswith(".openai.azure.com")

    async def _fetch_response(self, *args: Any, **kwargs: Any) -> Any:
        # 对 OpenAI 官方 o1/o3/o4/gpt-5 走 Chat Completions 协议时，安全转换 max_tokens -> max_completion_tokens
        if self._needs_max_completion_tokens():
            ms_idx = 2  # (system_instructions, input, model_settings, ...)
            ms = kwargs.get("model_settings") if "model_settings" in kwargs else (args[ms_idx] if len(args) > ms_idx else None)
            if ms is not None and getattr(ms, "max_tokens", None) is not None:
                extra_args = dict(getattr(ms, "extra_args", None) or {})
                if "max_completion_tokens" not in extra_args:
                    extra_args["max_completion_tokens"] = int(ms.max_tokens)
                patched_ms = dataclasses.replace(ms, max_tokens=None, extra_args=extra_args)
                if "model_settings" in kwargs:
                    kwargs = dict(kwargs)
                    kwargs["model_settings"] = patched_ms
                else:
                    args_list = list(args)
                    args_list[ms_idx] = patched_ms
                    args = tuple(args_list)

        res = await super()._fetch_response(*args, **kwargs)
        is_stream = bool(kwargs.get("stream", False))
        if is_stream and isinstance(res, tuple) and len(res) == 2:
            box = _STREAM_FINISH_REASON_BOX.get()
            if box is not None:
                response, raw_stream = res
                return response, _FinishReasonSpyStream(raw_stream, box)
        return res

    async def stream_response(self, *args: Any, **kwargs: Any) -> AsyncIterator[Any]:
        box: dict[str, Optional[str]] = {"finish_reason": None}
        token = _STREAM_FINISH_REASON_BOX.set(box)
        try:
            async for event in super().stream_response(*args, **kwargs):
                if getattr(event, "type", None) == "response.completed" and box.get("finish_reason") == "length":
                    resp = getattr(event, "response", None)
                    if resp is not None:
                        try:
                            resp.status = "incomplete"
                            resp.incomplete_details = IncompleteDetails(reason="max_output_tokens")
                        except Exception:
                            pass
                yield event
        finally:
            _STREAM_FINISH_REASON_BOX.reset(token)


def configure_tracing(settings: Settings | None = None) -> bool:
    """根据配置管理 OpenAI Agents SDK 追踪模式。

    说明：
        - 若已通过 `dynopt.tracing.enable_local_jsonl_tracing()` 启用本地 JSONL 处理器，
          则保持启用本地落盘（不向 OpenAI 云端发送任何数据）；
        - 否则按 `DISABLE_OPENAI_TRACING=true` 显式禁用云端上报，避免无 OpenAI Key 时刷屏警告。

    返回值：
        bool: 当前是否已禁用 OpenAI 云端 Tracing。
    """
    from dynopt.tracing import get_active_tracing_processor

    if get_active_tracing_processor() is not None:
        # 已替换为纯本地 JSONL 处理器，不再重新关闭 tracing
        return False

    cfg = settings or get_settings()
    set_tracing_disabled(cfg.disable_openai_tracing)
    return cfg.disable_openai_tracing


def build_openai_client(
    settings: Settings | None = None,
    *,
    base_url: str | None = None,
    api_key: str | None = None,
    timeout: float | None = None,
    max_retries: int | None = None,
) -> AsyncOpenAI:
    """构造指向 OpenAI 兼容端点（默认 MiniMax）的异步客户端 `AsyncOpenAI`。"""
    cfg = settings or get_settings()
    resolved_base_url = (base_url or cfg.resolved_llm_base_url).strip()
    resolved_api_key = api_key if api_key is not None else cfg.resolved_llm_api_key

    if not resolved_api_key or not resolved_api_key.strip():
        raise ValueError(
            "未检测到可用的主对话模型 API Key！\n"
            "请检查以下任一配置层：\n"
            "  1. 终端环境变量：LLM_API_KEY 或 MINIMAX_API_KEY\n"
            "  2. 项目本地 .env：LLM_API_KEY\n"
            f"  3. 共享密钥文件：{cfg.agent_env_file or '<已禁用>'} 中的 MINIMAX_API_KEY"
        )

    return AsyncOpenAI(
        api_key=resolved_api_key.strip(),
        base_url=resolved_base_url,
        timeout=timeout if timeout is not None else cfg.llm_timeout_seconds,
        max_retries=max_retries if max_retries is not None else cfg.llm_max_retries,
    )


def build_llm_model(
    settings: Settings | None = None,
    *,
    model_name: str | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
    client: AsyncOpenAI | None = None,
    protocol: Literal["chat_completions", "responses"] = "chat_completions",
) -> Model:
    """构造可供 OpenAI Agents SDK `Agent(model=...)` 直接使用的兼容模型实例。

    支持 `chat_completions`（默认，兼容 MiniMax / DeepSeek / GLM / 硅基流动 / 豆包等全部国产模型）
    与 `responses`（OpenAI Responses API）双协议切换。
    """
    cfg = settings or get_settings()
    # 每次构建模型前统一同步云端 Tracing 开关，杜绝漏关导致的警告刷屏
    configure_tracing(cfg)

    resolved_model_name = (model_name or cfg.llm_model).strip()
    openai_client = client or build_openai_client(
        cfg,
        base_url=base_url,
        api_key=api_key,
    )

    if protocol == "responses":
        return OpenAIResponsesModel(
            model=resolved_model_name,
            openai_client=openai_client,
        )

    return ResilientChatCompletionsModel(
        model=resolved_model_name,
        openai_client=openai_client,
    )


async def run_minimal_smoke_chat(
    prompt: str = "请用一句话通俗解释什么是线性二次调节器（LQR），不超过50字。",
    *,
    settings: Settings | None = None,
    model_name: str | None = None,
) -> str:
    """使用 OpenAI Agents SDK 发起一轮最小真实对话，用于第 0 关连通性验收。"""
    cfg = settings or get_settings()
    model = build_llm_model(cfg, model_name=model_name)

    agent = Agent(
        name="DynOptSmokeAgent",
        instructions="你是 DynOpt-Master 科研智能体助手，请用简洁、准确的中文回答用户问题。",
        model=model,
    )
    result = await Runner.run(agent, prompt)
    return str(result.final_output).strip()
