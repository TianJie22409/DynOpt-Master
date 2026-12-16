"""自定义模型配置路由（1:1 对齐 zrtagent 调模型模块 + 厂商官方文档能力画像与 K/M 单位）。

安全与分层规则：
    - 越权防护：全部按 `(user_id, config_id)` 隔离；
    - 密钥脱敏：API Key 仅服务端落库，出参一律转为 `ModelConfigVO`，永远只返回 `api_key_masked`；
    - 上下文窗口支持 K/M 单位入参（如 `"128K"`、`"200K"`、`"1M"`）与整数 tokens，统一返回 `context_window_label`；
    - 思考强度严格按 `app.model_catalog.get_model_capabilities()` 官方文档画像校验与映射，避免非法参数报 400。
"""

from __future__ import annotations

from typing import Any, Literal, Optional

from urllib.parse import urlparse

from agents import ModelSettings
from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from openai import AsyncOpenAI
from pydantic import BaseModel, Field, field_validator

from app.model_catalog import (
    ALLOWED_EFFORT_VALUES,
    build_effective_model_settings,
    build_model_settings_for_effort,
    format_context_window,
    get_model_capabilities,
    parse_context_window,
    resolve_effective_protocol,
)
from app.routers.auth import get_current_user
from dynopt.config import get_settings, mask_secret
from dynopt.llm import build_llm_model

router = APIRouter(prefix="/api/models", tags=["models"])

# 前端显式选中内核 .env 默认模型时传递的哨兵标识（避免传 None 被数据库 is_default=1 自定义模型静默劫持）
KERNEL_DEFAULT_MODEL_ID = "__kernel__"

MODEL_PROVIDER_PRESETS: list[dict[str, Any]] = [
    {
        "provider": "MiniMax",
        "protocol": "chat_completions",
        "base_url": "https://api.minimax.cn/v1",
        "model": "MiniMax-M4",
        "context_window": 1_000_000,
        "reasoning_effort": "medium",
    },
    {
        "provider": "DeepSeek",
        "protocol": "chat_completions",
        "base_url": "https://api.deepseek.com/v1",
        "model": "deepseek-v4-pro",
        "context_window": 1_000_000,
        "reasoning_effort": "high",
    },
    {
        "provider": "硅基流动 SiliconFlow",
        "protocol": "chat_completions",
        "base_url": "https://api.siliconflow.cn/v1",
        "model": "Pro/deepseek-ai/DeepSeek-R1",
        "context_window": 128_000,
        "reasoning_effort": "enabled",
    },
    {
        "provider": "智谱 GLM",
        "protocol": "chat_completions",
        "base_url": "https://open.bigmodel.cn/api/paas/v4",
        "model": "glm-5.3",
        "context_window": 1_000_000,
        "reasoning_effort": "high",
    },
    {
        "provider": "火山引擎豆包 Ark",
        "protocol": "chat_completions",
        "base_url": "https://ark.cn-beijing.volces.com/api/v3",
        "model": "doubao-seed-1-6-250615",
        "context_window": 256_000,
        "reasoning_effort": "medium",
    },
    {
        "provider": "OpenAI",
        "protocol": "responses",
        "base_url": "https://api.openai.com/v1",
        "model": "gpt-5",
        "context_window": 400_000,
        "reasoning_effort": "medium",
    },
    {
        "provider": "Google Gemini",
        "protocol": "chat_completions",
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "model": "gemini-4-neon",
        "context_window": 1_000_000,
        "reasoning_effort": "high",
    },
    {
        "provider": "Anthropic Claude",
        "protocol": "chat_completions",
        "base_url": "https://api.anthropic.com/v1/",
        "model": "claude-opus-5-5",
        "context_window": 200_000,
        "reasoning_effort": "medium",
    },
    {
        "provider": "Ollama 本地",
        "protocol": "chat_completions",
        "base_url": "http://127.0.0.1:11434/v1",
        "model": "qwen2.5:14b",
        "context_window": 32_768,
        "reasoning_effort": "",
    },
]


def _enrich_preset(raw: dict[str, Any]) -> dict[str, Any]:
    caps = get_model_capabilities(raw["model"], raw["provider"], raw["base_url"])
    return {
        **raw,
        "context_window_label": format_context_window(int(raw["context_window"])),
        "capabilities": caps,
    }


def _kernel_default_info() -> dict[str, Any]:
    core = get_settings()
    caps = get_model_capabilities(core.llm_model, "", core.resolved_llm_base_url)
    default_ctx = int(caps.get("default_context_window", 128_000))
    return {
        "model": core.llm_model,
        "base_url": core.resolved_llm_base_url,
        "api_key_masked": mask_secret(core.resolved_llm_api_key),
        "context_window": default_ctx,
        "context_window_label": format_context_window(default_ctx),
        "reasoning_effort": caps.get("default_effort") or "",
        "capabilities": caps,
    }


class ModelConfigDTO(BaseModel):
    name: str = Field(min_length=1, max_length=80)
    provider: str = Field(default="自定义", max_length=60)
    protocol: Literal["chat_completions", "responses"] = "chat_completions"
    base_url: str = Field(min_length=4, max_length=300)
    api_key: str = Field(default="", max_length=300)
    model: str = Field(min_length=1, max_length=120)
    reasoning_effort: Optional[str] = None
    context_window: int = Field(default=128_000)

    @field_validator("reasoning_effort", mode="before")
    @classmethod
    def _validate_effort(cls, value: Any) -> Optional[str]:
        if value is None:
            return None
        s = str(value).strip().lower()
        if s not in ALLOWED_EFFORT_VALUES:
            raise ValueError(f"不支持的思考强度值：{value!r}，允许值为 {ALLOWED_EFFORT_VALUES}。")
        return s or None

    @field_validator("context_window", mode="before")
    @classmethod
    def _validate_context_window(cls, value: Any) -> int:
        return parse_context_window(value)


class ModelConfigVO(BaseModel):
    config_id: str
    name: str
    provider: str
    protocol: str
    base_url: str
    api_key_masked: str
    model: str
    reasoning_effort: Optional[str] = None
    context_window: int
    context_window_label: str
    capabilities: dict[str, Any]
    protocol_warning: Optional[str] = None
    is_default: bool
    created_at: str


def to_vo(rec: dict[str, Any]) -> ModelConfigVO:
    ctx_int = int(rec["context_window"])
    caps = get_model_capabilities(
        str(rec["model"]),
        str(rec.get("provider", "")),
        str(rec.get("base_url", "")),
    )
    _, proto_warn = resolve_effective_protocol(
        str(rec.get("protocol", "chat_completions")),
        str(rec["model"]),
        str(rec.get("provider", "")),
        str(rec.get("base_url", "")),
    )
    return ModelConfigVO(
        config_id=str(rec["config_id"]),
        name=str(rec["name"]),
        provider=str(rec["provider"]),
        protocol=str(rec["protocol"]),
        base_url=str(rec["base_url"]),
        api_key_masked=mask_secret(str(rec.get("api_key", ""))),
        model=str(rec["model"]),
        reasoning_effort=rec.get("reasoning_effort") or None,
        context_window=ctx_int,
        context_window_label=format_context_window(ctx_int),
        capabilities=caps,
        protocol_warning=proto_warn,
        is_default=bool(rec["is_default"]),
        created_at=str(rec["created_at"]),
    )


def resolve_user_model_selection(
    db: Any,
    user_id: str,
    model_config_id: Optional[str],
) -> dict[str, Any]:
    """统一解析本次对话实际应调用的模型来源，彻底杜绝 __kernel__ 被数据库默认模型静默劫持：
    - model_config_id == "__kernel__": 强制使用内核 .env 默认底座，绝不回退到数据库 is_default=1 记录；
    - model_config_id 为具体 config_id: 精确查找该记录，不存在时抛出 LookupError（绝不静默切换其他模型）；
    - model_config_id 为 None/空串（兼容旧 API 调用方未传参）: 若有数据库默认模型则使用，否则使用内核 .env。
    """
    core = get_settings()
    cleaned_id = str(model_config_id).strip() if model_config_id is not None else ""

    custom_cfg: Optional[dict[str, Any]] = None
    source: Literal["kernel_env", "custom_config", "default_config"] = "kernel_env"

    if cleaned_id == KERNEL_DEFAULT_MODEL_ID:
        custom_cfg = None
        source = "kernel_env"
    elif cleaned_id:
        custom_cfg = db.get_model_config(user_id, cleaned_id)
        if custom_cfg is None:
            raise LookupError(f"指定的模型配置 {cleaned_id} 不存在或已被删除，请在底部模型选择器中重新选择。")
        source = "custom_config"
    else:
        custom_cfg = db.get_default_model_config(user_id)
        source = "default_config" if custom_cfg is not None else "kernel_env"

    if custom_cfg is not None:
        req_proto = str(custom_cfg.get("protocol") or "chat_completions")
        eff_proto, proto_warn = resolve_effective_protocol(
            req_proto,
            str(custom_cfg["model"]),
            str(custom_cfg.get("provider", "")),
            str(custom_cfg.get("base_url", "")),
        )
        return {
            "source": source,
            "config_id": str(custom_cfg["config_id"]),
            "display_name": str(custom_cfg["name"]),
            "model": str(custom_cfg["model"]).strip(),
            "provider": str(custom_cfg.get("provider") or ""),
            "base_url": str(custom_cfg.get("base_url") or ""),
            "requested_protocol": req_proto,
            "effective_protocol": eff_proto,
            "protocol_warning": proto_warn,
            "custom_cfg": custom_cfg,
        }

    return {
        "source": "kernel_env",
        "config_id": KERNEL_DEFAULT_MODEL_ID,
        "display_name": core.llm_model,
        "model": core.llm_model,
        "provider": "Kernel (.env)",
        "base_url": core.resolved_llm_base_url,
        "requested_protocol": "chat_completions",
        "effective_protocol": "chat_completions",
        "protocol_warning": None,
        "custom_cfg": None,
    }


def build_runtime_from_config(
    rec: dict[str, Any],
    *,
    effort_override: Optional[str] = None,
) -> tuple[Any, Optional[ModelSettings], int]:
    """将数据库中的一条自定义模型配置转为核心内核可用的 (Model, ModelSettings, context_window)。"""
    proto, _proto_warn = resolve_effective_protocol(
        str(rec.get("protocol") or "chat_completions"),
        str(rec["model"]),
        str(rec.get("provider", "")),
        str(rec.get("base_url", "")),
    )
    model = build_llm_model(
        model_name=str(rec["model"]).strip(),
        base_url=str(rec["base_url"]).strip(),
        api_key=str(rec["api_key"]),
        protocol=proto,
    )
    caps = get_model_capabilities(
        str(rec["model"]),
        str(rec.get("provider", "")),
        str(rec.get("base_url", "")),
    )
    eff = effort_override if effort_override is not None else (rec.get("reasoning_effort") or "")
    m_settings = build_effective_model_settings(eff, caps)
    return model, m_settings, int(rec["context_window"])


def build_kernel_default_settings(effort_override: Optional[str]) -> tuple[Optional[ModelSettings], int]:
    """针对内核 .env 默认模型，根据官方文档画像生成覆盖思考强度后的 ModelSettings 与默认上下文。"""
    core = get_settings()
    caps = get_model_capabilities(core.llm_model, "", core.resolved_llm_base_url)
    default_ctx = int(caps.get("default_context_window", 128_000))
    m_settings = build_effective_model_settings(effort_override, caps)
    return m_settings, default_ctx


@router.get("/presets")
def get_model_presets(_user: dict[str, Any] = Depends(get_current_user)) -> dict[str, Any]:
    return {
        "status": "ok",
        "kernel_default": _kernel_default_info(),
        "presets": [_enrich_preset(p) for p in MODEL_PROVIDER_PRESETS],
    }


@router.get("/capabilities")
def query_model_capabilities(
    model: str = Query(default=""),
    provider: str = Query(default=""),
    base_url: str = Query(default=""),
    _user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    """根据用户输入的模型 ID / 厂商 / Base URL 实时返回官方文档对应的思考强度与上下文规格。"""
    return {
        "status": "ok",
        "capabilities": get_model_capabilities(model, provider, base_url),
    }


@router.get("")
def list_models(
    request: Request,
    user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    db = request.app.state.db
    kd = _kernel_default_info()
    items = [to_vo(r).model_dump(mode="json") for r in db.list_model_configs(user["user_id"])]
    return {
        "status": "ok",
        "kernel_default_model": kd["model"],
        "kernel_default": kd,
        "models": items,
    }


@router.post("")
def create_model(
    body: ModelConfigDTO,
    request: Request,
    user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    db = request.app.state.db
    try:
        rec = db.create_model_config(
            user["user_id"],
            name=body.name,
            provider=body.provider,
            protocol=body.protocol,
            base_url=body.base_url,
            api_key=body.api_key,
            model=body.model,
            reasoning_effort=body.reasoning_effort,
            context_window=body.context_window,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    return {"status": "ok", "model": to_vo(rec).model_dump(mode="json")}


@router.put("/{config_id}")
def update_model(
    config_id: str,
    body: ModelConfigDTO,
    request: Request,
    user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    db = request.app.state.db
    rec = db.update_model_config(
        user["user_id"],
        config_id,
        name=body.name,
        provider=body.provider,
        protocol=body.protocol,
        base_url=body.base_url,
        api_key=body.api_key,
        model=body.model,
        reasoning_effort=body.reasoning_effort,
        context_window=body.context_window,
    )
    if rec is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="模型配置不存在。")
    return {"status": "ok", "model": to_vo(rec).model_dump(mode="json")}


@router.delete("/{config_id}")
def delete_model(
    config_id: str,
    request: Request,
    user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    db = request.app.state.db
    if not db.delete_model_config(user["user_id"], config_id):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="模型配置不存在。")
    return {"status": "ok", "deleted": config_id}


@router.post("/{config_id}/default")
def set_default_model(
    config_id: str,
    request: Request,
    user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    db = request.app.state.db
    if not db.set_default_model_config(user["user_id"], config_id):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="模型配置不存在。")
    return {"status": "ok", "default_config_id": config_id}


@router.post("/{config_id}/test")
async def test_model_connection(
    config_id: str,
    request: Request,
    user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    """发一句最小测试消息探测模型端点是否连通，同时校验协议、思考参数与服务端实际返回模型名。"""
    db = request.app.state.db
    rec = db.get_model_config(user["user_id"], config_id)
    if rec is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="模型配置不存在。")

    req_model = str(rec["model"]).strip()
    base_url = str(rec["base_url"]).strip()
    provider = str(rec.get("provider", ""))
    req_proto = str(rec.get("protocol") or "chat_completions")
    eff_proto, proto_warn = resolve_effective_protocol(req_proto, req_model, provider, base_url)
    if proto_warn:
        return {
            "ok": False,
            "requested_model": req_model,
            "returned_model": None,
            "protocol": req_proto,
            "detail": f"协议不匹配：{proto_warn} 请将接口协议改为 Chat Completions 并保存后重试。",
        }

    caps = get_model_capabilities(req_model, provider, base_url)
    m_settings = build_model_settings_for_effort(rec.get("reasoning_effort"), caps)
    raw_key = str(rec["api_key"])
    client = AsyncOpenAI(base_url=base_url, api_key=raw_key, timeout=20.0, max_retries=0)
    try:
        async with client:
            if eff_proto == "responses":
                resp_kwargs: dict[str, Any] = {
                    "model": req_model,
                    "input": "hi",
                    "max_output_tokens": 16,
                }
                if m_settings is not None:
                    if m_settings.reasoning is not None:
                        resp_kwargs["reasoning"] = m_settings.reasoning.model_dump(exclude_none=True)
                    if m_settings.extra_body:
                        resp_kwargs["extra_body"] = m_settings.extra_body
                resp = await client.responses.create(**resp_kwargs)
            else:
                host = (urlparse(base_url).hostname or "").lower()
                leaf = req_model.lower().rsplit("/", 1)[-1]
                use_max_completion = (
                    (host == "api.openai.com" or host.endswith(".openai.azure.com"))
                    and any(leaf.startswith(pfx) for pfx in ("o1", "o3", "o4", "gpt-5"))
                )
                chat_kwargs: dict[str, Any] = {
                    "model": req_model,
                    "messages": [{"role": "user", "content": "hi"}],
                }
                if use_max_completion:
                    chat_kwargs["max_completion_tokens"] = 16
                else:
                    chat_kwargs["max_tokens"] = 16
                if m_settings is not None:
                    if m_settings.reasoning is not None and m_settings.reasoning.effort:
                        chat_kwargs["reasoning_effort"] = m_settings.reasoning.effort
                    if m_settings.extra_body:
                        chat_kwargs["extra_body"] = m_settings.extra_body
                resp = await client.chat.completions.create(**chat_kwargs)

        returned_model = str(getattr(resp, "model", "") or "").strip() or None
        mismatch_note = ""
        if returned_model and returned_model.lower() != req_model.lower() and not returned_model.lower().startswith(req_model.lower()):
            mismatch_note = f"（注意：服务端实际返回模型为 {returned_model}，与请求的 {req_model} 不一致）"
        elif returned_model:
            mismatch_note = f"（服务端确认模型：{returned_model}）"
        return {
            "ok": True,
            "requested_model": req_model,
            "returned_model": returned_model,
            "protocol": eff_proto,
            "detail": f"连接成功，模型 {req_model} [{eff_proto}] 可以正常调用{mismatch_note}。",
        }
    except Exception as exc:
        safe_msg = str(exc).replace(raw_key, "***") if raw_key else str(exc)
        return {
            "ok": False,
            "requested_model": req_model,
            "returned_model": None,
            "protocol": eff_proto,
            "detail": f"连接失败：{safe_msg}",
        }
