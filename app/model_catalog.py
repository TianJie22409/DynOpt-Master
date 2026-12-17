"""基于各厂商官方文档的模型能力画像、K/M 上下文换算与思考强度参数映射。

设计原则：
    1. 上下文窗口对外统一支持并优先展示 K / M 人类友好单位（例如 32K、128K、200K、256K、400K、1M、2M），
       入参同时兼容 `"128K"` / `"1M"` 字符串与原始整数 tokens，落库统一保存标准整数。
    2. 每个模型家族的思考强度（Thinking Effort）可选档位与底层 API 字段严格对齐各厂商官方文档，
       绝不向不支持的端点硬传非法档位导致 HTTP 400：
       - MiniMax M4 / M3.1-Flash / M3: 1M 上下文，常开思考，支持 low / medium / high / xhigh / max（不可关闭）
       - MiniMax M2.5 / M2.7: 200K 上下文，默认常开思考，不支持调节 reasoning_effort
       - OpenAI GPT-5.2 / 5.4 / Codex: 400K–1M 上下文，支持 none / low / medium / high / xhigh
       - OpenAI GPT-5 / mini / nano: 400K 上下文，支持 minimal / low / medium / high
       - OpenAI o3 / o4-mini / o1: 200K 上下文，支持 low / medium / high
       - Google Gemini 4 (Neon / Hydrogen 等): 1M 上下文，支持 minimal / low / medium / high / xhigh（不可关闭）
       - Google Gemini 3: 1M 上下文，支持 minimal / low / medium / high
       - Google Gemini 2.5: 1M 上下文，支持 none / low / medium / high
       - Anthropic Claude (Opus/Sonnet/Haiku 5.5 及 4.x): 200K–1M 上下文，支持 low / medium / high / xhigh / max
       - DeepSeek V4 / Flash: 1M 上下文，支持 none / low / high / max（none 映射 thinking.type=disabled）
       - DeepSeek R1 / Reasoner: 128K 上下文（直连常开不可调；硅基流动端点支持 enable_thinking 开关）
       - 智谱 GLM-5.3 / 5.4: 1M 上下文，常开思考，支持 low / high / max（不可关闭）
       - 智谱 GLM-5 / 5.2: 200K 上下文，支持 disabled / low / medium / high / max
       - 智谱 GLM-4.5: 128K 上下文，支持 thinking.type = enabled / disabled
       - 火山豆包 Doubao-Seed 1.6 / 2.0: 256K–1M 上下文，支持 disabled / minimal / low / medium / high
       - Qwen3: 128K 上下文，支持 enable_thinking = enabled / disabled
       - 非推理模型（GPT-4o / GPT-4.1 / deepseek-chat / Qwen2.5 等）: 不传思考强度参数
"""

from __future__ import annotations

import re
from typing import Any, Literal, Optional
from urllib.parse import urlparse

from agents import ModelSettings
from openai.types.shared import Reasoning

# 官方明确仅提供 OpenAI 兼容 Chat Completions（不支持 /v1/responses）的端点域名/主机
_CHAT_COMPLETIONS_ONLY_HOSTS: tuple[str, ...] = (
    "api.minimax.cn",
    "api.minimax.io",
    "api.minimaxi.com",
    "api.deepseek.com",
    "open.bigmodel.cn",
    "api.siliconflow.cn",
    "api.siliconflow.com",
    "generativelanguage.googleapis.com",
    "api.anthropic.com",
    "dashscope.aliyuncs.com",
    "dashscope-intl.aliyuncs.com",
)


def _extract_host_port(base_url: str) -> tuple[str, Optional[int]]:
    raw = (base_url or "").strip()
    if not raw:
        return "", None
    parsed = urlparse(raw if "://" in raw else f"https://{raw}")
    return (parsed.hostname or "").lower(), parsed.port


def is_chat_completions_only_endpoint(base_url: str, provider: str = "", model: str = "") -> bool:
    """判断目标端点是否为明确仅支持 Chat Completions（不支持 /v1/responses）的官方主机或本地 Ollama。"""
    host, port = _extract_host_port(base_url)
    if host in _CHAT_COMPLETIONS_ONLY_HOSTS:
        return True
    if port == 11434 and host in ("127.0.0.1", "localhost", "::1"):
        return True
    return False


def resolve_effective_protocol(
    requested_protocol: Optional[str],
    model: str,
    provider: str = "",
    base_url: str = "",
) -> tuple[Literal["chat_completions", "responses"], Optional[str]]:
    """解析实际应采用的底层通信协议；对不支持 Responses API 的官方端点自动安全回退到 chat_completions。"""
    proto: Literal["chat_completions", "responses"] = (
        "responses" if str(requested_protocol or "").strip().lower() == "responses" else "chat_completions"
    )
    if proto == "responses" and is_chat_completions_only_endpoint(base_url, provider, model):
        host, _ = _extract_host_port(base_url)
        return (
            "chat_completions",
            f"端点 {host or base_url} 仅支持 Chat Completions 协议，已自动按 chat_completions 调用以避免 404。",
        )
    return proto, None

MIN_CONTEXT_TOKENS = 4_096
MAX_CONTEXT_TOKENS = 4_000_000

ALLOWED_EFFORT_VALUES: tuple[str, ...] = (
    "",
    "none",
    "minimal",
    "low",
    "medium",
    "high",
    "xhigh",
    "max",
    "enabled",
    "disabled",
)

EFFORT_META: dict[str, dict[str, str]] = {
    "none": {"label": "Off (None)", "short": "Off", "desc": "关闭深度思考，直出结果"},
    "disabled": {"label": "Off", "short": "Off", "desc": "关闭思考模式，低时延直答"},
    "enabled": {"label": "On", "short": "Thinking", "desc": "开启深度思考模式"},
    "minimal": {"label": "Minimal", "short": "Minimal", "desc": "极轻思考，最快响应"},
    "low": {"label": "Low", "short": "Low", "desc": "轻量思考，低时延省 Token"},
    "medium": {"label": "Medium", "short": "Medium", "desc": "均衡思考深度与速度"},
    "high": {"label": "High", "short": "High", "desc": "高强度多步科研推理"},
    "xhigh": {"label": "Extra High", "short": "Extra High", "desc": "超深度长链路推演与编码"},
    "max": {"label": "Max", "short": "Max", "desc": "满血推理上限，不限思考深度"},
}

_CTX_UNIT_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*([kKmM])?\s*$")

# 常见二进制整数上下文与直观 K/M 标签对照（例如 32768 -> 32K, 204800 -> 200K, 1048576 -> 1M）
_BINARY_FRIENDLY_LABELS: dict[int, str] = {
    4096: "4K",
    8192: "8K",
    16384: "16K",
    32768: "32K",
    65536: "64K",
    131072: "128K",
    204800: "200K",
    262144: "256K",
    524288: "512K",
    1048576: "1M",
    2097152: "2M",
}


def parse_context_window(raw: int | float | str) -> int:
    """解析 K/M 单位字符串或整数 tokens（支持 '128K'、'200k'、'1M'、'1.5M'、128000）。"""
    if isinstance(raw, bool):
        raise ValueError("上下文窗口不能为布尔值。")
    if isinstance(raw, (int, float)):
        tokens = int(round(raw))
    elif isinstance(raw, str):
        m = _CTX_UNIT_RE.match(raw)
        if not m:
            raise ValueError(f"无法识别的上下文窗口格式：{raw!r}，请使用如 128K、200K、1M 等格式。")
        num = float(m.group(1))
        unit = (m.group(2) or "").upper()
        if unit == "K":
            tokens = int(round(num * 1_000))
        elif unit == "M":
            tokens = int(round(num * 1_000_000))
        else:
            tokens = int(round(num))
    else:
        raise ValueError(f"不支持的上下文窗口类型：{type(raw).__name__}")

    if tokens < MIN_CONTEXT_TOKENS or tokens > MAX_CONTEXT_TOKENS:
        raise ValueError(
            f"上下文窗口必须在 {format_context_window(MIN_CONTEXT_TOKENS)} 到 "
            f"{format_context_window(MAX_CONTEXT_TOKENS)} 之间，当前为 {format_context_window(tokens)}。"
        )
    return tokens


def format_context_window(tokens: int) -> str:
    """将整数 tokens 格式化为简洁的 K / M 标签（例如 128000 -> '128K'，1000000 -> '1M'）。"""
    n = int(tokens)
    if n in _BINARY_FRIENDLY_LABELS:
        return _BINARY_FRIENDLY_LABELS[n]
    if n >= 1_000_000:
        val = n / 1_000_000
        if abs(val - round(val)) < 1e-6:
            return f"{int(round(val))}M"
        return f"{val:.2f}".rstrip("0").rstrip(".") + "M"
    if n >= 1_000:
        val = n / 1_000
        if abs(val - round(val)) < 0.05:
            return f"{int(round(val))}K"
        return f"{val:.1f}".rstrip("0").rstrip(".") + "K"
    return str(n)


def format_effort_label(effort: Optional[str]) -> str:
    """返回思考强度的展示名称。"""
    key = (effort or "").strip().lower()
    if not key:
        return "Default"
    meta = EFFORT_META.get(key)
    return meta["short"] if meta else key


def _make_effort_options(values: list[str]) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    for v in values:
        meta = EFFORT_META[v]
        out.append({"value": v, "label": meta["label"], "short": meta["short"], "desc": meta["desc"]})
    return out


def _make_context_options(token_steps: list[int]) -> list[dict[str, Any]]:
    return [{"tokens": t, "label": format_context_window(t)} for t in token_steps]


def _profile(
    *,
    profile_id: str,
    family_label: str,
    effort_values: list[str],
    default_effort: str,
    effort_param: str,
    can_disable_thinking: bool,
    max_context: int,
    default_context: int,
    context_steps: list[int],
    doc_note: str,
    default_max_output_tokens: Optional[int] = None,
    is_thinking_model: Optional[bool] = None,
    supported_protocols: Optional[list[str]] = None,
    recommended_protocol: str = "chat_completions",
) -> dict[str, Any]:
    thinking = (
        bool(is_thinking_model)
        if is_thinking_model is not None
        else (len(effort_values) > 0 or not can_disable_thinking)
    )
    inferred_max_out = default_max_output_tokens
    if inferred_max_out is None and thinking:
        inferred_max_out = 16_384 if max_context >= 200_000 else 8_192
    protocols = list(supported_protocols) if supported_protocols else ["chat_completions"]
    return {
        "profile_id": profile_id,
        "family_label": family_label,
        "supports_effort": len(effort_values) > 0,
        "is_thinking_model": thinking,
        "effort_param": effort_param,
        "effort_options": _make_effort_options(effort_values),
        "default_effort": default_effort,
        "can_disable_thinking": can_disable_thinking,
        "max_context_window": max_context,
        "max_context_label": format_context_window(max_context),
        "default_context_window": default_context,
        "default_context_label": format_context_window(default_context),
        "default_max_output_tokens": inferred_max_out,
        "supported_protocols": protocols,
        "recommended_protocol": recommended_protocol,
        "context_options": _make_context_options(context_steps),
        "doc_note": doc_note,
    }


def get_model_capabilities(model: str, provider: str = "", base_url: str = "") -> dict[str, Any]:
    """根据模型 ID、厂商名与端点 URL 匹配官方能力画像（模型名优先于托管端点，确保跨网关托管模型如 MiniMax 中的 deepseek-flash 对齐官方画像）。"""
    m = (model or "").strip().lower()
    leaf = m.rsplit("/", 1)[-1]
    p = (provider or "").strip().lower()
    u = (base_url or "").strip().lower()

    # 模型名显式声明家族优先级高于托管平台/URL（例如 MiniMax 网关托管 deepseek-flash 时应按 DeepSeek 画像而非 MiniMax 画像）
    explicit_family: Optional[str] = None
    if "minimax" in m or "abab" in m:
        explicit_family = "minimax"
    elif "deepseek" in m:
        explicit_family = "deepseek"
    elif "gemini" in m:
        explicit_family = "gemini"
    elif "claude" in m:
        explicit_family = "claude"
    elif "glm" in m:
        explicit_family = "glm"
    elif "doubao" in m:
        explicit_family = "doubao"
    elif "qwen3" in m:
        explicit_family = "qwen3"
    elif any(leaf.startswith(pfx) for pfx in ("gpt-", "o1", "o3", "o4")):
        explicit_family = "openai"

    # 1. MiniMax 系列
    if explicit_family == "minimax" or (explicit_family is None and ("minimax" in p or "minimax" in u)):
        if any(tag in m for tag in ("m2.5", "m2.7", "m2-", "abab")):
            return _profile(
                profile_id="minimax_m2",
                family_label="MiniMax M2.5 / M2.7",
                effort_values=[],
                default_effort="",
                effort_param="none",
                can_disable_thinking=False,
                is_thinking_model=True,
                max_context=204_800,
                default_context=204_800,
                context_steps=[32_000, 64_000, 128_000, 204_800],
                supported_protocols=["chat_completions"],
                recommended_protocol="chat_completions",
                doc_note="MiniMax 官方文档：M2.5 / M2.7 上下文为 200K，思考能力默认常开，不支持自定义 reasoning_effort 档位，请使用 Chat Completions 协议。",
            )
        return _profile(
            profile_id="minimax_m4",
            family_label="MiniMax M4 / M3.1 系列",
            effort_values=["low", "medium", "high", "xhigh", "max"],
            default_effort="medium",
            effort_param="reasoning_effort",
            can_disable_thinking=False,
            is_thinking_model=True,
            max_context=1_000_000,
            default_context=1_000_000,
            context_steps=[64_000, 128_000, 200_000, 512_000, 1_000_000],
            supported_protocols=["chat_completions"],
            recommended_protocol="chat_completions",
            doc_note="MiniMax 官方文档：M4 / M3.1-Flash 支持 1M 上下文，思考常开（不可传 none 关闭），支持 low / medium / high / xhigh / max（默认推荐 medium 兼顾推理质量与响应速度，复杂证明可手动切 high/max），需使用 Chat Completions 协议。",
        )

    # 2. Google Gemini 系列
    if explicit_family == "gemini" or (
        explicit_family is None and ("gemini" in p or "generativelanguage.googleapis.com" in u)
    ):
        if "gemini-2.5" in m or "gemini-2-" in m:
            return _profile(
                profile_id="gemini_2_5",
                family_label="Google Gemini 2.5",
                effort_values=["none", "low", "medium", "high"],
                default_effort="medium",
                effort_param="reasoning_effort",
                can_disable_thinking=True,
                max_context=1_000_000,
                default_context=1_000_000,
                context_steps=[64_000, 128_000, 256_000, 512_000, 1_000_000],
                supported_protocols=["chat_completions"],
                recommended_protocol="chat_completions",
                doc_note="Google Gemini OpenAI 兼容文档：Gemini 2.5 支持 1M 上下文，reasoning_effort 映射至 thinking_budget（none / low / medium / high）。",
            )
        if "gemini-3" in m:
            return _profile(
                profile_id="gemini_3",
                family_label="Google Gemini 3",
                effort_values=["minimal", "low", "medium", "high"],
                default_effort="medium",
                effort_param="reasoning_effort",
                can_disable_thinking=False,
                max_context=1_000_000,
                default_context=1_000_000,
                context_steps=[64_000, 128_000, 256_000, 512_000, 1_000_000],
                supported_protocols=["chat_completions"],
                recommended_protocol="chat_completions",
                doc_note="Google Gemini 官方文档：Gemini 3 支持 1M 上下文，使用 thinking_level 映射（minimal / low / medium / high，不可关闭）。",
            )
        return _profile(
            profile_id="gemini_4",
            family_label="Google Gemini 4",
            effort_values=["minimal", "low", "medium", "high", "xhigh"],
            default_effort="high",
            effort_param="reasoning_effort",
            can_disable_thinking=False,
            max_context=1_000_000,
            default_context=1_000_000,
            context_steps=[64_000, 128_000, 256_000, 512_000, 1_000_000],
            supported_protocols=["chat_completions"],
            recommended_protocol="chat_completions",
            doc_note="Google Gemini 官方文档：Gemini 4（Neon / Hydrogen 等）支持 1M 上下文，支持 minimal / low / medium / high / xhigh（不可关闭思考）。",
        )

    # 3. Anthropic Claude 系列
    if explicit_family == "claude" or (explicit_family is None and ("anthropic" in p or "anthropic" in u)):
        default_eff = "medium" if ("opus-5" in m or "haiku-5" in m or "5.5" in m or "5-5" in m) else "high"
        return _profile(
            profile_id="anthropic_claude",
            family_label="Anthropic Claude Adaptive",
            effort_values=["low", "medium", "high", "xhigh", "max"],
            default_effort=default_eff,
            effort_param="reasoning_effort",
            can_disable_thinking=False,
            max_context=1_000_000,
            default_context=200_000,
            context_steps=[64_000, 128_000, 200_000, 512_000, 1_000_000],
            supported_protocols=["chat_completions"],
            recommended_protocol="chat_completions",
            doc_note="Anthropic 官方文档：Adaptive Thinking 支持 low / medium / high / xhigh / max 五档 effort（标准上下文 200K，长上下文模式最高 1M）。",
        )

    # 4. DeepSeek 系列
    if explicit_family == "deepseek" or (explicit_family is None and ("deepseek" in p or "api.deepseek.com" in u)):
        is_plain_v3 = "v3" in m and not any(t in m for t in ("v3.1", "v3.2", "r1", "reasoner", "v4"))
        if is_plain_v3 or ("chat" in m and "v4" not in m and "r1" not in m and "reasoner" not in m):
            return _profile(
                profile_id="deepseek_chat",
                family_label="DeepSeek Chat (非推理)",
                effort_values=[],
                default_effort="",
                effort_param="none",
                can_disable_thinking=True,
                is_thinking_model=False,
                max_context=128_000,
                default_context=128_000,
                context_steps=[32_000, 64_000, 128_000],
                supported_protocols=["chat_completions"],
                recommended_protocol="chat_completions",
                doc_note="DeepSeek Chat / V3 为非思考直答模型（128K 上下文），不传 reasoning_effort 参数。",
            )
        if "r1" in m or "reasoner" in m:
            if "siliconflow" in u or "siliconflow" in p:
                return _profile(
                    profile_id="siliconflow_r1",
                    family_label="SiliconFlow DeepSeek-R1",
                    effort_values=["enabled", "disabled"],
                    default_effort="enabled",
                    effort_param="enable_thinking",
                    can_disable_thinking=True,
                    is_thinking_model=True,
                    max_context=128_000,
                    default_context=128_000,
                    context_steps=[32_000, 64_000, 128_000],
                    supported_protocols=["chat_completions"],
                    recommended_protocol="chat_completions",
                    doc_note="硅基流动托管 DeepSeek-R1 支持 128K 上下文，通过 enable_thinking 控制思考开关（On / Off）。",
                )
            return _profile(
                profile_id="deepseek_r1",
                family_label="DeepSeek Reasoner (R1)",
                effort_values=[],
                default_effort="",
                effort_param="none",
                can_disable_thinking=False,
                is_thinking_model=True,
                max_context=128_000,
                default_context=128_000,
                context_steps=[32_000, 64_000, 128_000],
                supported_protocols=["chat_completions"],
                recommended_protocol="chat_completions",
                doc_note="经典 deepseek-reasoner（R1）默认全程深度思考（64K–128K 上下文），无多档强度旋钮。",
            )
        return _profile(
            profile_id="deepseek_v4",
            family_label="DeepSeek V4 / Flash",
            effort_values=["none", "low", "high", "max"],
            default_effort="high",
            effort_param="deepseek_effort",
            can_disable_thinking=True,
            is_thinking_model=True,
            max_context=1_000_000,
            default_context=1_000_000,
            context_steps=[64_000, 128_000, 256_000, 512_000, 1_000_000],
            supported_protocols=["chat_completions"],
            recommended_protocol="chat_completions",
            doc_note="DeepSeek 官方文档：V4 / Flash 支持 1M 上下文，reasoning_effort 支持 none（关闭思考）/ low / high（默认）/ max（不含 medium）。",
        )

    # 5. 智谱 GLM 系列
    if explicit_family == "glm" or (explicit_family is None and ("bigmodel.cn" in u or "智谱" in p)):
        if any(tag in m for tag in ("glm-5.3", "glm-5.4", "glm-5.5")):
            return _profile(
                profile_id="zhipu_glm53",
                family_label="智谱 GLM-5.3 / 5.4",
                effort_values=["low", "high", "max"],
                default_effort="max",
                effort_param="zhipu_effort",
                can_disable_thinking=False,
                is_thinking_model=True,
                max_context=1_000_000,
                default_context=1_000_000,
                context_steps=[64_000, 128_000, 200_000, 512_000, 1_000_000],
                supported_protocols=["chat_completions"],
                recommended_protocol="chat_completions",
                doc_note="智谱官方文档：GLM-5.3 / 5.4 支持 1M 上下文，思考强制开启（禁传 disabled），支持 low / high / max（默认 max，不含 medium）。",
            )
        if "glm-5" in m:
            return _profile(
                profile_id="zhipu_glm5",
                family_label="智谱 GLM-5 / 5.2",
                effort_values=["disabled", "low", "medium", "high", "max"],
                default_effort="high",
                effort_param="zhipu_effort",
                can_disable_thinking=True,
                is_thinking_model=True,
                max_context=200_000,
                default_context=200_000,
                context_steps=[32_000, 64_000, 128_000, 200_000],
                supported_protocols=["chat_completions"],
                recommended_protocol="chat_completions",
                doc_note="智谱官方文档：GLM-5 / 5.2 支持 200K 上下文，可关闭思考（disabled）或调节 low / medium / high / max。",
            )
        if any(tag in m for tag in ("glm-4-flash", "glm-4-air", "glm-4-plus", "glm-4-long")):
            return _profile(
                profile_id="zhipu_glm4_non_reasoning",
                family_label="智谱 GLM-4 标准系列 (非推理)",
                effort_values=[],
                default_effort="",
                effort_param="none",
                can_disable_thinking=True,
                is_thinking_model=False,
                max_context=128_000,
                default_context=128_000,
                context_steps=[32_000, 64_000, 128_000],
                supported_protocols=["chat_completions"],
                recommended_protocol="chat_completions",
                doc_note="智谱 GLM-4-Flash / Plus / Air 为常规非思考模型（128K 上下文），不传 thinking 参数。",
            )
        return _profile(
            profile_id="zhipu_glm45",
            family_label="智谱 GLM-4.5 系列",
            effort_values=["enabled", "disabled"],
            default_effort="enabled",
            effort_param="zhipu_toggle",
            can_disable_thinking=True,
            is_thinking_model=True,
            max_context=128_000,
            default_context=128_000,
            context_steps=[32_000, 64_000, 128_000],
            supported_protocols=["chat_completions"],
            recommended_protocol="chat_completions",
            doc_note="智谱官方文档：GLM-4.5 支持 128K 上下文，通过 thinking.type 切换深度思考开关（On / Off）。",
        )

    # 6. 火山方舟豆包 Seed 系列
    if explicit_family == "doubao" or (explicit_family is None and ("volces.com" in u or "豆包" in p or "ark" in p)):
        return _profile(
            profile_id="doubao_seed",
            family_label="火山方舟 Doubao-Seed",
            effort_values=["disabled", "minimal", "low", "medium", "high"],
            default_effort="medium",
            effort_param="doubao_effort",
            can_disable_thinking=True,
            is_thinking_model=True,
            max_context=256_000,
            default_context=256_000,
            context_steps=[32_000, 64_000, 128_000, 256_000],
            supported_protocols=["chat_completions", "responses"],
            recommended_protocol="chat_completions",
            doc_note="火山方舟官方文档：Doubao-Seed 1.6 系列支持 256K 上下文，支持关闭思考或设置 minimal / low / medium / high。",
        )

    # 7. OpenAI 系列（同时兼容 OpenRouter 等 openai/gpt-5 前缀写法）
    if explicit_family == "openai" or (explicit_family is None and ("openai" in p or "api.openai.com" in u)):
        if any(tag in leaf for tag in ("gpt-4o", "gpt-4-turbo", "gpt-4.1")):
            max_c = 1_000_000 if "gpt-4.1" in leaf else 128_000
            steps = [32_000, 64_000, 128_000, 512_000, 1_000_000] if max_c == 1_000_000 else [32_000, 64_000, 128_000]
            return _profile(
                profile_id="openai_gpt4",
                family_label="OpenAI GPT-4 系列 (非推理)",
                effort_values=[],
                default_effort="",
                effort_param="none",
                can_disable_thinking=True,
                is_thinking_model=False,
                max_context=max_c,
                default_context=max_c,
                context_steps=steps,
                supported_protocols=["responses", "chat_completions"],
                recommended_protocol="responses",
                doc_note="OpenAI 官方文档：GPT-4o / GPT-4.1 为非推理模型，不支持 reasoning_effort 参数。",
            )
        if any(leaf.startswith(pfx) for pfx in ("o1", "o3", "o4")):
            return _profile(
                profile_id="openai_o_series",
                family_label="OpenAI o3 / o4-mini 推理系列",
                effort_values=["low", "medium", "high"],
                default_effort="medium",
                effort_param="reasoning_effort",
                can_disable_thinking=False,
                is_thinking_model=True,
                max_context=200_000,
                default_context=200_000,
                context_steps=[32_000, 64_000, 128_000, 200_000],
                supported_protocols=["responses", "chat_completions"],
                recommended_protocol="responses",
                doc_note="OpenAI 官方文档：o3 / o4-mini 支持 200K 上下文，reasoning_effort 支持 low / medium / high（推荐使用 Responses API）。",
            )
        if any(tag in leaf for tag in ("gpt-5.2", "gpt-5.3", "gpt-5.4", "codex", "gpt-5-pro")):
            max_c = 1_000_000 if ("5.4" in leaf or "pro" in leaf) else 400_000
            steps = [64_000, 128_000, 200_000, 400_000, 1_000_000] if max_c == 1_000_000 else [64_000, 128_000, 200_000, 400_000]
            return _profile(
                profile_id="openai_gpt5_pro",
                family_label="OpenAI GPT-5.2+ / Codex",
                effort_values=["none", "low", "medium", "high", "xhigh"],
                default_effort="medium",
                effort_param="reasoning_effort",
                can_disable_thinking=True,
                is_thinking_model=True,
                max_context=max_c,
                default_context=min(400_000, max_c),
                context_steps=steps,
                supported_protocols=["responses", "chat_completions"],
                recommended_protocol="responses",
                doc_note="OpenAI 官方文档：GPT-5.2+ / Codex 支持 none / low / medium / high / xhigh 五档 reasoning_effort。",
            )
        return _profile(
            profile_id="openai_gpt5",
            family_label="OpenAI GPT-5 系列",
            effort_values=["minimal", "low", "medium", "high"],
            default_effort="medium",
            effort_param="reasoning_effort",
            can_disable_thinking=False,
            is_thinking_model=True,
            max_context=400_000,
            default_context=400_000,
            context_steps=[64_000, 128_000, 200_000, 400_000],
            supported_protocols=["responses", "chat_completions"],
            recommended_protocol="responses",
            doc_note="OpenAI 官方文档：GPT-5 支持 400K 上下文，reasoning_effort 支持 minimal / low / medium / high（推荐使用 Responses API）。",
        )

    # 8. Qwen3 / Ollama 本地模型
    if "qwen3" in m:
        return _profile(
            profile_id="qwen3",
            family_label="Qwen3 混合思考系列",
            effort_values=["enabled", "disabled"],
            default_effort="enabled",
            effort_param="enable_thinking",
            can_disable_thinking=True,
            is_thinking_model=True,
            max_context=128_000,
            default_context=128_000,
            context_steps=[32_000, 64_000, 128_000],
            supported_protocols=["chat_completions"],
            recommended_protocol="chat_completions",
            doc_note="Qwen3 官方文档：支持 128K 上下文，通过 enable_thinking 开关思考模式（On / Off）。",
        )
    if "ollama" in p or "11434" in u or any(tag in m for tag in ("qwen2.5", "llama", "mistral", "phi")):
        return _profile(
            profile_id="local_non_reasoning",
            family_label="本地标准模型 (无思考档位)",
            effort_values=[],
            default_effort="",
            effort_param="none",
            can_disable_thinking=True,
            is_thinking_model=False,
            max_context=128_000,
            default_context=32_768,
            context_steps=[8_192, 16_384, 32_768, 65_536, 128_000],
            supported_protocols=["chat_completions"],
            recommended_protocol="chat_completions",
            doc_note="常规本地非推理模型默认 32K 上下文，不发送思考强度参数。",
        )

    # 9. 其他自定义 OpenAI 兼容端点兜底
    return _profile(
        profile_id="custom_openai_compat",
        family_label="自定义 OpenAI 兼容模型",
        effort_values=["low", "medium", "high"],
        default_effort="",
        effort_param="reasoning_effort",
        can_disable_thinking=True,
        is_thinking_model=False,
        max_context=1_000_000,
        default_context=128_000,
        context_steps=[32_000, 64_000, 128_000, 200_000, 512_000, 1_000_000],
        supported_protocols=["chat_completions", "responses"],
        recommended_protocol="chat_completions",
        doc_note="通用 OpenAI 兼容模型：留空则沿用服务端默认；如需调节可尝试标准 low / medium / high。",
    )


def build_model_settings_for_effort(
    effort: Optional[str],
    capabilities: dict[str, Any],
) -> Optional[ModelSettings]:
    """按目标模型的官方能力画像，将用户选定的思考强度安全映射为 SDK ModelSettings。"""
    val = (effort or "").strip().lower()
    if not val or not capabilities.get("supports_effort"):
        return None

    allowed = {opt["value"] for opt in capabilities.get("effort_options", [])}
    if val not in allowed:
        # 切换模型时若旧强度不被新模型支持，静默降级为默认而不发非法字段
        return None

    max_out = capabilities.get("default_max_output_tokens")
    param = capabilities.get("effort_param", "reasoning_effort")
    if param == "reasoning_effort":
        return ModelSettings(reasoning=Reasoning(effort=val), max_tokens=max_out)  # type: ignore[arg-type]

    if param == "deepseek_effort":
        if val == "none":
            return ModelSettings(extra_body={"thinking": {"type": "disabled"}}, max_tokens=max_out)
        return ModelSettings(reasoning=Reasoning(effort=val), max_tokens=max_out)  # type: ignore[arg-type]

    if param == "zhipu_toggle":
        return ModelSettings(extra_body={"thinking": {"type": val}}, max_tokens=max_out)

    if param in ("zhipu_effort", "doubao_effort"):
        if val == "disabled":
            return ModelSettings(extra_body={"thinking": {"type": "disabled"}}, max_tokens=max_out)
        return ModelSettings(
            reasoning=Reasoning(effort=val),  # type: ignore[arg-type]
            extra_body={"thinking": {"type": "enabled"}},
            max_tokens=max_out,
        )

    if param == "enable_thinking":
        return ModelSettings(extra_body={"enable_thinking": val == "enabled"}, max_tokens=max_out)

    return None


def build_effective_model_settings(
    effort: Optional[str],
    capabilities: dict[str, Any],
) -> Optional[ModelSettings]:
    """构建运行期实际生效的 ModelSettings：先按官方规格映射思考强度；
    若思考强度留空或属于固定常开思考模型（如 MiniMax-M2.5 / DeepSeek-R1），仍补齐充足 max_tokens，
    避免默认 4096 导致思考耗尽或长回复截断。
    """
    ms = build_model_settings_for_effort(effort, capabilities)
    if ms is not None:
        return ms
    max_out = capabilities.get("default_max_output_tokens")
    if max_out and capabilities.get("is_thinking_model"):
        return ModelSettings(max_tokens=int(max_out))
    return None
