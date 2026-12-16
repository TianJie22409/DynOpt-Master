"""本地 JSONL 轨迹落盘器（第 6 关核心可观测性组件）。

设计目的：
    替代 OpenAI Agents SDK 默认的云端上报处理器：
    - 绝不连接 OpenAI 云端服务器，也无需 `OPENAI_API_KEY`；
    - 完整记录每次运行的 Agent 轮次、工具调用、handoff 交接、护栏触发与耗时，
      按天追加写入 `data/traces/trace_YYYYMMDD.jsonl`，供后续错误归因（E0-E6）与复盘。
"""

from __future__ import annotations

import json
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from agents import set_trace_processors, set_tracing_disabled
from agents.tracing import Span, Trace, TracingProcessor

from dynopt.config import Settings, get_settings

_ACTIVE_PROCESSOR: Optional[LocalJsonlTracingProcessor] = None


def _safe_export(obj: Any, max_str_len: int = 1200) -> Any:
    """将 SDK Span/Trace 数据安全序列化为紧凑 JSON 值，防止大数组或超长文本撑爆日志。"""
    if obj is None or isinstance(obj, (bool, int, float)):
        return obj
    if isinstance(obj, str):
        return obj if len(obj) <= max_str_len else obj[:max_str_len] + "...[truncated]"
    if isinstance(obj, dict):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            key_str = str(k)
            # 脱敏防线：绝不把潜在密钥写入轨迹文件（同时保留 input_tokens/output_tokens 统计字段）
            upper_k = key_str.upper()
            if any(bad in upper_k for bad in ("API_KEY", "SECRET", "PASSWORD", "ACCESS_TOKEN", "AUTH_TOKEN", "USER_TOKEN", "BEARER")):
                out[key_str] = "***REDACTED***"
            else:
                out[key_str] = _safe_export(v, max_str_len=max_str_len)
        return out
    if isinstance(obj, (list, tuple)):
        items = list(obj[:25])
        exported = [_safe_export(x, max_str_len=max_str_len) for x in items]
        if len(obj) > 25:
            exported.append(f"...(+{len(obj) - 25} items)")
        return exported
    if hasattr(obj, "export"):
        try:
            return _safe_export(obj.export(), max_str_len=max_str_len)
        except Exception:
            pass
    if hasattr(obj, "model_dump"):
        try:
            return _safe_export(obj.model_dump(mode="json"), max_str_len=max_str_len)
        except Exception:
            pass
    return _safe_export(str(obj), max_str_len=max_str_len)


class LocalJsonlTracingProcessor(TracingProcessor):
    """纯本地 JSONL 轨迹处理器：每次 Trace 与 Span 起止自动落盘到 `data/traces/*.jsonl`。"""

    def __init__(self, traces_dir: Path | str) -> None:
        self.traces_dir = Path(traces_dir).resolve()
        self.traces_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._event_count = 0

    @property
    def current_log_path(self) -> Path:
        day_tag = datetime.now().strftime("%Y%m%d")
        return self.traces_dir / f"trace_{day_tag}.jsonl"

    @property
    def event_count(self) -> int:
        return self._event_count

    def _write_record(self, record: dict[str, Any]) -> None:
        line = json.dumps(record, ensure_ascii=False)
        with self._lock:
            with self.current_log_path.open("a", encoding="utf-8") as f:
                f.write(line + "\n")
            self._event_count += 1

    def log_custom_event(self, event_type: str, payload: dict[str, Any]) -> None:
        """支持状态机或护栏主动补记一条结构化科研事件（如 E6 拦截、HITL 审批决定）。"""
        self._write_record(
            {
                "event_type": event_type,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "data": _safe_export(payload),
            }
        )

    def on_trace_start(self, trace: Trace) -> None:
        self._write_record(
            {
                "event_type": "trace_start",
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "trace_id": getattr(trace, "trace_id", None),
                "workflow_name": getattr(trace, "name", None),
                "group_id": getattr(trace, "group_id", None),
            }
        )

    def on_trace_end(self, trace: Trace) -> None:
        self._write_record(
            {
                "event_type": "trace_end",
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "trace_id": getattr(trace, "trace_id", None),
                "workflow_name": getattr(trace, "name", None),
            }
        )

    def on_span_start(self, span: Span[Any]) -> None:
        span_data = getattr(span, "span_data", None)
        self._write_record(
            {
                "event_type": "span_start",
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "trace_id": getattr(span, "trace_id", None),
                "span_id": getattr(span, "span_id", None),
                "parent_id": getattr(span, "parent_id", None),
                "span_type": getattr(span_data, "type", type(span_data).__name__) if span_data else None,
            }
        )

    def on_span_end(self, span: Span[Any]) -> None:
        span_data = getattr(span, "span_data", None)
        self._write_record(
            {
                "event_type": "span_end",
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "trace_id": getattr(span, "trace_id", None),
                "span_id": getattr(span, "span_id", None),
                "parent_id": getattr(span, "parent_id", None),
                "span_type": getattr(span_data, "type", type(span_data).__name__) if span_data else None,
                "started_at": getattr(span, "started_at", None),
                "ended_at": getattr(span, "ended_at", None),
                "error": _safe_export(getattr(span, "error", None)),
                "data": _safe_export(span_data),
            }
        )

    def shutdown(self) -> None:
        return None

    def force_flush(self) -> None:
        return None


def enable_local_jsonl_tracing(
    settings: Optional[Settings] = None,
    *,
    traces_dir: Optional[Path | str] = None,
) -> LocalJsonlTracingProcessor:
    """启用纯本地 JSONL 轨迹落盘，完全替换 OpenAI 云端上报（不发任何外网请求）。"""
    global _ACTIVE_PROCESSOR
    cfg = settings or get_settings()
    target_dir = Path(traces_dir) if traces_dir is not None else (cfg.resolved_data_dir / "traces")
    processor = LocalJsonlTracingProcessor(target_dir)
    # 关键：先用 set_trace_processors 替换默认云端导出器，再开启 tracing，绝不连 OpenAI 云端！
    set_trace_processors([processor])
    set_tracing_disabled(False)
    _ACTIVE_PROCESSOR = processor
    return processor


def get_active_tracing_processor() -> Optional[LocalJsonlTracingProcessor]:
    """返回当前已启用的本地 JSONL 处理器（未启用时返回 None）。"""
    return _ACTIVE_PROCESSOR


def reset_local_tracing() -> None:
    """重置本地追踪状态（供单元测试清理现场）。"""
    global _ACTIVE_PROCESSOR
    _ACTIVE_PROCESSOR = None
    set_tracing_disabled(True)
