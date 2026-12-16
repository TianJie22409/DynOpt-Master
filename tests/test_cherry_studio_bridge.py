"""Cherry Studio / OpenAI 兼容 `/v1` 网关全协议零 Token 自动化测试。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, AsyncIterator, Literal

from fastapi.testclient import TestClient

from app.config import WebSettings
from app.main import create_app
from app.routers.openai_compat import _convert_openai_messages_to_sdk_input
from dynopt.context import RunState
from dynopt.runner import ApprovalHandler, StreamEvent

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _make_ws(tmp_path: Path, *, bridge_key: str = "") -> WebSettings:
    data_dir = tmp_path / "data"
    runs_dir = tmp_path / "runs"
    data_dir.mkdir(parents=True, exist_ok=True)
    runs_dir.mkdir(parents=True, exist_ok=True)
    return WebSettings(
        host="127.0.0.1",
        port=8002,
        app_db_path=data_dir / "app.sqlite",
        runs_dir=runs_dir,
        data_dir=data_dir,
        papers_upload_dir=data_dir / "papers",
        uploads_dir=data_dir / "uploads",
        browser_shots_dir=data_dir / "browser_shots",
        default_workspace_root=tmp_path,
        static_dir=PROJECT_ROOT / "static",
        session_secret="cherry_bridge_test_secret",
        openai_bridge_api_key=bridge_key,
    )


def test_cherry_studio_models_streaming_reasoning_artifacts_and_nonstream(tmp_path: Path) -> None:
    """验证 /v1/models、SSE 流式 reasoning_content 折叠流、实验图内嵌链接、非流式 JSON 与模式路由。"""
    ws = _make_ws(tmp_path)
    fig_path = ws.runs_dir / "run_demo" / "trajectory.png"
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig_path.write_bytes(b"\x89PNG\r\n\x1a\nFAKEPNG")

    seen_modes: list[str] = []

    async def fake_runner(
        message: str,
        mode: Literal["chat", "solve"],
        run_state: RunState,
        history: list[Any],
        approval_handler: ApprovalHandler,
    ) -> AsyncIterator[StreamEvent]:
        seen_modes.append(mode)
        run_state.figure_paths.append(str(fig_path))
        yield StreamEvent(event_type="thinking", agent_name="Coordinator", content="分析哈密顿量结构。")
        yield StreamEvent(event_type="tool_call", agent_name="Coordinator", content="call_formulator", metadata={"arguments": '{"problem":"LQR"}'})
        yield StreamEvent(event_type="tool_result", agent_name="Coordinator", content="SymPy OK")
        yield StreamEvent(event_type="text_delta", agent_name="Coordinator", content=f"已收到（{mode}）：$$u^*(t) = -\\lambda(t)$$ -> {message}")
        yield StreamEvent(event_type="done", agent_name="Coordinator", content="")

    app = create_app(web_settings=ws, custom_runner=fake_runner)
    client = TestClient(app)

    # 1. GET /v1/models
    r_models = client.get("/v1/models", headers={"Authorization": "Bearer sk-dynopt-local"})
    assert r_models.status_code == 200
    ids = [m["id"] for m in r_models.json()["data"]]
    assert ids == ["dynopt-master", "dynopt-solve", "dynopt-fast", "dynopt-deep"]

    # 2. 流式 SSE（stream=True + include_usage=True）
    with client.stream(
        "POST",
        "/v1/chat/completions",
        headers={"Authorization": "Bearer sk-dynopt-local"},
        json={
            "model": "dynopt-solve",
            "stream": True,
            "stream_options": {"include_usage": True},
            "messages": [{"role": "user", "content": "求解 1D LQR"}],
        },
    ) as resp:
        assert resp.status_code == 200
        raw = resp.read().decode("utf-8")

    assert "data: [DONE]" in raw
    chunks = [
        json.loads(line[6:])
        for line in raw.splitlines()
        if line.startswith("data: ") and line[6:].strip() != "[DONE]"
    ]
    reasoning_all = "".join(c["choices"][0]["delta"].get("reasoning_content", "") for c in chunks)
    content_all = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks)
    assert "分析哈密顿量结构" in reasoning_all
    assert "call_formulator" in reasoning_all
    assert "$$u^*(t) = -\\lambda(t)$$" in content_all
    assert "/v1/artifacts?path=" in content_all
    assert chunks[-1]["choices"][0]["finish_reason"] == "stop"
    assert chunks[-1]["usage"]["total_tokens"] > 0
    assert seen_modes[-1] == "solve"

    # 3. 产物安全预览接口 & Path-Jail 拦截
    r_art = client.get("/v1/artifacts", params={"path": str(fig_path)})
    assert r_art.status_code == 200 and r_art.content.startswith(b"\x89PNG")
    assert client.get("/v1/artifacts", params={"path": str(ws.app_db_path)}).status_code == 403
    assert client.get("/v1/artifacts", params={"path": str(PROJECT_ROOT / "README.md")}).status_code == 403

    # 4. 非流式 JSON（stream=False + /solve 前缀）
    r_non = client.post(
        "/v1/chat/completions",
        json={
            "model": "dynopt-master",
            "stream": False,
            "messages": [{"role": "user", "content": "/solve Duffing 振子"}],
        },
    )
    assert r_non.status_code == 200
    body = r_non.json()
    assert body["object"] == "chat.completion"
    assert "call_formulator" in body["choices"][0]["message"]["reasoning_content"]
    assert "Duffing 振子" in body["choices"][0]["message"]["content"]
    assert seen_modes[-1] == "solve"


def test_cherry_studio_multimodal_conversion_auth_cors_and_probe(tmp_path: Path) -> None:
    """验证 Cherry Studio 多模态 image_url 转换、可选 Bearer Key 鉴权、CORS 预检与连通探针。"""
    # 1. 多模态消息与 system 提示词转换
    sdk_items, latest_text, has_img = _convert_openai_messages_to_sdk_input(
        [
            {"role": "system", "content": "请尽量简洁"},
            {"role": "user", "content": "你好"},
            {"role": "assistant", "content": "你好，请问要研究什么控制问题？"},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "推导图里的系统"},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
                ],
            },
        ]
    )
    assert has_img is True
    assert latest_text == "推导图里的系统"
    assert len(sdk_items) == 3
    last_blocks = sdk_items[-1]["content"]
    assert last_blocks[0]["type"] == "input_text"
    assert "请尽量简洁" in last_blocks[0]["text"]
    assert last_blocks[1] == {"type": "input_image", "image_url": "data:image/png;base64,AAAA"}

    # 2. 启用 DYNOPT_API_KEY 时的鉴权保护 + Cherry Studio 检查按钮快速探针 + CORS
    ws = _make_ws(tmp_path, bridge_key="sk-my-cherry-secret")
    app = create_app(web_settings=ws)
    client = TestClient(app)

    assert client.get("/v1/models").status_code == 401
    assert client.get("/v1/models", headers={"Authorization": "Bearer wrong"}).status_code == 401
    assert client.get("/v1/models", headers={"Authorization": "Bearer sk-my-cherry-secret"}).status_code == 200

    # Cherry Studio 点击「检查」发出的极短探针（零 Token 秒过）
    r_probe = client.post(
        "/v1/chat/completions",
        headers={"Authorization": "Bearer sk-my-cherry-secret"},
        json={
            "model": "dynopt-master",
            "stream": False,
            "max_tokens": 5,
            "messages": [{"role": "user", "content": "hi"}],
        },
    )
    assert r_probe.status_code == 200
    assert "DynOpt-Master" in r_probe.json()["choices"][0]["message"]["content"]

    # CORS 预检放行本地客户端
    r_opt = client.options(
        "/v1/chat/completions",
        headers={
            "Origin": "http://localhost:5173",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "authorization,content-type",
        },
    )
    assert r_opt.status_code == 200
    assert r_opt.headers.get("access-control-allow-origin") == "http://localhost:5173"
