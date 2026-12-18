"""7 项工作台精进能力全链路零 Token 自动化测试：
1. 斜杠 `/` 全量联想（内置命令 + 本地 `.agents/skills` + 外接插件）
2. 本地 `.agents/skills` 零拷贝发现与按需加载（实测发现本机全部技能且不写原目录）
3. `zrtagent` 同款模型配置中心 CRUD、掩码脱敏、默认切换与跨用户隔离
4. 多项目工作区（插入/新建目录）、文件树侧边栏、受 Path-Jail 保护的文件编辑器与控制终端（含 cd 持久化与高危拦截）
5. 内置浏览器网页抽取、反 iframe 判定与非法协议拦截
6. 多模态图片上传、Pillow 魔数校验、Base64 Data URL 构造与刷新无损回显
7. 外接 Agent 插件（codex / qoder / doubao / antigravity / dsh / claude + 自定义 CLI 真调）
"""

from __future__ import annotations

import io
import json
import re
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any, AsyncIterator, Literal

from fastapi.testclient import TestClient
from PIL import Image

from app.config import WebSettings
from app.main import create_app
from app.model_catalog import (
    build_model_settings_for_effort,
    format_context_window,
    get_model_capabilities,
    parse_context_window,
)
from dynopt.context import RunState
from dynopt.multimodal import build_multimodal_user_item
from dynopt.plugins import set_plugins_config_path
from dynopt.runner import ApprovalHandler, StreamEvent
from dynopt.skills import discover_skills, set_skill_search_dirs

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _make_isolated_ws(tmp_path: Path) -> WebSettings:
    data_dir = tmp_path / "data"
    runs_dir = tmp_path / "runs"
    ws_root = tmp_path / "default_proj"
    data_dir.mkdir(parents=True, exist_ok=True)
    runs_dir.mkdir(parents=True, exist_ok=True)
    ws_root.mkdir(parents=True, exist_ok=True)
    (ws_root / "hello.py").write_text("print('hello')\n", encoding="utf-8")
    return WebSettings(
        host="127.0.0.1",
        port=8002,
        app_db_path=data_dir / "app.sqlite",
        runs_dir=runs_dir,
        data_dir=data_dir,
        papers_upload_dir=data_dir / "papers",
        uploads_dir=data_dir / "uploads",
        browser_shots_dir=data_dir / "browser_shots",
        default_workspace_root=ws_root,
        static_dir=PROJECT_ROOT / "static",
        session_secret="upgrade_suite_secret_key",
    )


def _fetch_spa_bundle(client: TestClient) -> tuple[str, str, str]:
    """拉取 GET / 页面并校验其引用的 React + Vite 构建 JS/CSS 资产均可 HTTP 200 返回。"""
    resp = client.get("/")
    assert resp.status_code == 200
    assert resp.headers.get("cache-control") == "no-store"
    html = resp.text

    js_parts: list[str] = []
    for src in re.findall(r'<script[^>]+src="(/static/[^"]+)"', html):
        r = client.get(src)
        assert r.status_code == 200, f"JS asset missing: {src}"
        js_parts.append(r.text)

    css_parts: list[str] = []
    for href in re.findall(r'<link[^>]+href="(/static/dist/[^"]+\.css)"', html):
        r = client.get(href)
        assert r.status_code == 200, f"CSS asset missing: {href}"
        css_parts.append(r.text)

    return html, "\n".join(js_parts), "\n".join(css_parts)


def _login_client(app, username: str = "tester1", password: str = "pass1234") -> TestClient:
    client = TestClient(app)
    r = client.post("/api/auth/register", json={"username": username, "password": password})
    assert r.status_code == 200
    return client


def test_real_local_agents_skills_zero_copy_discovery() -> None:
    """验证零拷贝自动发现本机 ~/.agents/skills 中的全部技能（不修改原目录）。"""
    global_dir = Path.home() / ".agents" / "skills"
    if not global_dir.is_dir():
        return
    skills = discover_skills()
    assert len(skills) >= 20, f"应发现本机大量 .agents 技能，实际仅 {len(skills)}"
    names = {s.name.lower() for s in skills}
    assert any("research" in n or "writing" in n or "pdf" in n for n in names)


def test_slash_commands_and_isolated_skills_loading(tmp_path: Path) -> None:
    """验证 /api/commands 返回内置命令 + 本地技能 + 外接插件，且支持按名加载完整 SKILL.md。"""
    skills_dir = tmp_path / "fake_skills"
    s1 = skills_dir / "optimal-control-pro"
    s1.mkdir(parents=True)
    (s1 / "SKILL.md").write_text(
        "---\nname: optimal-control-pro\ndescription: >\n  Solve HJB and MFG problems cleanly.\n---\n\n# Step 1\nUse SymPy.\n",
        encoding="utf-8",
    )
    set_skill_search_dirs([skills_dir])
    set_plugins_config_path(tmp_path / "plugins.json")
    try:
        app = create_app(web_settings=_make_isolated_ws(tmp_path))
        client = _login_client(app)

        cmds = client.get("/api/commands").json()
        assert cmds["builtin_count"] >= 15
        assert cmds["skill_count"] == 1
        assert cmds["plugin_count"] >= 6
        cmd_names = [c["name"] for c in cmds["commands"]]
        assert "solve" in cmd_names
        assert "models" in cmd_names
        assert "terminal" in cmd_names
        assert "browser" in cmd_names
        assert "skill optimal-control-pro" in cmd_names
        assert "plugin codex" in cmd_names
        assert "plugin dsh" in cmd_names

        # 详情加载接口
        det = client.get("/api/skills/optimal-control-pro").json()
        assert det["skill"]["name"] == "optimal-control-pro"
        assert "Use SymPy." in det["skill"]["content"]
    finally:
        set_skill_search_dirs(None)
        set_plugins_config_path(None)


def test_zrtagent_style_model_configs_crud_masking_and_isolation(tmp_path: Path) -> None:
    """验证 zrtagent 同款模型调配 CRUD、API Key 强制掩码、留空保留原 Key、设默认与跨用户隔离。"""
    app = create_app(web_settings=_make_isolated_ws(tmp_path))
    c_alice = _login_client(app, "alice", "pass1234")
    c_bob = _login_client(app, "bob", "pass1234")

    # 预设列表
    presets = c_alice.get("/api/models/presets").json()
    assert len(presets["presets"]) >= 5

    # 新增第 1 个模型 -> 自动成为默认，且绝不回传明文 Key
    raw_secret = "sk-minimax-super-secret-99887766"
    r1 = c_alice.post(
        "/api/models",
        json={
            "name": "MiniMax 主力",
            "provider": "MiniMax",
            "protocol": "chat_completions",
            "base_url": "https://api.minimax.cn/v1",
            "api_key": raw_secret,
            "model": "MiniMax-M4",
            "reasoning_effort": "medium",
            "context_window": 200000,
        },
    )
    assert r1.status_code == 200
    m1 = r1.json()["model"]
    assert m1["is_default"] is True
    assert raw_secret not in json.dumps(m1)
    assert "****" in m1["api_key_masked"]

    # 修改时 api_key 留空 -> 必须沿用原 Key
    r_upd = c_alice.put(
        f"/api/models/{m1['config_id']}",
        json={
            "name": "MiniMax 主力(高思考)",
            "provider": "MiniMax",
            "protocol": "chat_completions",
            "base_url": "https://api.minimax.cn/v1",
            "api_key": "",
            "model": "MiniMax-M4",
            "reasoning_effort": "high",
            "context_window": 200000,
        },
    )
    assert r_upd.status_code == 200
    assert r_upd.json()["model"]["reasoning_effort"] == "high"
    assert r_upd.json()["model"]["api_key_masked"] == m1["api_key_masked"]

    # 新增第 2 个模型并切换默认
    r2 = c_alice.post(
        "/api/models",
        json={
            "name": "DeepSeek R1",
            "provider": "DeepSeek",
            "protocol": "chat_completions",
            "base_url": "https://api.deepseek.com/v1",
            "api_key": "sk-deepseek-1122334455",
            "model": "deepseek-reasoner",
            "context_window": 128000,
        },
    )
    m2 = r2.json()["model"]
    assert m2["is_default"] is False
    assert c_alice.post(f"/api/models/{m2['config_id']}/default").status_code == 200

    # 跨用户隔离：Bob 无法查看/修改/删除 Alice 的模型
    assert c_bob.get("/api/models").json()["models"] == []
    assert c_bob.delete(f"/api/models/{m2['config_id']}").status_code == 404

    # 删除默认模型 m2 -> m1 自动顶上成为默认
    assert c_alice.delete(f"/api/models/{m2['config_id']}").status_code == 200
    listed = c_alice.get("/api/models").json()["models"]
    assert len(listed) == 1 and listed[0]["is_default"] is True


def test_workspace_project_create_attach_file_editor_and_terminal(tmp_path: Path) -> None:
    """验证新建/插入项目目录、文件侧边栏读写、Path-Jail 防越权以及集成终端 cd 持久化与高危拦截。"""
    ws_cfg = _make_isolated_ws(tmp_path)
    app = create_app(web_settings=ws_cfg)
    client = _login_client(app)

    # 1. 默认工作区文件树与读取
    w_list = client.get("/api/workspace/list").json()
    assert w_list["active"]["name"] == "default_proj"
    tree = client.get("/api/workspace/tree").json()
    assert any(e["name"] == "hello.py" for e in tree["entries"])

    # 2. 新建一个项目目录并自动激活
    new_parent = tmp_path / "my_projects"
    new_parent.mkdir()
    # 空文件夹名或非法字符应返回可读中文提示（而非让前端把 422 数组显示成 [object Object]）
    r_empty = client.post(
        "/api/workspace/create",
        json={"parent_dir": str(new_parent), "folder_name": "", "init_readme": True},
    )
    assert r_empty.status_code == 400
    assert isinstance(r_empty.json().get("detail"), str) and "文件夹" in r_empty.json()["detail"]

    r_bad = client.post(
        "/api/workspace/create",
        json={"parent_dir": str(new_parent), "folder_name": "bad:name*?", "init_readme": True},
    )
    assert r_bad.status_code == 400
    assert isinstance(r_bad.json().get("detail"), str)

    # 带引号复制的 Windows 父目录路径也应自动清洗并成功创建
    r_create = client.post(
        "/api/workspace/create",
        json={"parent_dir": f'"{new_parent}"', "folder_name": "pde_lab", "init_readme": True},
    )
    assert r_create.status_code == 200
    assert (new_parent / "pde_lab" / "README.md").is_file()

    # 3. 在新项目中写代码文件并读回 + Path-Jail 拦截越权路径
    r_save = client.post(
        "/api/workspace/file",
        json={"rel_path": "src/solver.py", "content": "x = 42\n", "is_dir": False},
    )
    assert r_save.status_code == 200
    r_read = client.get("/api/workspace/file", params={"rel_path": "src/solver.py"})
    assert r_read.status_code == 200 and "x = 42" in r_read.json()["content"]
    assert client.get("/api/workspace/file", params={"rel_path": "../../escape.txt"}).status_code == 403

    # 4. 集成控制终端：真实执行命令 + cd 目录持久化 + 高危命令 403 拦截
    r_exec = client.post("/api/terminal/exec", json={"command": "echo DYNOPT_TERM_OK", "shell": "cmd"})
    assert r_exec.status_code == 200
    assert r_exec.json()["returncode"] == 0
    assert "DYNOPT_TERM_OK" in r_exec.json()["stdout"]

    r_cd = client.post("/api/terminal/exec", json={"command": "cd src"})
    assert r_cd.status_code == 200 and r_cd.json()["returncode"] == 0
    assert Path(r_cd.json()["cwd"]).name == "src"

    assert client.post("/api/terminal/exec", json={"command": "format c:"}).status_code == 403


def test_builtin_browser_fetch_and_protocol_guard(tmp_path: Path) -> None:
    """验证内置浏览器抓取本地真实测试网页、剥离脚本、识别反 iframe 响应头并拦截非 http 协议。"""

    class _MiniHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            html = (
                b"<html><head><title>Optimal Control Note</title><script>var secret=1;</script></head>"
                b"<body><h1>Hamilton-Jacobi-Bellman</h1><p>Viscosity solutions verified.</p>"
                b"<a href='/paper.html'>Read Paper</a></body></html>"
            )
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("X-Frame-Options", "DENY")
            self.end_headers()
            self.wfile.write(html)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    httpd = HTTPServer(("127.0.0.1", 0), _MiniHandler)
    port = httpd.server_address[1]
    th = threading.Thread(target=httpd.serve_forever, daemon=True)
    th.start()
    try:
        app = create_app(web_settings=_make_isolated_ws(tmp_path))
        client = _login_client(app)

        r = client.post("/api/browser/fetch", json={"url": f"http://127.0.0.1:{port}/", "capture_screenshot": False})
        assert r.status_code == 200
        body = r.json()
        assert body["title"] == "Optimal Control Note"
        assert body["iframe_allowed"] is False
        assert "Viscosity solutions verified." in body["text_content"]
        assert "var secret" not in body["text_content"]
        assert any(lk["text"] == "Read Paper" for lk in body["links"])

        # 非法 file:// 协议必须拒绝
        assert client.post("/api/browser/fetch", json={"url": "file:///C:/Windows/win.ini"}).status_code == 400
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_multimodal_image_upload_encode_and_chat_persistence(tmp_path: Path) -> None:
    """验证多模态图片上传、伪图片拦截、Base64 Data URL 组装与会话无损回显。"""

    async def fake_vision_runner(
        message: str,
        mode: Literal["chat", "solve"],
        run_state: RunState,
        history: list[Any],
        approval_handler: ApprovalHandler,
    ) -> AsyncIterator[StreamEvent]:
        yield StreamEvent(event_type="text_delta", agent_name="Coordinator", content=f"已读取图片并分析：{message}")
        yield StreamEvent(event_type="done", agent_name="Coordinator", content="")

    ws = _make_isolated_ws(tmp_path)
    app = create_app(web_settings=ws, custom_runner=fake_vision_runner)
    client = _login_client(app)

    # 造一张真实 PNG 图片
    buf = io.BytesIO()
    Image.new("RGB", (64, 48), color=(30, 90, 200)).save(buf, format="PNG")
    png_bytes = buf.getvalue()

    r_up = client.post("/api/uploads/image", files={"file": ("phase.png", png_bytes, "image/png")})
    assert r_up.status_code == 200
    img = r_up.json()["image"]
    assert img["width"] == 64 and img["height"] == 48
    assert client.get(img["url"]).status_code == 200

    # 伪造图片内容必须被 Pillow 魔数检验拦截
    r_bad = client.post("/api/uploads/image", files={"file": ("fake.png", b"not_a_real_image", "image/png")})
    assert r_bad.status_code == 400

    # 验证多模态 SDK 输入块格式
    saved_path = ws.resolved_uploads_dir / img["image_id"]
    mm_item = build_multimodal_user_item("请推导图中的相图方程", [saved_path])
    assert mm_item["role"] == "user"
    assert mm_item["content"][0]["type"] == "input_text"
    assert mm_item["content"][1]["type"] == "input_image"
    assert mm_item["content"][1]["image_url"].startswith("data:image/png;base64,")

    # 带图发消息并验证刷新回放保留图片 URL
    chat_id = client.post("/api/chats", json={"title": "多模态读图", "mode": "chat"}).json()["chat"]["chat_id"]
    with client.stream(
        "POST",
        f"/api/chats/{chat_id}/stream",
        json={"message": "读取这张相图", "mode": "chat", "images": [img["image_id"]]},
    ) as resp:
        assert resp.status_code == 200
        _ = resp.read()

    reloaded = client.get(f"/api/chats/{chat_id}").json()["chat"]
    user_items = [it for it in reloaded["items"] if it["event_type"] == "user_message"]
    assert len(user_items) == 1
    assert user_items[0]["payload"]["images"] == [img["url"]]


def test_external_agent_plugins_hub_and_cli_invocation(tmp_path: Path) -> None:
    """验证 6 大外接 Agent 预设插件及自定义 CLI 插件增删改与真实子进程调用。"""
    set_plugins_config_path(tmp_path / "external_plugins.json")
    try:
        app = create_app(web_settings=_make_isolated_ws(tmp_path))
        client = _login_client(app)

        listed = client.get("/api/plugins").json()
        ids = {p["plugin_id"] for p in listed["plugins"]}
        for expected in ("codex", "qoder", "doubao", "antigravity", "dsh", "claude"):
            assert expected in ids

        # 注册一个真实的零 Token Python CLI 模拟外接 Agent 插件并调用验证
        r_add = client.post(
            "/api/plugins",
            json={
                "plugin_id": "echo_agent",
                "display_name": "Echo Bridge Agent",
                "kind": "cli",
                "description": "Local echo test connector",
                "enabled": True,
                "executable": sys.executable,
                "args_template": ["-c", "import sys; print('BRIDGE_ECHO:' + sys.argv[1])", "{prompt}"],
            },
        )
        assert r_add.status_code == 200
        assert r_add.json()["plugin"]["available"] is True

        r_inv = client.post("/api/plugins/echo_agent/invoke", json={"prompt": "verify_hjb_ok"})
        assert r_inv.status_code == 200
        res = r_inv.json()["result"]
        assert res["ok"] is True
        assert "BRIDGE_ECHO:verify_hjb_ok" in res["output"]

        assert client.delete("/api/plugins/echo_agent").status_code == 200
    finally:
        set_plugins_config_path(None)


def test_collapsible_hideable_process_ui_and_thinking_coalescing(tmp_path: Path) -> None:
    """验证外壳支持一键隐藏/折叠思考过程与工具调用，且连续 thinking 流在落库时自动合并防刷屏。"""

    async def fake_thinking_runner(
        message: str,
        mode: Literal["chat", "solve"],
        run_state: RunState,
        history: list[Any],
        approval_handler: ApprovalHandler,
    ) -> AsyncIterator[StreamEvent]:
        yield StreamEvent(event_type="thinking", agent_name="Coordinator", stage="思考过程", content="先分析系统结构，")
        yield StreamEvent(event_type="thinking", agent_name="Coordinator", stage="思考过程", content="再调用工具核对。")
        yield StreamEvent(
            event_type="tool_call",
            agent_name="Coordinator",
            stage="stage1",
            content="search_research_literature",
            metadata={"arguments": '{"query": "LQR"}'},
        )
        yield StreamEvent(event_type="tool_result", agent_name="Coordinator", stage="stage1", content="命中 2 篇文献")
        yield StreamEvent(
            event_type="text_delta",
            agent_name="Coordinator",
            content="<think>核对边界条件完成。</think>这是最终清晰的科研结论。",
        )
        yield StreamEvent(event_type="done", agent_name="Coordinator", content="")

    app = create_app(web_settings=_make_isolated_ws(tmp_path), custom_runner=fake_thinking_runner)
    client = _login_client(app)

    # 1. 验证 React 前端构建产物包含隐藏开关、过程折叠容器与 <think> 拆分逻辑
    _html, bundle_js, bundle_css = _fetch_spa_bundle(client)
    assert "btnToggleProcess" in bundle_js
    assert "process-fold-block" in bundle_js
    assert "hide-process" in bundle_js
    assert "<think>" in bundle_js
    assert ".hide-process .process-fold-block" in bundle_css

    # 2. 验证 SSE 实时推送 thinking，而落库合并为 1 条 thinking 记录（不刷屏）
    chat_id = client.post("/api/chats", json={"title": "过程折叠测试", "mode": "chat"}).json()["chat"]["chat_id"]
    with client.stream("POST", f"/api/chats/{chat_id}/stream", json={"message": "帮我求解一个控制问题", "mode": "chat"}) as resp:
        assert resp.status_code == 200
        raw_sse = resp.read().decode("utf-8")
    assert '"event_type": "thinking"' in raw_sse
    assert '"event_type": "tool_call"' in raw_sse

    items = client.get(f"/api/chats/{chat_id}").json()["chat"]["items"]
    thinking_items = [it for it in items if it["event_type"] == "thinking"]
    assert len(thinking_items) == 1
    assert thinking_items[0]["payload"]["content"] == "先分析系统结构，再调用工具核对。"
    assert any(it["event_type"] == "tool_call" for it in items)
    assert any(it["event_type"] == "tool_result" for it in items)


def test_km_context_units_official_model_capabilities_and_composer_picker(tmp_path: Path) -> None:
    """验证 K/M 上下文单位解析展示、各厂商官方思考强度画像、配置接口及底部浮窗覆盖参数。"""
    # 1. K/M 单位解析与展示
    assert parse_context_window("128K") == 128_000
    assert parse_context_window("200k") == 200_000
    assert parse_context_window("1M") == 1_000_000
    assert parse_context_window("1.5M") == 1_500_000
    assert format_context_window(32_768) == "32K"
    assert format_context_window(204_800) == "200K"
    assert format_context_window(1_000_000) == "1M"
    assert format_context_window(1_048_576) == "1M"

    # 2. 官方文档能力画像与底层 SDK ModelSettings 安全映射
    mm4 = get_model_capabilities("MiniMax-M4", "MiniMax", "https://api.minimax.cn/v1")
    assert mm4["max_context_label"] == "1M"
    assert [o["value"] for o in mm4["effort_options"]] == ["low", "medium", "high", "xhigh", "max"]
    assert mm4["can_disable_thinking"] is False
    # 禁止对 MiniMax-M4 下发 none（防 400），但允许 xhigh / max
    assert build_model_settings_for_effort("none", mm4) is None
    ms_xhigh = build_model_settings_for_effort("xhigh", mm4)
    assert ms_xhigh is not None and ms_xhigh.reasoning is not None and ms_xhigh.reasoning.effort == "xhigh"

    mm25 = get_model_capabilities("MiniMax-M2.5", "MiniMax")
    assert mm25["supports_effort"] is False and mm25["max_context_label"] == "200K"

    gem4 = get_model_capabilities("gemini-4-neon", "Google Gemini")
    assert [o["value"] for o in gem4["effort_options"]] == ["minimal", "low", "medium", "high", "xhigh"]

    ds4 = get_model_capabilities("deepseek-v4-pro", "DeepSeek")
    assert [o["value"] for o in ds4["effort_options"]] == ["none", "low", "high", "max"]
    ms_ds_off = build_model_settings_for_effort("none", ds4)
    assert ms_ds_off is not None and ms_ds_off.extra_body == {"thinking": {"type": "disabled"}}

    # 跨网关托管模型优先按模型名识别（例如 MiniMax 端点里的 deepseek-flash 必须与官方 deepseek-flash 档位与上下文完全一致）
    ds_official = get_model_capabilities("deepseek-flash", "DeepSeek", "https://api.deepseek.com/v1")
    ds_via_minimax = get_model_capabilities("deepseek-flash", "MiniMax", "https://api.minimax.cn/v1")
    assert ds_via_minimax == ds_official
    assert [o["value"] for o in ds_via_minimax["effort_options"]] == ["none", "low", "high", "max"]
    assert [o["tokens"] for o in ds_via_minimax["context_options"]] == [64_000, 128_000, 256_000, 512_000, 1_000_000]

    glm53 = get_model_capabilities("glm-5.3", "智谱 GLM")
    assert [o["value"] for o in glm53["effort_options"]] == ["low", "high", "max"]
    assert glm53["can_disable_thinking"] is False

    glm45 = get_model_capabilities("glm-4.5", "智谱 GLM")
    ms_glm_off = build_model_settings_for_effort("disabled", glm45)
    assert ms_glm_off is not None and ms_glm_off.extra_body == {"thinking": {"type": "disabled"}}

    gpt4o = get_model_capabilities("gpt-4o", "OpenAI")
    assert gpt4o["supports_effort"] is False

    # 3. 端到端 API：用 "1M" 字符串创建模型 + /api/models/capabilities + 对话流式覆盖思考强度与上下文
    async def fake_runner(
        message: str,
        mode: Literal["chat", "solve"],
        run_state: RunState,
        history: list[Any],
        approval_handler: ApprovalHandler,
    ) -> AsyncIterator[StreamEvent]:
        yield StreamEvent(event_type="text_delta", agent_name="Coordinator", content="ok")
        yield StreamEvent(event_type="done", agent_name="Coordinator", content="ok")

    app = create_app(web_settings=_make_isolated_ws(tmp_path), custom_runner=fake_runner)
    client = _login_client(app)

    r_cap = client.get("/api/models/capabilities", params={"model": "claude-opus-5-5", "provider": "Anthropic"})
    assert r_cap.status_code == 200
    assert [o["value"] for o in r_cap.json()["capabilities"]["effort_options"]] == ["low", "medium", "high", "xhigh", "max"]

    r_add = client.post(
        "/api/models",
        json={
            "name": "MiniMax M4 满血",
            "provider": "MiniMax",
            "protocol": "chat_completions",
            "base_url": "https://api.minimax.cn/v1",
            "api_key": "sk-test-minimax-km-unit",
            "model": "MiniMax-M4",
            "reasoning_effort": "xhigh",
            "context_window": "1M",
        },
    )
    assert r_add.status_code == 200
    m = r_add.json()["model"]
    assert m["context_window"] == 1_000_000
    assert m["context_window_label"] == "1M"
    assert m["reasoning_effort"] == "xhigh"
    assert m["capabilities"]["profile_id"] == "minimax_m4"

    chat_id = client.post("/api/chats", json={"title": "底部选参测试", "mode": "chat"}).json()["chat"]["chat_id"]
    with client.stream(
        "POST",
        f"/api/chats/{chat_id}/stream",
        json={
            "message": "测试上下文和思考强度覆盖",
            "mode": "chat",
            "model_config_id": m["config_id"],
            "reasoning_effort": "max",
            "context_window": "512K",
        },
    ) as resp:
        assert resp.status_code == 200
        _ = resp.read()

    reloaded = client.get(f"/api/chats/{chat_id}").json()["chat"]
    u_item = [it for it in reloaded["items"] if it["event_type"] == "user_message"][0]
    assert u_item["payload"]["reasoning_effort"] == "max"
    assert u_item["payload"]["context_window"] == 512_000
    assert u_item["payload"]["context_window_label"] == "512K"

    # 4. 校验 React 前端构建产物包含聊天框底部选择器、Thinking effort / Context window 浮窗及 K/M 控件
    _html, bundle_js, _bundle_css = _fetch_spa_bundle(client)
    assert "composerModelTrigger" in bundle_js
    assert "modelPickerPopover" in bundle_js
    assert "modelPickerListPane" in bundle_js
    assert "modelPickerConfigPane" in bundle_js
    assert "Thinking effort" in bundle_js
    assert "Context window" in bundle_js
    assert "mCtxNum" in bundle_js
    assert "mCtxUnit" in bundle_js
    # 回归防抖门禁：底部锚定的双栏模型选择器绝不能退回 items-start，必须底部对齐 + 右栏定高隔离
    assert "bottom-[calc(100%+8px)] left-0 z-40 flex items-start gap-2" not in bundle_js
    assert "bottom-[calc(100%+8px)] left-0 z-40 flex origin-bottom-left items-end gap-2" in bundle_js
    assert "h-[min(380px,calc(100vh-140px))] w-[256px] shrink-0 flex-col" in bundle_js


def test_host_directory_browser_and_collapsible_left_right_rails(tmp_path: Path) -> None:
    """验证本机目录逐级浏览接口、左右双侧栏可独立隐藏折叠与项目工作区右置布局。"""
    sub_a = tmp_path / "host_lab" / "alpha_proj"
    sub_b = tmp_path / "host_lab" / "beta_proj"
    sub_a.mkdir(parents=True)
    sub_b.mkdir(parents=True)
    (tmp_path / "host_lab" / "note.txt").write_text("file should not appear in dirs list", encoding="utf-8")

    app = create_app(web_settings=_make_isolated_ws(tmp_path))
    client = _login_client(app)

    # 1. 空路径返回本机盘符列表 + 快捷入口
    r_root = client.get("/api/workspace/browse")
    assert r_root.status_code == 200
    root_data = r_root.json()
    assert len(root_data["drives"]) >= 1
    assert len(root_data["shortcuts"]) >= 1
    assert all(d["is_drive"] is True for d in root_data["dirs"])

    # 2. 浏览真实临时目录：仅返回子目录，不混入普通文件，并给出上级路径
    r_sub = client.get("/api/workspace/browse", params={"path": str(tmp_path / "host_lab")})
    assert r_sub.status_code == 200
    sub_data = r_sub.json()
    dir_names = [d["name"] for d in sub_data["dirs"]]
    assert dir_names == ["alpha_proj", "beta_proj"]
    assert Path(sub_data["parent_path"]).resolve() == tmp_path.resolve()

    # 3. 不存在目录返回 400
    assert client.get("/api/workspace/browse", params={"path": str(tmp_path / "does_not_exist_xyz")}).status_code == 400

    # 4. 校验 React 前端：Unslop 实验室中性表面与科研钴蓝配色变量、Flexbox 左右可独立折叠侧栏、右侧项目工作区与本机目录浏览器
    _html, bundle_js, bundle_css = _fetch_spa_bundle(client)
    assert "--accent:#06c" in bundle_css or "--accent:#0066cc" in bundle_css or "--accent: #0066cc" in bundle_css
    assert ".surface-panel" in bundle_css
    assert ".task-island" in bundle_css
    assert "grid-template-columns: 0px" not in bundle_css
    assert "leftRail" in bundle_js
    assert "btnToggleLeftRail" in bundle_js
    assert "btnToggleRightRail" in bundle_js
    assert "fileRail" in bundle_js
    assert "dirBrowseList" in bundle_js
    assert "/api/workspace/pick-native" in bundle_js


def test_offline_katex_assets_and_latex_stream_protection(tmp_path: Path) -> None:
    """验证本地离线 KaTeX 资产可直出 HTTP 200，且流式过滤器完整保护各类 LaTeX 数学定界符。"""
    from dynopt.streaming import HumanStyleStreamFilter

    # 1. 验证流式去 AI 味过滤器完整保护 $...$ / $$...$$ / \(...\) / \[...\] / \begin{align}
    raw = (
        "**核心结论**——对于系统 \\(\\dot{x} = -x + u\\)，"
        "其哈密顿量为 $H(x,u,\\lambda) = \\lambda(-x+u) + x^2 + u^2$，"
        "HJB 方程为：\n"
        "$$\\frac{\\partial V}{\\partial t} + \\min_u H = 0$$\n"
        "\\begin{align}\n\\dot{\\lambda} &= -\\frac{\\partial H}{\\partial x} \\\\\n u^* &= -\\frac{1}{2}\\lambda\n\\end{align}"
    )
    flt = HumanStyleStreamFilter()
    chunks = [raw[i : i + 7] for i in range(0, len(raw), 7)]
    cleaned = "".join(flt.feed(c) for c in chunks) + flt.flush()
    assert "**" not in cleaned and "——" not in cleaned
    assert r"\(\dot{x} = -x + u\)" in cleaned
    assert r"$H(x,u,\lambda) = \lambda(-x+u) + x^2 + u^2$" in cleaned
    assert r"$$\frac{\partial V}{\partial t} + \min_u H = 0$$" in cleaned
    assert r"\begin{align}" in cleaned and r"\end{align}" in cleaned

    # 2. 验证本地离线 KaTeX 资产与 React 前端（remark-math + rehype-katex）引用
    app = create_app(web_settings=_make_isolated_ws(tmp_path))
    client = _login_client(app)
    html, bundle_js, bundle_css = _fetch_spa_bundle(client)
    assert "/static/vendor/katex/katex.min.css" in html
    assert ".katex-display" in bundle_css
    assert "dynopt-prose" in bundle_js
    assert "btnCancelRun" in bundle_js
    assert "AbortController" in bundle_js

    assert client.get("/static/vendor/katex/katex.min.css").status_code == 200
    assert client.get("/static/vendor/katex/katex.min.js").status_code == 200
    assert client.get("/static/vendor/katex/auto-render.min.js").status_code == 200


def test_cancel_endpoint_live_task_list_and_send_after_ui(tmp_path: Path) -> None:
    """验证显式 /cancel 打断接口、WorkflowEngine 实时任务清单与协作取消、以及前端 Send-After 三按钮 UI。"""
    import asyncio
    import socket
    import time
    import urllib.request
    import uvicorn

    from dynopt.workflow import WorkflowEngine

    # 1. 验证 WorkflowEngine 发出实时 task_list 并在 cancel_event 触发后立刻停止并标记 cancelled
    cancel_ev = asyncio.Event()

    async def fake_formulate(st: RunState) -> None:
        cancel_ev.set()

    engine = WorkflowEngine(formulate_fn=fake_formulate, plot_enabled=False)

    async def _run_wf():
        return [ev async for ev in engine.run_streamed("测试取消", cancel_event=cancel_ev)]

    wf_events = asyncio.run(_run_wf())
    task_events = [e for e in wf_events if e.event_type == "task_list"]
    assert len(task_events) >= 2
    assert task_events[0].metadata["steps"][0]["status"] == "in_progress"
    assert task_events[-1].metadata["steps"][0]["status"] == "cancelled"
    assert wf_events[-1].event_type == "cancelled"

    # 2. 验证真实异步流运行中调用 POST /api/chats/{chat_id}/cancel 能立刻打断并返回 cancelled 帧
    started = threading.Event()

    async def slow_task_runner(
        message: str,
        mode: Literal["chat", "solve"],
        run_state: RunState,
        history: list[Any],
        approval_handler: ApprovalHandler,
    ) -> AsyncIterator[StreamEvent]:
        yield StreamEvent(
            event_type="task_list",
            agent_name="Coordinator",
            metadata={
                "steps": [
                    {"title": "检索本地科研文献库", "status": "done"},
                    {"title": "理论建模与 SymPy 符号推导", "status": "in_progress"},
                ]
            },
        )
        yield StreamEvent(event_type="text_delta", agent_name="Coordinator", content="阶段推导开始...")
        started.set()
        await asyncio.sleep(30.0)
        yield StreamEvent(event_type="done", agent_name="Coordinator", content="不应到达此处")

    app = create_app(web_settings=_make_isolated_ws(tmp_path), custom_runner=slow_task_runner)
    client = _login_client(app)

    # 验证 React 前端产物包含运行任务列表、Cancel 与 Send-After（立即插入 / 编辑 / 取消）
    _html, bundle_js, bundle_css = _fetch_spa_bundle(client)
    assert "taskChecklistCard" in bundle_js
    assert "仅看4项" in bundle_js
    assert "展开全部" in bundle_js
    assert "sendAfterQueueBox" in bundle_js
    assert "btnCancelRun" in bundle_js
    assert "btnSendAfter" in bundle_js
    assert "立即插入" in bundle_js
    assert "待后发送" in bundle_js
    assert "taskDotPulse" in bundle_css

    # 空闲时调 /cancel 应幂等返回 cancelled=False
    chat_id = client.post("/api/chats", json={"title": "取消与排队测试", "mode": "chat"}).json()["chat"]["chat_id"]
    r_idle = client.post(f"/api/chats/{chat_id}/cancel", json={"reason": "user_cancel"})
    assert r_idle.status_code == 200 and r_idle.json()["cancelled"] is False

    # 起真实本地临时 uvicorn，并发触发流式执行 + /cancel 显式打断
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = int(s.getsockname()[1])

    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(config)
    server.install_signal_handlers = lambda: None
    t_srv = threading.Thread(target=server.run, daemon=True)
    t_srv.start()

    no_proxy = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    for _ in range(60):
        try:
            with no_proxy.open(f"http://127.0.0.1:{port}/api/health", timeout=1) as r:
                if r.status == 200:
                    break
        except Exception:
            time.sleep(0.05)

    try:
        cookie_val = client.cookies.get("dynopt_session")
        assert cookie_val
        collected: list[str] = []

        def _consume_stream() -> None:
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/chats/{chat_id}/stream",
                data=json.dumps({"message": "长耗时任务", "mode": "chat"}).encode("utf-8"),
                headers={
                    "Content-Type": "application/json",
                    "Cookie": f"dynopt_session={cookie_val}",
                },
                method="POST",
            )
            with no_proxy.open(req, timeout=10) as resp:
                collected.append(resp.read().decode("utf-8", errors="ignore"))

        t_stream = threading.Thread(target=_consume_stream, daemon=True)
        t_stream.start()
        assert started.wait(timeout=5.0), "SSE stream did not start in time"

        cancel_req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/chats/{chat_id}/cancel",
            data=json.dumps({"reason": "user_cancel"}).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Cookie": f"dynopt_session={cookie_val}",
            },
            method="POST",
        )
        with no_proxy.open(cancel_req, timeout=5) as cresp:
            c_data = json.loads(cresp.read().decode("utf-8"))
        assert c_data["cancelled"] is True

        t_stream.join(timeout=5.0)
        assert not t_stream.is_alive(), "SSE stream did not terminate promptly after /cancel"
        raw_sse = "".join(collected)
        assert '"event_type": "task_list"' in raw_sse
        assert '"event_type": "cancelled"' in raw_sse
        assert "不应到达此处" not in raw_sse
    finally:
        server.should_exit = True
        t_srv.join(timeout=3.0)


def test_chat_file_hyperlinks_sidebar_preview_and_security(tmp_path: Path) -> None:
    """验证回答内超链接的后端解析与右侧边栏预览（MD/PDF/CSV/DOCX/代码行定位/书名号文献匹配/Path-Jail 拦截）及流式链接保护。"""
    import docx as py_docx
    import fitz

    from dynopt.streaming import HumanStyleStreamFilter

    ws_cfg = _make_isolated_ws(tmp_path)
    ws_root = ws_cfg.resolved_default_workspace

    # 1. 准备测试文件：Markdown / Python / CSV / Word / 敏感 .env / 2 页 PDF 文献
    (ws_root / "notes.md").write_text("# 控制实验笔记\n\n目标函数 $J = \\int_0^T (x^2 + u^2) dt$\n", encoding="utf-8")
    (ws_root / "solver.py").write_text("import numpy as np\nx = 1\ny = 2\nz = x + y\n", encoding="utf-8")
    (ws_root / "metrics.csv").write_text("epoch,loss\n1,0.25\n2,0.01\n", encoding="utf-8")
    (ws_root / ".env").write_text("SECRET_KEY=topsecret\n", encoding="utf-8")

    d_doc = py_docx.Document()
    d_doc.add_paragraph("Hamiltonian formulation for stochastic optimal control.")
    d_doc.save(str(ws_root / "draft.docx"))

    ws_cfg.papers_upload_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = ws_cfg.papers_upload_dir / "Timing_is_Everything_-_Selective_Control.pdf"
    pdf_doc = fitz.open()
    p1 = pdf_doc.new_page()
    p1.insert_text((72, 72), "Page 1: Timing is Everything")
    p2 = pdf_doc.new_page()
    p2.insert_text((72, 72), "Page 2: Budgetary Constraints Theorem")
    pdf_doc.save(str(pdf_path))
    pdf_doc.close()

    outside = tmp_path / "outside_secret.md"
    outside.write_text("must not leak", encoding="utf-8")

    app = create_app(web_settings=ws_cfg)
    client = _login_client(app)

    # Markdown 相对路径预览
    r_md = client.get("/api/files/preview", params={"target": "notes.md"})
    assert r_md.status_code == 200, r_md.text
    d_md = r_md.json()
    assert d_md["viewer_kind"] == "markdown"
    assert d_md["in_workspace"] is True
    assert "控制实验笔记" in d_md["content"]

    # file:/// 绝对路径 + #L2-L4 行号定位
    file_uri = f"file:///{(ws_root / 'solver.py').as_posix()}#L2-L4"
    r_code = client.get("/api/files/preview", params={"target": file_uri})
    assert r_code.status_code == 200, r_code.text
    d_code = r_code.json()
    assert d_code["viewer_kind"] == "code"
    assert d_code["language"] == "python"
    assert d_code["line_start"] == 2 and d_code["line_end"] == 4

    # CSV 表格结构化预览
    r_csv = client.get("/api/files/preview", params={"target": "metrics.csv"})
    assert r_csv.status_code == 200
    d_csv = r_csv.json()
    assert d_csv["viewer_kind"] == "csv"
    assert d_csv["headers"] == ["epoch", "loss"]
    assert len(d_csv["rows"]) == 2

    # Word .docx 结构化预览
    r_docx = client.get("/api/files/preview", params={"target": "draft.docx"})
    assert r_docx.status_code == 200
    d_docx = r_docx.json()
    assert d_docx["viewer_kind"] == "office" and d_docx["office_format"] == "docx"
    assert any("Hamiltonian" in p for p in d_docx["paragraphs"])

    # 书名号 paper:// 模糊匹配（空格 vs 下划线文件名）+ 页码跳转 + 内联 PDF 原流
    r_pdf = client.get(
        "/api/files/preview",
        params={"target": "paper://Timing is Everything - Selective Control#page=2"},
    )
    assert r_pdf.status_code == 200, r_pdf.text
    d_pdf = r_pdf.json()
    assert d_pdf["viewer_kind"] == "pdf"
    assert d_pdf["page"] == 2 and d_pdf["page_count"] == 2

    r_raw = client.get(d_pdf["raw_url"])
    assert r_raw.status_code == 200
    assert r_raw.headers.get("content-type", "").startswith("application/pdf")
    assert "attachment" not in (r_raw.headers.get("content-disposition") or "").lower()
    assert r_raw.content.startswith(b"%PDF")

    # 严格 Path-Jail 与敏感文件拦截
    assert client.get("/api/files/preview", params={"target": str(outside)}).status_code == 403
    assert client.get("/api/files/preview", params={"target": "../outside_secret.md"}).status_code == 403
    assert client.get("/api/files/preview", params={"target": ".env"}).status_code == 403
    assert client.get("/api/files/raw", params={"path": str(ws_root / ".env")}).status_code == 403
    assert client.get("/api/files/preview", params={"target": str(ws_cfg.app_db_path)}).status_code == 403

    # 流式过滤器逐字传输下，Markdown 链接（含 -- 与 #L）与书名号文献引用均保持完整
    flt = HumanStyleStreamFilter()
    sample = "详见 [guide--v2.md](file:///E:/demo/guide--v2.md#L10-L20) 与 [Timing_is_Everything | Sec 2 | P.2]。"
    out = "".join(flt.feed(ch) for ch in sample) + flt.flush()
    assert "[guide--v2.md](file:///E:/demo/guide--v2.md#L10-L20)" in out
    assert "《Timing is Everything》（Sec 2，P.2）" in out

    # 前端产物包含侧边文档预览组件与文件超链接处理
    dist_assets = sorted((PROJECT_ROOT / "static" / "dist" / "assets").glob("index-*.js"))
    assert dist_assets, "未找到构建后的前端 JS 产物"
    bundle_js = dist_assets[0].read_text(encoding="utf-8")
    assert "sidebarFileViewer" in bundle_js
    assert "/api/files/preview" in bundle_js
    assert "paper://" in bundle_js


def test_interactive_user_options_recommended_badge_and_async_resume(tmp_path: Path) -> None:
    """验证结构化用户可选项（含推荐标注、单/多选、自定义输入）、异步 SSE 挂起恢复、跨用户隔离与无损落库。"""
    import socket
    import threading
    import time
    import urllib.request

    import uvicorn

    from dynopt.agents import build_research_team
    from dynopt.config import load_settings
    from dynopt.runner import StreamEvent
    from dynopt.tools.interaction import (
        format_options_as_plain_text,
        get_user_options_handler,
        normalize_user_options_payload,
    )

    # 1. 参数规整：兼容对象与简写字符串，自动识别（推荐）标注并置前，去重多余序号
    norm = normalize_user_options_payload(
        [
            {
                "question": "选择求解方法",
                "options": [
                    "1. PINN 神经求解 - 适合高维",
                    "2. (推荐) 直接配点法 - 低维高精度且秒级收敛",
                ],
            },
            {
                "question": "输出产物偏好",
                "multi_select": True,
                "options": [
                    {"label": "收敛曲线图", "description": "Matplotlib PNG", "recommended": True},
                    {"label": "LaTeX 论文草稿", "description": "IEEE 双栏", "recommended": False},
                ],
            },
        ],
        title="确认求解配置",
    )
    q1_opts = norm["questions"][0]["options"]
    assert q1_opts[0]["label"] == "直接配点法"
    assert q1_opts[0]["recommended"] is True
    assert q1_opts[0]["description"] == "低维高精度且秒级收敛"
    assert q1_opts[1]["label"] == "PINN 神经求解" and q1_opts[1]["recommended"] is False
    plain = format_options_as_plain_text(norm)
    assert "直接配点法（推荐）" in plain

    # 2. 团队注册与 MiniMax 兼容校验
    team = build_research_team(model="dummy-model-zero-token")
    for ag in (team.coordinator, team.illustrator, team.paper_writer):
        tool_map = {t.name: t for t in ag.tools}
        assert "ask_user_options" in tool_map
        assert tool_map["ask_user_options"].strict_json_schema is False

    # 3. 真实本地 uvicorn SSE 并发挂起 -> 提交选项 -> 无缝续跑 -> 刷新无损落库
    ws_cfg = _make_isolated_ws(tmp_path)
    asked_event = threading.Event()

    async def fake_options_runner(message, mode, run_state, history, approval_handler):
        handler = get_user_options_handler()
        assert handler is not None, "Web SSE 上下文未注入 user_options_handler"
        asked_event.set()
        reply = await handler(norm)
        yield StreamEvent(
            event_type="text_delta",
            agent_name="Coordinator",
            stage="继续执行",
            content=f"已收到你的选择：{reply['summary']}",
        )
        yield StreamEvent(
            event_type="done",
            agent_name="Coordinator",
            stage="完成",
            content=f"已收到你的选择：{reply['summary']}",
            metadata={"input_list": []},
        )

    app = create_app(web_settings=ws_cfg, custom_runner=fake_options_runner)
    c_alice = _login_client(app, "alice_opt", "pass1234")
    c_bob = _login_client(app, "bob_opt", "pass1234")
    chat_id = c_alice.post("/api/chats", json={"title": "选项推荐测试", "mode": "chat"}).json()["chat"]["chat_id"]

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = int(s.getsockname()[1])

    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    server.install_signal_handlers = lambda: None
    t_srv = threading.Thread(target=server.run, daemon=True)
    t_srv.start()

    no_proxy = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    for _ in range(60):
        try:
            with no_proxy.open(f"http://127.0.0.1:{port}/api/health", timeout=1) as r:
                if r.status == 200:
                    break
        except Exception:
            time.sleep(0.05)

    try:
        alice_cookie = c_alice.cookies.get("dynopt_session")
        bob_cookie = c_bob.cookies.get("dynopt_session")
        collected: list[str] = []

        def _consume() -> None:
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/chats/{chat_id}/stream",
                data=json.dumps({"message": "帮我选最优控制求解方案", "mode": "chat"}).encode("utf-8"),
                headers={"Content-Type": "application/json", "Cookie": f"dynopt_session={alice_cookie}"},
                method="POST",
            )
            with no_proxy.open(req, timeout=10) as resp:
                collected.append(resp.read().decode("utf-8", errors="ignore"))

        t_stream = threading.Thread(target=_consume, daemon=True)
        t_stream.start()
        assert asked_event.wait(timeout=5.0)

        # 轮询拿到 pending question_id
        qid = ""
        for _ in range(40):
            req_p = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/approvals/options/pending",
                headers={"Cookie": f"dynopt_session={alice_cookie}"},
            )
            with no_proxy.open(req_p, timeout=3) as r_p:
                plist = json.loads(r_p.read().decode("utf-8"))["pending"]
                if plist:
                    qid = plist[0]["question_id"]
                    break
            time.sleep(0.05)
        assert qid, "未在 options_broker 中找到待选择卡片"

        # 跨用户越权提交必须被拒（404）
        req_bob = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/approvals/options/{qid}/submit",
            data=json.dumps({"answers": [], "cancelled": False}).encode("utf-8"),
            headers={"Content-Type": "application/json", "Cookie": f"dynopt_session={bob_cookie}"},
            method="POST",
        )
        try:
            no_proxy.open(req_bob, timeout=3)
            raise AssertionError("Bob 不应能提交 Alice 的选项卡片")
        except urllib.error.HTTPError as he:
            assert he.code == 404

        # Alice 提交推荐选项 + 自定义补充
        submit_payload = {
            "cancelled": False,
            "answers": [
                {"question_id": "q_1", "question": "选择求解方法", "selected": ["直接配点法"], "custom_text": ""},
                {"question_id": "q_2", "question": "输出产物偏好", "selected": ["收敛曲线图"], "custom_text": "导出高清 SVG"},
            ],
        }
        req_sub = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/approvals/options/{qid}/submit",
            data=json.dumps(submit_payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "Cookie": f"dynopt_session={alice_cookie}"},
            method="POST",
        )
        with no_proxy.open(req_sub, timeout=5) as r_sub:
            assert json.loads(r_sub.read().decode("utf-8"))["status"] == "ok"

        t_stream.join(timeout=5.0)
        assert not t_stream.is_alive()
        raw_sse = "".join(collected)
        assert '"event_type": "user_options_required"' in raw_sse
        assert '"event_type": "user_options_resolved"' in raw_sse
        assert "直接配点法" in raw_sse and "导出高清 SVG" in raw_sse

        # 刷新回放校验：required 与 resolved 均已无损落库
        detail = c_alice.get(f"/api/chats/{chat_id}").json()
        ev_types = [it["event_type"] for it in detail["chat"]["items"]]
        assert "user_options_required" in ev_types
        assert "user_options_resolved" in ev_types
    finally:
        server.should_exit = True
        t_srv.join(timeout=3.0)

    # 4. 前端打包产物校验
    dist_assets = sorted((PROJECT_ROOT / "static" / "dist" / "assets").glob("index-*.js"))
    assert dist_assets
    bundle_js = dist_assets[0].read_text(encoding="utf-8")
    assert "data-recommended-badge" in bundle_js
    assert "一键采纳推荐" in bundle_js
    assert "/api/approvals/options/" in bundle_js


def test_web_knowledge_sync_endpoint_and_title_named_pdf_upload(tmp_path: Path) -> None:
    """验证网页端「同步本地目录」接口（增量+跨文件名去重）以及拖拽上传 PDF 自动按标题空格命名。"""
    import fitz

    from dynopt.knowledge import KnowledgeBase, KnowledgeStore, LocalLexicalReranker, set_default_knowledge_base

    ws_cfg = _make_isolated_ws(tmp_path)
    ws_cfg.papers_upload_dir.mkdir(parents=True, exist_ok=True)
    (ws_cfg.papers_upload_dir / "Stochastic Mean Field Games.md").write_text(
        "# Stochastic Mean Field Games\n\nMaster equation and coupled HJB-FPK convergence.\n",
        encoding="utf-8",
    )

    iso_kb = KnowledgeBase(
        store=KnowledgeStore(ws_cfg.data_dir / "knowledge.sqlite"),
        embedding_client=None,
        rerank_client=LocalLexicalReranker(),
    )
    set_default_knowledge_base(iso_kb)
    try:
        app = create_app(web_settings=ws_cfg)
        client = _login_client(app)

        # 1. 一键同步本地目录（blocking=False -> background=False 同步测试）
        r_sync = client.post("/api/knowledge/sync", params={"background": "false"})
        assert r_sync.status_code == 200, r_sync.text
        st = r_sync.json()["sync"]
        assert st["ingested"] == 1 and st["running"] is False

        # 二次同步应跳过未变更文件
        r_sync2 = client.post("/api/knowledge/sync", params={"background": "false"})
        assert r_sync2.status_code == 200
        assert r_sync2.json()["sync"]["ingested"] == 0 and r_sync2.json()["sync"]["skipped"] == 1

        # 2. 网页上传带下划线丑名的 PDF -> 自动提取 PDF 元数据真实标题并按空格命名保存
        pdf_doc = fitz.open()
        pdf_doc.set_metadata({"title": "Physics-Informed Neural Operators for Optimal Control"})
        page = pdf_doc.new_page()
        page.insert_text((72, 72), "Physics-Informed Neural Operators for Optimal Control\nSection 1 Introduction")
        pdf_bytes = pdf_doc.tobytes()
        pdf_doc.close()

        r_up = client.post(
            "/api/knowledge/upload",
            files={"file": ("01_raw_upload_2026.pdf", pdf_bytes, "application/pdf")},
            data={"corpus_type": "paper"},
        )
        assert r_up.status_code == 200, r_up.text
        saved_name = Path(r_up.json()["saved_path"]).name
        assert saved_name == "Physics-Informed Neural Operators for Optimal Control.pdf"
        assert "_" not in saved_name

        # 前端产物包含「同步本地目录」按钮
        dist_assets = sorted((PROJECT_ROOT / "static" / "dist" / "assets").glob("index-*.js"))
        assert dist_assets and "btnSyncLocalKnowledge" in dist_assets[0].read_text(encoding="utf-8")
    finally:
        set_default_knowledge_base(None)


def test_local_permissions_four_tiers_and_workspace_inheritance(tmp_path: Path) -> None:
    """验证 4 档项目本地权限（Request Review / Default / Auto / Turbo）、全局默认继承与跨用户隔离。"""
    import asyncio

    from dynopt.hitl import (
        HitlPolicy,
        evaluate_hitl_approval,
        make_sdk_needs_approval_hook,
        reset_active_permission_mode,
        set_active_permission_mode,
    )

    # 1. 内核 4 档权限确定性矩阵核验（同时验证显式 HitlPolicy 与协程级 ContextVar 动态生效）
    # 1a. Request Review：连只读命令、短时计算、LaTeX 编译都必须逐条审批
    pol_review = HitlPolicy(permission_mode="request_review")
    assert evaluate_hitl_approval("run_workspace_command", {"command": "git status"}, policy=pol_review) is not None
    assert evaluate_hitl_approval("run_in_cuda_sandbox", {"code": "print(1)", "timeout_seconds": 10}, policy=pol_review) is not None
    assert evaluate_hitl_approval("run_python_analysis", {"code": "print(1)"}, policy=pol_review) is not None
    assert evaluate_hitl_approval("compile_latex_pdf", {"project_dir": "runs/demo"}, policy=pol_review) is not None
    assert evaluate_hitl_approval("edit_workspace_file", {"rel_path": "a.py", "mode": "replace"}, policy=pol_review) is not None

    # 1b. Default：只读命令与常规计算放行，写盘/非只读命令/重算力/删库弹窗
    pol_def = HitlPolicy(permission_mode="default")
    assert evaluate_hitl_approval("run_workspace_command", {"command": "git status"}, policy=pol_def) is None
    assert evaluate_hitl_approval("run_python_analysis", {"code": "print(1)"}, policy=pol_def) is None
    assert evaluate_hitl_approval("edit_workspace_file", {"rel_path": "a.py", "mode": "replace"}, policy=pol_def) is not None
    assert evaluate_hitl_approval("run_workspace_command", {"command": "pip install scipy"}, policy=pol_def) is not None
    assert evaluate_hitl_approval("delete_indexed_literature", {"cite_key": "k1"}, policy=pol_def) is not None

    # 1c. Auto：常规编辑与开发命令自动放行，破坏性命令/超重算力/删库暂停确认
    pol_auto = HitlPolicy(permission_mode="auto")
    assert evaluate_hitl_approval("edit_workspace_file", {"rel_path": "a.py", "mode": "replace"}, policy=pol_auto) is None
    assert evaluate_hitl_approval("run_workspace_command", {"command": "python train.py"}, policy=pol_auto) is None
    assert evaluate_hitl_approval("run_workspace_command", {"command": "git push --force"}, policy=pol_auto) is not None
    assert evaluate_hitl_approval("run_workspace_command", {"command": "rm -rf build"}, policy=pol_auto) is not None
    assert evaluate_hitl_approval("run_in_cuda_sandbox", {"code": "EPOCHS=5000", "timeout_seconds": 90}, policy=pol_auto) is None
    assert evaluate_hitl_approval("run_in_cuda_sandbox", {"code": "EPOCHS=12000", "timeout_seconds": 90}, policy=pol_auto) is not None
    assert evaluate_hitl_approval("delete_indexed_literature", {"cite_key": "k1"}, policy=pol_auto) is not None

    # 1d. Turbo：全自动免弹窗放行
    pol_turbo = HitlPolicy(permission_mode="turbo")
    assert evaluate_hitl_approval("edit_workspace_file", {"rel_path": "a.py", "mode": "overwrite"}, policy=pol_turbo) is None
    assert evaluate_hitl_approval("run_workspace_command", {"command": "pip install torch"}, policy=pol_turbo) is None
    assert evaluate_hitl_approval("delete_indexed_literature", {"cite_key": "k1"}, policy=pol_turbo) is None
    assert evaluate_hitl_approval("run_in_cuda_sandbox", {"code": "EPOCHS=20000", "timeout_seconds": 600}, policy=pol_turbo) is None

    # 1e. 协程级动态切换：同一个已缓存 hook 在不同权限上下文下即时生效
    cached_hook = make_sdk_needs_approval_hook("edit_workspace_file")
    tok_t = set_active_permission_mode("turbo")
    try:
        assert asyncio.run(cached_hook(None, {"rel_path": "a.py", "mode": "replace"}, "c1")) is False
    finally:
        reset_active_permission_mode(tok_t)
    tok_r = set_active_permission_mode("request_review")
    try:
        assert asyncio.run(cached_hook(None, {"rel_path": "a.py", "mode": "replace"}, "c2")) is True
    finally:
        reset_active_permission_mode(tok_r)

    # 2. FastAPI REST 权限接口 + 全局默认继承 + 按项目覆盖 + 跨用户隔离
    ws_cfg = _make_isolated_ws(tmp_path)
    app = create_app(web_settings=ws_cfg)
    client1 = _login_client(app, username="perm_user_a")
    client2 = _login_client(app, username="perm_user_b")

    r_init = client1.get("/api/workspace/permissions")
    assert r_init.status_code == 200
    d_init = r_init.json()
    assert d_init["default_permission_mode"] == "default"
    assert d_init["effective_permission_mode"] == "default"
    assert d_init["permission_source"] == "settings"
    assert len(d_init["modes"]) == 4
    ws_a_id = d_init["active_workspace_id"]

    # 更新全局默认 -> auto（当前未覆盖的项目自动继承 From settings）
    r_glob = client1.put("/api/workspace/permissions/default", json={"permission_mode": "auto"})
    assert r_glob.status_code == 200
    assert r_glob.json()["default_permission_mode"] == "auto"
    assert r_glob.json()["active"]["effective_permission_mode"] == "auto"
    assert r_glob.json()["active"]["permission_source"] == "settings"

    # 为项目 A 单独覆盖为 turbo
    r_ovr = client1.put(f"/api/workspace/{ws_a_id}/permission", json={"permission_mode": "turbo"})
    assert r_ovr.status_code == 200
    assert r_ovr.json()["workspace"]["permission_mode"] == "turbo"
    assert r_ovr.json()["workspace"]["effective_permission_mode"] == "turbo"
    assert r_ovr.json()["workspace"]["permission_source"] == "workspace"

    # 新建项目 B -> 自动继承全局默认 auto（不影响项目 A 的 turbo）
    r_new = client1.post(
        "/api/workspace/create",
        json={"parent_dir": str(tmp_path), "folder_name": "proj_b_perm", "init_readme": True},
    )
    assert r_new.status_code == 200
    ws_b = r_new.json()["workspace"]
    assert ws_b["effective_permission_mode"] == "auto"
    assert ws_b["permission_source"] == "settings"

    # 切回项目 A 并清除覆盖 -> 恢复继承全局 auto
    r_reset = client1.put(f"/api/workspace/{ws_a_id}/permission", json={"permission_mode": None})
    assert r_reset.status_code == 200
    assert r_reset.json()["workspace"]["permission_mode"] is None
    assert r_reset.json()["workspace"]["effective_permission_mode"] == "auto"
    assert r_reset.json()["workspace"]["permission_source"] == "settings"

    # 非法模式返回 400；跨用户修改返回 404
    assert client1.put("/api/workspace/permissions/default", json={"permission_mode": "god_mode"}).status_code == 400
    assert client2.put(f"/api/workspace/{ws_a_id}/permission", json={"permission_mode": "turbo"}).status_code == 404

    # 3. 验证权限目录与前端构建产物均已中文化
    assert [m["label"] for m in d_init["modes"]] == ["逐条审批", "默认保护", "智能放行", "极速无阻"]
    dist_assets = sorted((PROJECT_ROOT / "static" / "dist" / "assets").glob("index-*.js"))
    assert dist_assets
    bundle_text = dist_assets[0].read_text(encoding="utf-8")
    for marker in ("项目本地权限", "逐条审批", "默认保护", "智能放行", "极速无阻", "全局默认", "composerPermissionTrigger"):
        assert marker in bundle_text, f"Missing Chinese permission UI marker {marker} in built bundle"
    for legacy_en in ("Local Permissions", "Every command requires approval.", "From settings"):
        assert legacy_en not in bundle_text, f"Unexpected legacy English UI string {legacy_en} in built bundle"


def test_research_memory_delete_batch_clear_and_toggle(tmp_path: Path) -> None:
    """验证长期科研记忆的网页端新增、暂停/启用（隔离提示词注入）、单条删除、勾选批量删除与一键清空。"""
    from dynopt.memory import ResearchMemoryStore, set_default_memory_store

    ws_cfg = _make_isolated_ws(tmp_path)
    iso_mem = ResearchMemoryStore(ws_cfg.data_dir / "memory.sqlite")
    set_default_memory_store(iso_mem)
    try:
        app = create_app(web_settings=ws_cfg)
        client = _login_client(app, username="mem_mgr_user")

        # 1. 新增 3 条不同课题记忆
        for key, cat, imp, content in [
            ("paper_a_venue", "preference", 5, "论文 A 默认投 IEEE TAC 10 页双栏模板"),
            ("paper_a_cost", "convention", 4, "状态变量统一采用无量纲归一化口径"),
            ("paper_b_sim", "project_fact", 3, "课题 B 使用 10D Deep BSDE 求解"),
        ]:
            r_add = client.post(
                "/api/memories",
                json={"key": key, "category": cat, "importance": imp, "content": content},
            )
            assert r_add.status_code == 200, r_add.text

        r_list = client.get("/api/memories")
        assert r_list.status_code == 200
        assert r_list.json()["total"] == 3 and r_list.json()["enabled_count"] == 3
        assert "paper_a_venue" in iso_mem.render_prompt_block()

        # 2. 暂停 paper_a_venue -> 保留记录但绝不再注入系统提示词，也不再命中默认检索
        r_pause = client.patch("/api/memories/paper_a_venue/enabled", json={"enabled": False})
        assert r_pause.status_code == 200
        assert r_pause.json()["memory"]["enabled"] is False
        assert "paper_a_venue" not in iso_mem.render_prompt_block()
        assert "paper_a_cost" in iso_mem.render_prompt_block()
        assert all(m.key != "paper_a_venue" for m in iso_mem.search("IEEE TAC"))

        # 恢复启用 -> 重新注入提示词
        r_resume = client.patch("/api/memories/paper_a_venue/enabled", json={"enabled": True})
        assert r_resume.status_code == 200 and r_resume.json()["memory"]["enabled"] is True
        assert "paper_a_venue" in iso_mem.render_prompt_block()

        # 3. 单条永久删除（不存在返回 404）
        r_del1 = client.delete("/api/memories/paper_a_cost")
        assert r_del1.status_code == 200 and r_del1.json()["deleted"] == "paper_a_cost"
        assert len(r_del1.json()["memories"]) == 2
        assert client.delete("/api/memories/nonexistent_key").status_code == 404

        # 4. 批量删除 + 一键清空
        client.post(
            "/api/memories",
            json={"key": "temp_note_1", "category": "pitfall", "importance": 2, "content": "临时记录"},
        )
        r_batch = client.post(
            "/api/memories/batch-delete",
            json={"keys": ["paper_a_venue", "temp_note_1"]},
        )
        assert r_batch.status_code == 200 and r_batch.json()["deleted_count"] == 2
        assert [m["key"] for m in r_batch.json()["memories"]] == ["paper_b_sim"]

        r_clear = client.delete("/api/memories")
        assert r_clear.status_code == 200 and r_clear.json()["deleted_count"] == 1
        assert iso_mem.list_memories() == []
        assert iso_mem.render_prompt_block() == ""

        # 5. 前端构建产物包含长期记忆管理与删除控件
        dist_assets = sorted((PROJECT_ROOT / "static" / "dist" / "assets").glob("index-*.js"))
        assert dist_assets
        bundle = dist_assets[0].read_text(encoding="utf-8")
        for marker in ("researchMemoryPanel", "btnBatchDeleteMemories", "btnClearAllMemories"):
            assert marker in bundle, f"Missing memory manager UI marker: {marker}"
    finally:
        set_default_memory_store(None)


def test_paper_hyperlink_resolution_numeric_filename_opening_chunks_and_fuzzy_titles(tmp_path: Path) -> None:
    """验证点击本地文献超链接时：数字命名论文、换行断词/连字、括号与数学符号标题均可精准定位，且不误命中参考文献或期刊页眉。"""
    import fitz

    from dynopt.knowledge import KnowledgeBase, KnowledgeStore, LocalLexicalReranker, set_default_knowledge_base

    ws_cfg = _make_isolated_ws(tmp_path)
    ws_cfg.papers_upload_dir.mkdir(parents=True, exist_ok=True)

    # 1. 构造 13.pdf（模拟数字命名入库后 documents.title/cite_key 都是 "13"，真实标题在首页正文且含换行断词与连字）
    pdf13 = ws_cfg.papers_upload_dir / "13.pdf"
    d13 = fitz.open()
    d13.set_metadata({"title": "Reinforcement learning-based multi-impulse rendezvous approach for satellite constellation reconfiguration"})
    p1 = d13.new_page()
    p1.insert_text(
        (50, 60),
        "Acta Astronautica 224 (2024) 325-337\nResearch paper\n"
        "Reinforcement learning-based multi-impulse rendezvous approach for\n"
        "satellite constellation recon-\n\ufb01guration\n1. Introduction\nConstellation reconfiguration.",
    )
    d13.save(str(pdf13))
    d13.close()

    # 2. 构造另一篇论文，在其 References 参考文献中同时提及 13.pdf 和一篇库外论文（绝不能误把此文当目标论文打开！）
    pdf_citing = ws_cfg.papers_upload_dir / "Efficient fuel-optimal multi-impulse orbital transfer via contrastive pre-trained reinforcement learning.pdf"
    dc = fitz.open()
    cp1 = dc.new_page()
    cp1.insert_text((50, 60), "Efficient fuel-optimal multi-impulse orbital transfer via contrastive pre-trained reinforcement learning\n1. Introduction\nCPRL.")
    cp2 = dc.new_page()
    cp2.insert_text(
        (50, 60),
        "References\n"
        "[1] L. Xu et al. Reinforcement learning-based multi-impulse rendezvous approach for satellite constellation reconfiguration. Acta Astronautica 2024.\n"
        "[2] J. Doe. External Unindexed Paper on Quantum Orbital Mechanics. 2025.",
    )
    dc.save(str(pdf_citing))
    dc.close()

    # 3. 构造含括号标题的论文
    pdf_pinn = ws_cfg.papers_upload_dir / "A Physics Informed Neural Network (PINN) Methodology for Coupled Moving Boundary PDEs.pdf"
    dp = fitz.open()
    dp.new_page().insert_text((50, 60), "A Physics Informed Neural Network (PINN) Methodology for Coupled Moving Boundary PDEs")
    dp.save(str(pdf_pinn))
    dp.close()

    # 4. 构造含数学符号 H∞ 且 DB 标题被旧解析器写成期刊页眉 "SCIENCE CHINA" 的论文
    pdf_hinf = ws_cfg.papers_upload_dir / "H∞ optimal output feedback control of an unknown linear system.pdf"
    dh = fitz.open()
    dh.new_page().insert_text((50, 60), "SCIENCE CHINA\nH-infinity optimal output feedback control of an unknown linear system")
    dh.save(str(pdf_hinf))
    dh.close()

    # 5. 构造尚未同步入库的短编号 PDF（20.pdf），验证 PDF 元数据兜底
    pdf20 = ws_cfg.papers_upload_dir / "20.pdf"
    d20 = fitz.open()
    d20.set_metadata({"title": "Unindexed Rendezvous Control via Convex Optimization"})
    d20.new_page().insert_text((50, 60), "Unindexed Rendezvous Control via Convex Optimization")
    d20.save(str(pdf20))
    d20.close()

    iso_kb = KnowledgeBase(
        store=KnowledgeStore(ws_cfg.data_dir / "knowledge.sqlite"),
        embedding_client=None,
        rerank_client=LocalLexicalReranker(),
    )
    iso_kb.ingest_file(pdf13, corpus_type="paper", cite_key="13")
    iso_kb.ingest_file(pdf_citing, corpus_type="paper")
    iso_kb.ingest_file(pdf_pinn, corpus_type="paper")
    iso_kb.ingest_file(pdf_hinf, corpus_type="paper")

    # 显式模拟线上历史库中 13.pdf 的 title='13' 以及 H∞ 论文 title='SCIENCE CHINA' 的脏元数据
    with iso_kb.store._connect() as conn:
        conn.execute("UPDATE documents SET title = '13' WHERE cite_key = '13'")
        conn.execute("UPDATE documents SET title = 'SCIENCE CHINA' WHERE source_path = ?", (str(pdf_hinf.resolve()),))

    set_default_knowledge_base(iso_kb)
    try:
        app = create_app(web_settings=ws_cfg)
        client = _login_client(app)

        # A. 点击截图同款标题 -> 精准命中 13.pdf（绝不能误打开 citing_paper 或报 404！）
        r13 = client.get(
            "/api/files/preview",
            params={"target": "paper://Reinforcement learning-based multi-impulse rendezvous approach for satellite constellation reconfiguration#page=1"},
        )
        assert r13.status_code == 200, r13.text
        assert Path(r13.json()["path"]).resolve() == pdf13.resolve()
        assert r13.json()["page"] == 1

        # B. 含括号标题（含 %28/%29 编码）精准命中
        r_pinn = client.get(
            "/api/files/preview",
            params={"target": "paper://A%20Physics%20Informed%20Neural%20Network%20%28PINN%29%20Methodology%20for%20Coupled%20Moving%20Boundary%20PDEs"},
        )
        assert r_pinn.status_code == 200, r_pinn.text
        assert Path(r_pinn.json()["path"]).resolve() == pdf_pinn.resolve()

        # C. 数学符号变体 H-infinity 匹配 H∞ 文件名
        r_hinf = client.get(
            "/api/files/preview",
            params={"target": "paper://H-infinity optimal output feedback control of an unknown linear system"},
        )
        assert r_hinf.status_code == 200, r_hinf.text
        assert Path(r_hinf.json()["path"]).resolve() == pdf_hinf.resolve()

        # D. 未入库的 20.pdf 通过短名 PDF 元数据兜底命中
        r20 = client.get(
            "/api/files/preview",
            params={"target": "paper://Unindexed Rendezvous Control via Convex Optimization"},
        )
        assert r20.status_code == 200, r20.text
        assert Path(r20.json()["path"]).resolve() == pdf20.resolve()

        # E. 仅出现在其他论文 References 里的库外论文 -> 必须返回 404，严禁误开引用方论文
        r_ext = client.get(
            "/api/files/preview",
            params={"target": "paper://External Unindexed Paper on Quantum Orbital Mechanics"},
        )
        assert r_ext.status_code == 404

        # F. 包含期刊页眉 "SCIENCE CHINA" 的无关查询 -> 必须返回 404，严禁误开脏标题论文
        r_junk = client.get(
            "/api/files/preview",
            params={"target": "paper://Unrelated Quantum Computing Survey in SCIENCE CHINA"},
        )
        assert r_junk.status_code == 404
    finally:
        set_default_knowledge_base(None)


def test_multi_chat_running_isolation_and_stale_task_steps_sanitization(tmp_path: Path) -> None:
    """回归验证：单会话运行时其他会话严格保持空闲/已完成状态，绝不串流、绝不残留 in_progress 动画。"""
    import asyncio
    import socket
    import threading
    import time
    import urllib.request
    from typing import Any, AsyncIterator, Literal

    import uvicorn

    from dynopt.context import RunState
    from dynopt.runner import ApprovalHandler, StreamEvent

    chat_a_started = threading.Event()
    release_chat_a = threading.Event()

    async def multi_chat_runner(
        message: str,
        mode: Literal["chat", "solve"],
        run_state: RunState,
        history: list[Any],
        approval_handler: ApprovalHandler,
    ) -> AsyncIterator[StreamEvent]:
        yield StreamEvent(
            event_type="task_list",
            agent_name="Coordinator",
            metadata={
                "steps": [
                    {"title": f"执行任务: {message[:12]}", "status": "in_progress"},
                ]
            },
        )
        yield StreamEvent(event_type="text_delta", agent_name="Coordinator", content=f"处理中:{message}")
        if "HOLD_A" in message:
            chat_a_started.set()
            while not release_chat_a.is_set():
                await asyncio.sleep(0.05)
        yield StreamEvent(
            event_type="done",
            agent_name="Coordinator",
            content=f"完成:{message}",
            metadata={"input_list": []},
        )

    ws_cfg = _make_isolated_ws(tmp_path)
    app = create_app(web_settings=ws_cfg, custom_runner=multi_chat_runner)
    client = _login_client(app, username="iso_multi_user")

    # 验证前端打包产物已落地按会话隔离的运行状态标记
    _html, bundle_js, _css = _fetch_spa_bundle(client)
    assert "data-chat-running" in bundle_js
    assert "is_running" in bundle_js

    chat_a = client.post("/api/chats", json={"title": "会话A-运行中", "mode": "chat"}).json()["chat"]["chat_id"]
    chat_b = client.post("/api/chats", json={"title": "会话B-已完成", "mode": "chat"}).json()["chat"]["chat_id"]

    # 往空闲的会话 B 人工写入一条已完成消息 + 历史遗留的脏 in_progress 步骤，模拟旧运行残留
    app.state.db.append_item(
        chat_b,
        role="assistant",
        event_type="assistant_message",
        payload={"content": "会话B早已完成。", "agent_name": "Coordinator"},
    )
    app.state.db.update_chat_state(
        chat_b,
        run_state={
            "session_id": chat_b,
            "task_steps": [{"title": "历史残留步骤", "status": "in_progress"}],
        },
    )

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = int(s.getsockname()[1])

    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    server.install_signal_handlers = lambda: None
    t_srv = threading.Thread(target=server.run, daemon=True)
    t_srv.start()

    no_proxy = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    for _ in range(60):
        try:
            with no_proxy.open(f"http://127.0.0.1:{port}/api/health", timeout=1) as r:
                if r.status == 200:
                    break
        except Exception:
            time.sleep(0.05)

    try:
        cookie_val = client.cookies.get("dynopt_session")
        assert cookie_val
        collected_a: list[str] = []

        def _run_a() -> None:
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/chats/{chat_a}/stream",
                data=json.dumps({"message": "HOLD_A 长任务", "mode": "chat"}).encode("utf-8"),
                headers={"Content-Type": "application/json", "Cookie": f"dynopt_session={cookie_val}"},
                method="POST",
            )
            with no_proxy.open(req, timeout=10) as resp:
                collected_a.append(resp.read().decode("utf-8", errors="ignore"))

        t_a = threading.Thread(target=_run_a, daemon=True)
        t_a.start()
        assert chat_a_started.wait(timeout=5.0), "会话 A 未按预期启动"

        def _get_json(path: str) -> dict[str, Any]:
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}{path}",
                headers={"Cookie": f"dynopt_session={cookie_val}"},
            )
            with no_proxy.open(req, timeout=5) as resp:
                return json.loads(resp.read().decode("utf-8"))

        # 1. 会话 A 运行期间：列表里只有 A 为 is_running=True，B 必须为 False
        list_data = _get_json("/api/chats")
        by_id = {c["chat_id"]: c for c in list_data["chats"]}
        assert by_id[chat_a]["is_running"] is True
        assert by_id[chat_b]["is_running"] is False

        # 2. 查看会话 B 详情：is_running=False，且历史残留 in_progress 自动收口为 done，零 A 串流污染
        detail_b = _get_json(f"/api/chats/{chat_b}")["chat"]
        assert detail_b["is_running"] is False
        b_steps = detail_b["run_state"]["task_steps"]
        assert len(b_steps) == 1 and b_steps[0]["status"] == "done"
        assert all("HOLD_A" not in json.dumps(it, ensure_ascii=False) for it in detail_b["items"])

        # 3. 尝试取消空闲的会话 B 不应误伤正在运行的会话 A
        cancel_b_req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/chats/{chat_b}/cancel",
            data=json.dumps({"reason": "user_cancel"}).encode("utf-8"),
            headers={"Content-Type": "application/json", "Cookie": f"dynopt_session={cookie_val}"},
            method="POST",
        )
        with no_proxy.open(cancel_b_req, timeout=5) as resp:
            cb = json.loads(resp.read().decode("utf-8"))
        assert cb["cancelled"] is False
        assert _get_json(f"/api/chats/{chat_a}")["chat"]["is_running"] is True

        # 4. 放行会话 A 正常完成：A 的 is_running 立刻归 False，且残留 in_progress 自动收口为 done
        release_chat_a.set()
        t_a.join(timeout=5.0)
        assert not t_a.is_alive()

        list_after = {c["chat_id"]: c for c in _get_json("/api/chats")["chats"]}
        assert list_after[chat_a]["is_running"] is False
        assert list_after[chat_b]["is_running"] is False
        detail_a = _get_json(f"/api/chats/{chat_a}")["chat"]
        assert detail_a["is_running"] is False
        assert all(s["status"] == "done" for s in detail_a["run_state"]["task_steps"])
    finally:
        release_chat_a.set()
        server.should_exit = True
        t_srv.join(timeout=3.0)


def test_all_models_exact_routing_protocol_compat_and_compaction_binding(tmp_path: Path) -> None:
    """全面验证所有模型的精确路由、协议防错配、思考参数边界、上下文压缩防串调与前端哨兵：
    1. 数据库存在 is_default=1 自定义模型（如 MiniMax-M3.1-Flash）时，显式传 model_config_id="__kernel__"
       必须精确命中 .env 默认模型（MiniMax-M4），绝不被数据库默认模型静默劫持；
    2. 显式传入不存在的自定义 model_config_id 必须返回 404，绝不静默切换调用其他计费模型；
    3. 各厂商官方仅支持 Chat Completions 的端点（MiniMax / DeepSeek / 智谱 / 硅基流动 / Gemini / Claude / Ollama）
       即便配置误选 responses 也会自动回退 chat_completions；OpenAI / 豆包保留 responses 支持；
    4. OpenAI 官方 o1/o3/o4/gpt-5 走 Chat Completions 时自动识别需改用 max_completion_tokens；
    5. DeepSeek V4 / Flash 与智谱 GLM-5.3 降档续跑绝不发送官方不支持的 medium 档位；
    6. 上下文自动压缩 compact_history_async 严格复用当前对话实际模型与客户端，不串调 .env 模型；
    7. 前端构建包正确发送 "__kernel__" 哨兵并展示真实模型 ID 与协议提醒。
    """
    import asyncio
    from types import SimpleNamespace

    from agents import ModelSettings, OpenAIResponsesModel
    from openai.types.shared import Reasoning

    from app.model_catalog import (
        build_effective_model_settings,
        resolve_effective_protocol,
    )
    from app.routers.models import (
        KERNEL_DEFAULT_MODEL_ID,
        build_runtime_from_config,
        resolve_user_model_selection,
    )
    from dynopt.config import get_settings
    from dynopt.context_compact import CompactionConfig, compact_history_async
    from dynopt.llm import ResilientChatCompletionsModel, build_llm_model
    from dynopt.runner import _step_down_model_settings

    async def fake_runner(
        message: str,
        mode: Literal["chat", "solve"],
        run_state: RunState,
        history: list[Any],
        approval_handler: ApprovalHandler,
    ) -> AsyncIterator[StreamEvent]:
        yield StreamEvent(event_type="text_delta", agent_name="Coordinator", content=f"ok:{message}")
        yield StreamEvent(event_type="done", agent_name="Coordinator", content=f"ok:{message}")

    app = create_app(web_settings=_make_isolated_ws(tmp_path), custom_runner=fake_runner)
    client = _login_client(app, "model_auditor", "pass1234")
    me = client.get("/api/auth/me").json()["user"]
    uid = me["user_id"]
    core_model = get_settings().llm_model

    # 1. 创建两个自定义模型：第一个 MiniMax-M3.1-Flash 自动成为 is_default=1，第二个 deepseek-v4-pro
    m_flash = client.post(
        "/api/models",
        json={
            "name": "MiniMax-M3.1-Flash",
            "provider": "MiniMax",
            "protocol": "chat_completions",
            "base_url": "https://api.minimax.cn/v1",
            "api_key": "sk-test-minimax-flash-key",
            "model": "MiniMax-M3.1-Flash",
            "reasoning_effort": "medium",
            "context_window": "200K",
        },
    ).json()["model"]
    assert m_flash["is_default"] is True

    m_ds = client.post(
        "/api/models",
        json={
            "name": "DeepSeek V4 Pro",
            "provider": "DeepSeek",
            "protocol": "chat_completions",
            "base_url": "https://api.deepseek.com/v1",
            "api_key": "sk-test-deepseek-v4-key",
            "model": "deepseek-v4-pro",
            "reasoning_effort": None,
            "context_window": "1M",
        },
    ).json()["model"]

    # 显式传 "__kernel__" 必须命中 .env 底座，绝对不能被 is_default=1 的 MiniMax-M3.1-Flash 劫持
    sel_kernel = resolve_user_model_selection(app.state.db, uid, KERNEL_DEFAULT_MODEL_ID)
    assert sel_kernel["source"] == "kernel_env"
    assert sel_kernel["model"] == core_model
    assert sel_kernel["custom_cfg"] is None

    # 显式传 custom config_id 必须精准命中 deepseek-v4-pro
    sel_ds = resolve_user_model_selection(app.state.db, uid, m_ds["config_id"])
    assert sel_ds["source"] == "custom_config"
    assert sel_ds["model"] == "deepseek-v4-pro"

    # 兼容旧 API 调用方（未传 model_config_id=None）时仍按默认自定义模型回退
    sel_legacy = resolve_user_model_selection(app.state.db, uid, None)
    assert sel_legacy["source"] == "default_config"
    assert sel_legacy["model"] == "MiniMax-M3.1-Flash"

    # 端到端聊天流校验：传 "__kernel__" 落库记录真实模型为 core_model；传非法 ID 返回 404
    chat_id = client.post("/api/chats", json={"title": "模型精确路由测试", "mode": "chat"}).json()["chat"]["chat_id"]
    r_bad = client.post(
        f"/api/chats/{chat_id}/stream",
        json={"message": "测试不存在的模型", "mode": "chat", "model_config_id": "mdl_does_not_exist"},
    )
    assert r_bad.status_code == 404

    with client.stream(
        "POST",
        f"/api/chats/{chat_id}/stream",
        json={"message": "走内核默认模型", "mode": "chat", "model_config_id": KERNEL_DEFAULT_MODEL_ID},
    ) as resp:
        assert resp.status_code == 200
        raw_sse = resp.read().decode("utf-8")
    assert core_model in raw_sse

    chat_detail = client.get(f"/api/chats/{chat_id}").json()["chat"]
    u_msgs = [it for it in chat_detail["items"] if it["event_type"] == "user_message"]
    a_msgs = [it for it in chat_detail["items"] if it["event_type"] == "assistant_message"]
    assert u_msgs[-1]["payload"]["model_config_id"] == KERNEL_DEFAULT_MODEL_ID
    assert u_msgs[-1]["payload"]["resolved_model"] == core_model
    assert u_msgs[-1]["payload"]["model_source"] == "kernel_env"
    assert a_msgs[-1]["payload"]["resolved_model"] == core_model

    # 2. 全厂商协议防错配：官方仅支持 Chat Completions 的端点误配 responses 时自动回退并产生告警
    for model_name, prov, url in (
        ("MiniMax-M4", "MiniMax", "https://api.minimax.cn/v1"),
        ("deepseek-v4-pro", "DeepSeek", "https://api.deepseek.com/v1"),
        ("glm-5.3", "智谱 GLM", "https://open.bigmodel.cn/api/paas/v4"),
        ("Pro/deepseek-ai/DeepSeek-R1", "SiliconFlow", "https://api.siliconflow.cn/v1"),
        ("gemini-4-neon", "Google Gemini", "https://generativelanguage.googleapis.com/v1beta/openai/"),
        ("claude-opus-5-5", "Anthropic Claude", "https://api.anthropic.com/v1/"),
        ("qwen3:14b", "Ollama", "http://127.0.0.1:11434/v1"),
    ):
        eff_p, warn = resolve_effective_protocol("responses", model_name, prov, url)
        assert eff_p == "chat_completions", f"{model_name} 应回退 chat_completions"
        assert warn is not None

    # OpenAI 与火山豆包允许使用 responses
    assert resolve_effective_protocol("responses", "gpt-5", "OpenAI", "https://api.openai.com/v1") == ("responses", None)
    assert resolve_effective_protocol(
        "responses", "doubao-seed-1-6-250615", "豆包", "https://ark.cn-beijing.volces.com/api/v3"
    ) == ("responses", None)

    # MiniMax 误设 responses 保存后，build_runtime_from_config 仍构造 ResilientChatCompletionsModel 且 /test 明确拦截提醒
    m_bad_proto = client.post(
        "/api/models",
        json={
            "name": "MiniMax (误设Responses)",
            "provider": "MiniMax",
            "protocol": "responses",
            "base_url": "https://api.minimax.cn/v1",
            "api_key": "sk-test-minimax-proto-check",
            "model": "MiniMax-M4",
            "reasoning_effort": "high",
            "context_window": "1M",
        },
    ).json()["model"]
    assert m_bad_proto["protocol_warning"]
    rec_bad = app.state.db.get_model_config(uid, m_bad_proto["config_id"])
    assert rec_bad is not None
    rt_model, rt_settings, _ = build_runtime_from_config(rec_bad)
    assert isinstance(rt_model, ResilientChatCompletionsModel)
    assert rt_model.model == "MiniMax-M4"
    assert rt_settings is not None and rt_settings.max_tokens == 16384
    r_test_bad = client.post(f"/api/models/{m_bad_proto['config_id']}/test").json()
    assert r_test_bad["ok"] is False and "Chat Completions" in r_test_bad["detail"]

    # OpenAI responses 构造 OpenAIResponsesModel；OpenAI chat_completions 自动识别 gpt-5/o3 需要 max_completion_tokens
    rec_oai = {
        "model": "gpt-5",
        "provider": "OpenAI",
        "protocol": "responses",
        "base_url": "https://api.openai.com/v1",
        "api_key": "sk-test-openai",
        "reasoning_effort": "medium",
        "context_window": 400_000,
    }
    oai_resp_model, _, _ = build_runtime_from_config(rec_oai)
    assert isinstance(oai_resp_model, OpenAIResponsesModel)

    oai_chat_model = build_llm_model(
        model_name="gpt-5",
        base_url="https://api.openai.com/v1",
        api_key="sk-test-openai",
        protocol="chat_completions",
    )
    assert isinstance(oai_chat_model, ResilientChatCompletionsModel)
    assert oai_chat_model._needs_max_completion_tokens() is True
    mm_chat_model = build_llm_model(
        model_name="MiniMax-M4",
        base_url="https://api.minimax.cn/v1",
        api_key="sk-test-minimax",
        protocol="chat_completions",
    )
    assert isinstance(mm_chat_model, ResilientChatCompletionsModel)
    assert mm_chat_model._needs_max_completion_tokens() is False

    # 3. 能力画像边界：留空思考强度或固定思考模型仍补齐充足 max_tokens，前缀模型与非推理旧版不误发参数
    assert get_model_capabilities("openai/gpt-5", "OpenRouter", "https://openrouter.ai/api/v1")["profile_id"] == "openai_gpt5"
    assert get_model_capabilities("deepseek-ai/DeepSeek-V3", "SiliconFlow")["supports_effort"] is False
    assert get_model_capabilities("glm-4-flash", "智谱 GLM")["supports_effort"] is False

    rec_ds = app.state.db.get_model_config(uid, m_ds["config_id"])
    assert rec_ds is not None
    _, ds_settings, _ = build_runtime_from_config(rec_ds)
    assert ds_settings is not None and ds_settings.max_tokens == 16384 and ds_settings.reasoning is None

    mm25_ms = build_effective_model_settings("", get_model_capabilities("MiniMax-M2.5", "MiniMax"))
    assert mm25_ms is not None and mm25_ms.max_tokens == 16384 and mm25_ms.reasoning is None

    # 4. 自动降档续跑绝不向 DeepSeek V4 / GLM-5.3 下发非法 medium 档位
    ms_max = ModelSettings(reasoning=Reasoning(effort="max"), max_tokens=16384)
    ds_step = _step_down_model_settings(ms_max, aggressive=False, model_name="deepseek-v4-pro")
    assert ds_step.reasoning is not None and ds_step.reasoning.effort == "high"
    glm_step = _step_down_model_settings(ms_max, aggressive=False, model_name="glm-5.3")
    assert glm_step.reasoning is not None and glm_step.reasoning.effort == "high"
    mm_step = _step_down_model_settings(ms_max, aggressive=False, model_name="MiniMax-M4")
    assert mm_step.reasoning is not None and mm_step.reasoning.effort == "medium"

    # 5. 上下文自动压缩必须绑定当前会话活跃模型与客户端，绝不串调 .env 默认模型
    captured_compact_calls: list[dict[str, Any]] = []

    class _FakeCompletions:
        async def create(self, **kwargs: Any) -> Any:
            captured_compact_calls.append(kwargs)
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="已按当前模型压缩历史记录。"))]
            )

    fake_active_client = SimpleNamespace(chat=SimpleNamespace(completions=_FakeCompletions()))
    fake_history = [
        {"role": "user", "content": f"第 {i} 轮：推导脉冲最优控制 HJB 方程 " + ("x" * 120)}
        for i in range(6)
    ]
    _, c_rep = asyncio.run(
        compact_history_async(
            fake_history,
            config=CompactionConfig(max_chars=400, min_turns_to_compact=3, target_keep_turns=2),
            mode="llm",
            client=fake_active_client,
            model_name="deepseek-v4-pro",
            protocol="chat_completions",
        )
    )
    assert c_rep.compacted is True and c_rep.mode == "llm"
    assert len(captured_compact_calls) == 1
    assert captured_compact_calls[0]["model"] == "deepseek-v4-pro"

    # 6. 校验前端构建产物包含 __kernel__ 显式传递与协议提醒文案
    _html, bundle_js, _css = _fetch_spa_bundle(client)
    assert "__kernel__" in bundle_js
    assert "协议自动兼容" in bundle_js
    assert "切回推荐协议" in bundle_js


def test_non_destructive_inject_endpoint_live_sse_coexecution_and_frontend_bundle(tmp_path: Path) -> None:
    """验证真实 uvicorn SSE 运行中调用 POST /api/chats/{chat_id}/inject 无损并入新问题：
    1. 空闲时调用 /inject 返回 injected=False, mode='fallback_send'；
    2. 老问题执行期间调用 /inject 返回 injected=True, mode='live_append'，不取消、不打断老问题；
    3. 同一条 SSE 流先后完整返回老问题结果、user_injected 标记以及新问题结果，且零 cancelled 事件；
    4. SQLite 持久化中完整保留老问题提问、老问题回答、追加新问题（injected=True）与新问题回答，刷新回放一致；
    5. 前端构建产物已将「立即插入」切换至 /inject 且不再用 steer_interrupt 强行打断。
    """
    import asyncio
    import socket
    import threading
    import time
    import urllib.request

    import uvicorn

    q1_started = threading.Event()
    release_q1 = threading.Event()
    seen_calls: list[tuple[str, int]] = []

    async def coexec_runner(
        message: str,
        mode: Literal["chat", "solve"],
        run_state: RunState,
        history: list[Any],
        approval_handler: ApprovalHandler,
    ) -> AsyncIterator[StreamEvent]:
        seen_calls.append((message, len(history)))
        if "OLD_QUESTION" in message:
            q1_started.set()
            yield StreamEvent(event_type="thinking", agent_name="Coordinator", stage="思考过程", content="正在推导老问题...")
            for _ in range(100):
                if release_q1.is_set():
                    break
                await asyncio.sleep(0.02)
            ans1 = "OLD_ANSWER_COMPLETE: 已完整推导 LQR 伴随方程。"
            yield StreamEvent(event_type="text_delta", agent_name="Coordinator", content=ans1)
            yield StreamEvent(
                event_type="done",
                agent_name="Coordinator",
                content=ans1,
                metadata={
                    "input_list": list(history)
                    + [{"role": "user", "content": message}, {"role": "assistant", "content": ans1}]
                },
            )
        else:
            # 第二段必须保留老问题的完整历史上下文
            hist_str = json.dumps(history, ensure_ascii=False, default=str)
            assert "OLD_QUESTION" in hist_str and "OLD_ANSWER_COMPLETE" in hist_str
            ans2 = f"NEW_ANSWER_COMPLETE: 已基于老问题结论继续完成 -> {message}"
            yield StreamEvent(event_type="text_delta", agent_name="Coordinator", content=ans2)
            yield StreamEvent(
                event_type="done",
                agent_name="Coordinator",
                content=ans2,
                metadata={
                    "input_list": list(history)
                    + [{"role": "user", "content": message}, {"role": "assistant", "content": ans2}]
                },
            )

    app = create_app(web_settings=_make_isolated_ws(tmp_path), custom_runner=coexec_runner)
    client = _login_client(app, "inject_tester", "pass1234")
    cookie_val = client.cookies.get("dynopt_session")
    assert cookie_val

    # 校验前端构建包已切换为无损 /inject 而非破坏性打断
    _html, bundle_js, _css = _fetch_spa_bundle(client)
    assert "/inject" in bundle_js
    assert "user_injected" in bundle_js
    assert "顺带追加 · 不打断原问题" in bundle_js
    assert "steer_interrupt" not in bundle_js

    chat_id = client.post("/api/chats", json={"title": "无损追加测试", "mode": "chat"}).json()["chat"]["chat_id"]

    # 1. 空闲时调用 /inject 应幂等返回 fallback_send
    r_idle = client.post(f"/api/chats/{chat_id}/inject", json={"message": "空闲测试"})
    assert r_idle.status_code == 200
    assert r_idle.json()["injected"] is False
    assert r_idle.json()["mode"] == "fallback_send"

    # 2. 起真实本地临时 uvicorn，在老问题思考期间并发调用 /inject 并验证新老问题全部完成
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()

    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
    server = uvicorn.Server(config)
    t_srv = threading.Thread(target=server.run, daemon=True)
    t_srv.start()
    no_proxy = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    for _ in range(40):
        try:
            with no_proxy.open(f"http://127.0.0.1:{port}/api/health", timeout=0.5):
                break
        except Exception:
            time.sleep(0.1)

    sse_chunks: list[str] = []

    def _run_stream() -> None:
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/chats/{chat_id}/stream",
            data=json.dumps({"message": "OLD_QUESTION: 推导 LQR 伴随方程", "mode": "chat"}).encode("utf-8"),
            headers={"Content-Type": "application/json", "Cookie": f"dynopt_session={cookie_val}"},
            method="POST",
        )
        with no_proxy.open(req, timeout=10) as resp:
            sse_chunks.append(resp.read().decode("utf-8", errors="ignore"))

    try:
        t_stream = threading.Thread(target=_run_stream, daemon=True)
        t_stream.start()
        assert q1_started.wait(timeout=5.0), "老问题流未按预期启动"

        inj_req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/chats/{chat_id}/inject",
            data=json.dumps({"message": "NEW_QUESTION: 顺便给出脉冲切换条件"}).encode("utf-8"),
            headers={"Content-Type": "application/json", "Cookie": f"dynopt_session={cookie_val}"},
            method="POST",
        )
        with no_proxy.open(inj_req, timeout=5) as iresp:
            inj_res = json.loads(iresp.read().decode("utf-8"))
        assert inj_res["injected"] is True
        assert inj_res["mode"] == "live_append"

        # 放行老问题自然跑完 -> 同条 SSE 应自动顺接执行新问题
        release_q1.set()
        t_stream.join(timeout=8.0)
        assert not t_stream.is_alive()

        raw_sse = "".join(sse_chunks)
        assert '"event_type": "cancelled"' not in raw_sse
        assert "OLD_ANSWER_COMPLETE" in raw_sse
        assert '"event_type": "user_injected"' in raw_sse
        assert "NEW_QUESTION: 顺便给出脉冲切换条件" in raw_sse
        assert "NEW_ANSWER_COMPLETE" in raw_sse
        assert '"event_type": "done"' in raw_sse
        assert len(seen_calls) == 2

        # 校验 SQLite 无损持久化顺序：老提问 -> 老回答 -> 新追加提问(injected=True) -> 新回答，零 cancelled
        detail_req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/chats/{chat_id}",
            headers={"Cookie": f"dynopt_session={cookie_val}"},
        )
        with no_proxy.open(detail_req, timeout=5) as dresp:
            detail = json.loads(dresp.read().decode("utf-8"))["chat"]
        items = detail["items"]
        assert not any(it["event_type"] == "cancelled" for it in items)
        u_items = [it for it in items if it["event_type"] == "user_message"]
        a_items = [it for it in items if it["event_type"] == "assistant_message"]
        assert len(u_items) == 2
        assert "OLD_QUESTION" in u_items[0]["payload"]["content"]
        assert "NEW_QUESTION" in u_items[1]["payload"]["content"]
        assert u_items[1]["payload"].get("injected") is True
        assert len(a_items) == 2
        assert "OLD_ANSWER_COMPLETE" in a_items[0]["payload"]["content"]
        assert "NEW_ANSWER_COMPLETE" in a_items[1]["payload"]["content"]
    finally:
        release_q1.set()
        server.should_exit = True
        t_srv.join(timeout=3.0)


def test_add_context_mcp_toggles_and_plan_goal_execution_modes(tmp_path: Path) -> None:
    """验证左下角「+」菜单的 arXiv/Lacuna MCP 可选开关、未选仅本地库硬隔离、以及计划模式(Plan)/目标模式(Goal)全链路。"""
    import asyncio
    from types import SimpleNamespace

    from agents import Agent, FunctionTool, Model, ModelResponse, RunContextWrapper, Usage
    from openai.types.responses import (
        Response,
        ResponseCompletedEvent,
        ResponseOutputMessage,
        ResponseOutputText,
        ResponseTextDeltaEvent,
    )

    from app.routers.chats import _select_active_mcp_servers
    from dynopt.agents import build_research_team
    from dynopt.agents.common import normalize_enabled_mcps, normalize_execution_mode
    from dynopt.runner import stream_agent_turn

    # 1. 参数归一化校验
    assert normalize_enabled_mcps(["arxiv", "lacuna", "arxiv_research"]) == [
        "arxiv_research",
        "lacuna_research",
    ]
    assert normalize_enabled_mcps([]) == []
    assert normalize_execution_mode("plan") == "plan"
    assert normalize_execution_mode("goal") == "goal"
    assert normalize_execution_mode("unknown") == "standard"

    # 2. 硬隔离验证：未勾选外部 MCP（local_literature_only=True）-> 零外部 MCP、剥离外部学术检索工具、保留本地 RAG
    fake_arxiv = SimpleNamespace(name="arxiv_research")
    fake_lacuna = SimpleNamespace(name="lacuna_research")
    team_local = build_research_team(
        model="dummy",
        mcp_servers=[fake_arxiv, fake_lacuna],
        local_literature_only=True,
        execution_mode="standard",
    )
    assert list(team_local.coordinator.mcp_servers or []) == []
    assert list(team_local.formulator.mcp_servers or []) == []
    assert list(team_local.paper_writer.mcp_servers or []) == []
    pw_local_tools = {t.name for t in team_local.paper_writer.tools if isinstance(t, FunctionTool)}
    assert "search_research_literature" in pw_local_tools
    assert "list_indexed_literature" in pw_local_tools
    assert "search_academic_papers" not in pw_local_tools
    assert "download_and_ingest_arxiv" not in pw_local_tools

    # 3. 勾选外部 MCP -> 精确挂载所选服务并开放学术检索工具
    team_ext = build_research_team(
        model="dummy",
        mcp_servers=[fake_arxiv, fake_lacuna],
        local_literature_only=False,
        execution_mode="standard",
    )
    assert [getattr(s, "name", "") for s in team_ext.coordinator.mcp_servers] == [
        "arxiv_research",
        "lacuna_research",
    ]
    assert [getattr(s, "name", "") for s in team_ext.paper_writer.mcp_servers] == [
        "arxiv_research",
        "lacuna_research",
    ]
    pw_ext_tools = {t.name for t in team_ext.paper_writer.tools if isinstance(t, FunctionTool)}
    assert "search_academic_papers" in pw_ext_tools
    assert "download_and_ingest_arxiv" in pw_ext_tools

    # 4. 计划模式（Plan Mode）硬隔离：剥离写文件/终端/沙盒/编译工具，保留只读调研与任务清单/选项工具
    team_plan = build_research_team(model="dummy", local_literature_only=True, execution_mode="plan")
    coord_plan_tools = {t.name for t in team_plan.coordinator.tools if isinstance(t, FunctionTool)}
    pw_plan_tools = {t.name for t in team_plan.paper_writer.tools if isinstance(t, FunctionTool)}
    for blocked in ("edit_workspace_file", "run_workspace_command", "delete_indexed_literature", "call_solver"):
        assert blocked not in coord_plan_tools
    for blocked in ("edit_workspace_file", "write_tex_section", "compile_latex_pdf", "init_latex_project"):
        assert blocked not in pw_plan_tools
    for kept in ("search_research_literature", "inspect_file_outline", "read_workspace_file", "update_task_checklist", "ask_user_options"):
        assert kept in coord_plan_tools

    # 5. 动态提示词注入验证（本地仅库 / 外部 MCP 开启 / 计划模式 / 目标模式）
    st_local_plan = RunState(enabled_mcps=[], retrieval_scope_controlled=True, execution_mode="plan")
    p_coord_lp = team_plan.coordinator.instructions(RunContextWrapper(context=st_local_plan), team_plan.coordinator)  # type: ignore[misc]
    assert "仅本地科研文献库" in p_coord_lp
    assert "计划模式（Plan Mode" in p_coord_lp

    st_ext_goal = RunState(
        enabled_mcps=["arxiv_research", "lacuna_research"],
        retrieval_scope_controlled=True,
        execution_mode="goal",
    )
    p_pw_eg = team_ext.paper_writer.instructions(RunContextWrapper(context=st_ext_goal), team_ext.paper_writer)  # type: ignore[misc]
    assert "arXiv MCP + Lacuna MCP" in p_pw_eg
    assert "目标模式（Goal Mode" in p_pw_eg

    # 6. 目标模式运行引擎步数预算自动提升至 >= 320 且排障上限 >= 5
    class _QuickDoneModel(Model):
        async def get_response(self, *args: Any, **kwargs: Any) -> ModelResponse:
            return ModelResponse(output=[], usage=Usage(), response_id="unused")

        async def stream_response(self, *args: Any, **kwargs: Any) -> AsyncIterator[Any]:
            txt = "目标已验收达成。"
            yield ResponseTextDeltaEvent(
                content_index=0,
                delta=txt,
                item_id="m_goal",
                logprobs=[],
                output_index=0,
                sequence_number=1,
                type="response.output_text.delta",
            )
            msg = ResponseOutputMessage(
                id="m_goal",
                role="assistant",
                status="completed",
                type="message",
                content=[ResponseOutputText(annotations=[], text=txt, type="output_text")],
            )
            yield ResponseCompletedEvent(
                response=Response(
                    id="r_goal",
                    created_at=0.0,
                    error=None,
                    incomplete_details=None,
                    instructions=None,
                    metadata={},
                    model="fake",
                    object="response",
                    output=[msg],
                    parallel_tool_calls=False,
                    temperature=0.0,
                    tool_choice="auto",
                    tools=[],
                    top_p=1.0,
                    status="completed",
                ),
                sequence_number=2,
                type="response.completed",
            )

    goal_state = RunState(execution_mode="goal")
    goal_agent = Agent[RunState](name="Coordinator", instructions="test", model=_QuickDoneModel())
    goal_evs = asyncio.run(
        (lambda: _collect_async(stream_agent_turn(goal_agent, "完成最终目标", run_state=goal_state)))()
    )
    assert goal_evs[-1].event_type == "done"
    assert int(goal_evs[-1].metadata.get("total_turns_budget") or 0) >= 320
    assert goal_state.max_debug_rounds >= 5

    # 7. FastAPI 路由按需过滤 MCP 与持久化 enabled_mcps / execution_mode
    observed_states: list[tuple[list[str], bool, str, int]] = []

    async def inspect_runner(
        message: str,
        mode: Literal["chat", "solve"],
        run_state: RunState,
        history: list[Any],
        approval_handler: ApprovalHandler,
    ) -> AsyncIterator[StreamEvent]:
        observed_states.append(
            (
                list(run_state.enabled_mcps),
                bool(run_state.retrieval_scope_controlled),
                str(run_state.execution_mode),
                int(run_state.max_debug_rounds),
            )
        )
        yield StreamEvent(event_type="text_delta", agent_name="Coordinator", content=f"ok:{run_state.execution_mode}")
        yield StreamEvent(event_type="done", agent_name="Coordinator", content=f"ok:{run_state.execution_mode}")

    app = create_app(web_settings=_make_isolated_ws(tmp_path), custom_runner=inspect_runner)
    app.state.mcp_servers = [fake_arxiv, fake_lacuna]
    fake_req = SimpleNamespace(app=app)
    assert _select_active_mcp_servers(fake_req, []) == ([], [], [])  # type: ignore[arg-type]
    sel_one, conn_one, miss_one = _select_active_mcp_servers(fake_req, ["arxiv"])  # type: ignore[arg-type]
    assert [s.name for s in sel_one] == ["arxiv_research"] and conn_one == ["arxiv_research"] and miss_one == []
    sel_both, conn_both, miss_both = _select_active_mcp_servers(fake_req, ["arxiv", "lacuna"])  # type: ignore[arg-type]
    assert [s.name for s in sel_both] == ["arxiv_research", "lacuna_research"] and not miss_both

    client = _login_client(app, "mode_tester", "pass1234")
    chat_id = client.post("/api/chats", json={"title": "加号菜单模式测试", "mode": "chat"}).json()["chat"]["chat_id"]

    # 默认不传 enabled_mcps -> 仅本地库 + standard
    with client.stream("POST", f"/api/chats/{chat_id}/stream", json={"message": "仅本地库检索"}) as r1:
        assert r1.status_code == 200
        _ = r1.read()
    # 开启双 MCP + 目标模式
    with client.stream(
        "POST",
        f"/api/chats/{chat_id}/stream",
        json={"message": "开启双MCP与目标模式", "enabled_mcps": ["arxiv", "lacuna"], "execution_mode": "goal"},
    ) as r2:
        assert r2.status_code == 200
        _ = r2.read()
    # 切换计划模式 + 仅开 Lacuna
    with client.stream(
        "POST",
        f"/api/chats/{chat_id}/stream",
        json={"message": "计划模式先规划", "enabled_mcps": ["lacuna"], "execution_mode": "plan"},
    ) as r3:
        assert r3.status_code == 200
        _ = r3.read()

    assert observed_states[0] == ([], True, "standard", 3)
    assert observed_states[1] == (["arxiv_research", "lacuna_research"], True, "goal", 5)
    assert observed_states[2][0] == ["lacuna_research"]
    assert observed_states[2][1] is True
    assert observed_states[2][2] == "plan"

    detail = client.get(f"/api/chats/{chat_id}").json()["chat"]
    u_msgs = [it for it in detail["items"] if it["event_type"] == "user_message"]
    assert u_msgs[0]["payload"]["enabled_mcps"] == [] and u_msgs[0]["payload"]["execution_mode"] == "standard"
    assert u_msgs[1]["payload"]["enabled_mcps"] == ["arxiv_research", "lacuna_research"] and u_msgs[1]["payload"]["execution_mode"] == "goal"
    assert u_msgs[2]["payload"]["enabled_mcps"] == ["lacuna_research"] and u_msgs[2]["payload"]["execution_mode"] == "plan"

    # 8. 前端构建包校验
    _html, bundle_js, _css = _fetch_spa_bundle(client)
    for token in (
        "composerAddContextTrigger",
        "composerAddContextPopover",
        "arXiv MCP",
        "Lacuna MCP",
        "未选仅查本地库",
        "计划模式",
        "目标模式",
        "enabled_mcps",
        "execution_mode",
    ):
        assert token in bundle_js, f"Missing UI token in bundle: {token}"


async def _collect_async(aiter: AsyncIterator[StreamEvent]) -> list[StreamEvent]:
    return [ev async for ev in aiter]


def test_stream_error_preserves_history_sliding_task_list_and_heartbeat(tmp_path: Path) -> None:
    """回归验证实机 429 与长运行假死根因：
    1. 已有对话历史的会话在后续轮次遇到 429 等错误（done 携带 input_list=[] / had_error=True）时，
       严禁把 SQLite 中的 chats.history_json 覆盖清空为 []；
    2. 任务清单超过 12 条时，SSE 推送与 run_state 必须滑动保留最近 12 条（含最新 in_progress），不再冻结在前 12 条；
    3. 定时心跳 stage_change(heartbeat=True) 正常通过 SSE 送达前端保活，且不污染 SQLite chat_items；
    4. 前端打包产物在流式等待模型推理期间显示「模型推理规划中」而非误报「阶段任务已完成」。
    """
    from typing import Any, AsyncIterator, Literal

    from dynopt.context import RunState
    from dynopt.runner import ApprovalHandler, StreamEvent

    turn_calls: list[list[Any]] = []

    async def fault_and_steps_runner(
        message: str,
        mode: Literal["chat", "solve"],
        run_state: RunState,
        history: list[Any],
        approval_handler: ApprovalHandler,
    ) -> AsyncIterator[StreamEvent]:
        turn_calls.append(list(history))
        if message == "TURN_1_OK":
            yield StreamEvent(event_type="text_delta", agent_name="Coordinator", content="首轮结果已产出。")
            yield StreamEvent(
                event_type="done",
                agent_name="Coordinator",
                content="首轮结果已产出。",
                metadata={
                    "input_list": [
                        {"role": "user", "content": "TURN_1_OK"},
                        {"role": "assistant", "content": "首轮结果已产出。"},
                    ]
                },
            )
            return

        if message == "TURN_2_RATE_LIMIT":
            # 模拟连续 15 步任务 + 心跳 + 最终 429 报错
            steps: list[dict[str, str]] = []
            for idx in range(1, 16):
                for s in steps:
                    if s["status"] == "in_progress":
                        s["status"] = "done"
                steps.append({"title": f"任务步骤_{idx}", "status": "in_progress"})
                yield StreamEvent(
                    event_type="task_list",
                    agent_name="Coordinator",
                    metadata={"steps": [dict(s) for s in steps]},
                )
            yield StreamEvent(
                event_type="stage_change",
                agent_name="Coordinator",
                stage="进行中",
                content="Coordinator 正在等待模型推理响应（已耗时 15s）...",
                metadata={"heartbeat": True, "phase": "llm_wait", "elapsed_seconds": 15},
            )
            yield StreamEvent(
                event_type="error",
                agent_name="Coordinator",
                stage="idle",
                content="RateLimitError: Error code: 429 - Token Plan 用量上限",
            )
            yield StreamEvent(
                event_type="done",
                agent_name="Coordinator",
                content="",
                metadata={"input_list": [], "had_error": True},
            )
            return

        yield StreamEvent(event_type="text_delta", agent_name="Coordinator", content="继续完成。")
        yield StreamEvent(
            event_type="done",
            agent_name="Coordinator",
            content="继续完成。",
            metadata={
                "input_list": list(history)
                + [
                    {"role": "user", "content": message},
                    {"role": "assistant", "content": "继续完成。"},
                ]
            },
        )

    ws_cfg = _make_isolated_ws(tmp_path)
    app = create_app(web_settings=ws_cfg, custom_runner=fault_and_steps_runner)
    client = _login_client(app, username="resilient_user")

    chat_id = client.post("/api/chats", json={"title": "防丢历史测试", "mode": "chat"}).json()["chat"]["chat_id"]

    # Turn 1：正常完成并写入 2 条历史
    r1 = client.post(f"/api/chats/{chat_id}/stream", json={"message": "TURN_1_OK", "mode": "chat"})
    assert r1.status_code == 200
    saved_after_1 = app.state.db.get_chat(chat_id, client.get("/api/auth/me").json()["user"]["user_id"])
    assert len(saved_after_1["history"]) == 2

    # Turn 2：15 步任务 + 心跳 + 429 报错
    r2 = client.post(f"/api/chats/{chat_id}/stream", json={"message": "TURN_2_RATE_LIMIT", "mode": "chat"})
    assert r2.status_code == 200
    sse_events = [
        json.loads(line[6:])
        for line in r2.text.splitlines()
        if line.startswith("data: ")
    ]

    # 校验第 15 步任务滑动保留且处于 in_progress
    task_frames = [ev for ev in sse_events if ev.get("event_type") == "task_list"]
    assert len(task_frames) == 15
    last_steps = task_frames[-1]["metadata"]["steps"]
    assert len(last_steps) == 12
    assert last_steps[0]["title"] == "任务步骤_4"
    assert last_steps[-1] == {"title": "任务步骤_15", "status": "in_progress"}

    # 校验心跳通过 SSE 送达，且未写入 SQLite chat_items
    hb_frames = [ev for ev in sse_events if ev.get("event_type") == "stage_change" and ev.get("metadata", {}).get("heartbeat") is True]
    assert len(hb_frames) == 1
    uid = client.get("/api/auth/me").json()["user"]["user_id"]
    saved_after_2 = app.state.db.get_chat(chat_id, uid)
    assert not any(
        it["event_type"] == "stage_change" and it["payload"].get("metadata", {}).get("heartbeat") is True
        for it in saved_after_2["items"]
    )

    # 关键校验：429 报错后数据库 history 必须完好保留 Turn 1（绝不被 [] 覆盖），并同时留存被打断的 Turn 2 请求以供「继续」承接
    assert len(saved_after_2["history"]) == 4
    assert saved_after_2["history"][0]["content"] == "TURN_1_OK"
    assert saved_after_2["history"][2]["content"] == "TURN_2_RATE_LIMIT"

    # Turn 3：用户发「继续」，runner 必须收到完整历史（含 Turn 1 与中断的 Turn 2）而非 []
    r3 = client.post(f"/api/chats/{chat_id}/stream", json={"message": "继续", "mode": "chat"})
    assert r3.status_code == 200
    assert len(turn_calls) == 3
    assert len(turn_calls[2]) == 4
    assert turn_calls[2][0]["content"] == "TURN_1_OK"
    assert turn_calls[2][2]["content"] == "TURN_2_RATE_LIMIT"

    # 验证前端打包产物包含流式等待期的「模型推理规划中」提示
    _html, bundle_js, _css = _fetch_spa_bundle(client)
    assert "模型推理规划中" in bundle_js


def test_workspace_context_menu_file_operations_and_security_guards(tmp_path: Path, monkeypatch) -> None:
    """验证右侧项目文件树右键菜单全套文件操作 API（复制/剪切/粘贴/重命名/删除/下载/系统定位/绝对路径）与安全防线。"""
    import app.routers.workspace as ws_router

    ws_cfg = _make_isolated_ws(tmp_path)
    ws_root = ws_cfg.default_workspace_root
    # 准备测试目录、文件以及受保护的 .env / .git 文件
    (ws_root / "sub_a").mkdir(parents=True, exist_ok=True)
    (ws_root / "sub_a" / "note.txt").write_text("sub note content\n", encoding="utf-8")
    (ws_root / "sub_b").mkdir(parents=True, exist_ok=True)
    (ws_root / ".env").write_text("SECRET_KEY=do_not_expose\n", encoding="utf-8")
    (ws_root / ".git").mkdir(parents=True, exist_ok=True)
    (ws_root / ".git" / "config").write_text("[core]\n", encoding="utf-8")

    app = create_app(web_settings=ws_cfg)
    client = _login_client(app, username="file_ops_user")

    # 1. GET /api/workspace/tree 返回目录 abs_path 与每个条目的 abs_path
    r_tree = client.get("/api/workspace/tree")
    assert r_tree.status_code == 200
    tree = r_tree.json()
    assert Path(tree["abs_path"]).resolve() == ws_root.resolve()
    hello_entry = next(e for e in tree["entries"] if e["name"] == "hello.py")
    assert Path(hello_entry["abs_path"]).resolve() == (ws_root / "hello.py").resolve()

    # 2. 复制与创建副本：同目录冲突自动追加 _copy / _copy_2，不覆盖原文件
    r_dup1 = client.post(
        "/api/workspace/entry/copy",
        json={"src_paths": ["hello.py"], "dest_dir": "", "mode": "copy"},
    )
    assert r_dup1.status_code == 200
    assert r_dup1.json()["items"][0]["dest_rel_path"] == "hello_copy.py"
    assert (ws_root / "hello_copy.py").read_text(encoding="utf-8") == "print('hello')\n"

    r_dup2 = client.post(
        "/api/workspace/entry/copy",
        json={"src_paths": ["hello.py"], "dest_dir": "", "mode": "copy"},
    )
    assert r_dup2.status_code == 200
    assert r_dup2.json()["items"][0]["dest_rel_path"] == "hello_copy_2.py"

    # 复制文件夹到另一个子目录
    r_copy_dir = client.post(
        "/api/workspace/entry/copy",
        json={"src_paths": ["sub_a"], "dest_dir": "sub_b", "mode": "copy"},
    )
    assert r_copy_dir.status_code == 200
    assert (ws_root / "sub_b" / "sub_a" / "note.txt").read_text(encoding="utf-8") == "sub note content\n"

    # 禁止将文件夹复制或移动到自身或其子目录
    r_self_copy = client.post(
        "/api/workspace/entry/copy",
        json={"src_paths": ["sub_a"], "dest_dir": "sub_a", "mode": "copy"},
    )
    assert r_self_copy.status_code == 400

    # 3. 剪切移动：跨目录移动文件；目标同名时返回 409 不静默覆盖
    r_cut = client.post(
        "/api/workspace/entry/copy",
        json={"src_paths": ["hello_copy_2.py"], "dest_dir": "sub_b", "mode": "cut"},
    )
    assert r_cut.status_code == 200
    assert not (ws_root / "hello_copy_2.py").exists()
    assert (ws_root / "sub_b" / "hello_copy_2.py").is_file()

    (ws_root / "sub_b" / "hello.py").write_text("existing\n", encoding="utf-8")
    r_cut_conflict = client.post(
        "/api/workspace/entry/copy",
        json={"src_paths": ["hello.py"], "dest_dir": "sub_b", "mode": "cut"},
    )
    assert r_cut_conflict.status_code == 409
    assert (ws_root / "hello.py").is_file()
    assert (ws_root / "sub_b" / "hello.py").read_text(encoding="utf-8") == "existing\n"

    # 4. 重命名：普通重命名、仅大小写重命名（Windows 兼容）、重名冲突 409、非法字符 400
    r_ren = client.post(
        "/api/workspace/entry/rename",
        json={"rel_path": "hello_copy.py", "new_name": "renamed_script.py"},
    )
    assert r_ren.status_code == 200
    assert r_ren.json()["new_rel_path"] == "renamed_script.py"
    assert (ws_root / "renamed_script.py").is_file()

    r_ren_case = client.post(
        "/api/workspace/entry/rename",
        json={"rel_path": "renamed_script.py", "new_name": "Renamed_Script.py"},
    )
    assert r_ren_case.status_code == 200
    assert r_ren_case.json()["name"] == "Renamed_Script.py"
    assert any(p.name == "Renamed_Script.py" for p in ws_root.iterdir())

    assert (
        client.post(
            "/api/workspace/entry/rename",
            json={"rel_path": "Renamed_Script.py", "new_name": "hello.py"},
        ).status_code
        == 409
    )
    assert (
        client.post(
            "/api/workspace/entry/rename",
            json={"rel_path": "Renamed_Script.py", "new_name": "bad:name?.py"},
        ).status_code
        == 400
    )

    # 5. 单文件下载 + 目录/敏感文件保护
    r_dl = client.get("/api/workspace/entry/download", params={"rel_path": "hello.py"})
    assert r_dl.status_code == 200
    assert r_dl.content == (ws_root / "hello.py").read_bytes()
    assert "hello.py" in (r_dl.headers.get("content-disposition") or "")
    assert client.get("/api/workspace/entry/download", params={"rel_path": "sub_a"}).status_code == 404
    assert client.get("/api/workspace/entry/download", params={"rel_path": ".env"}).status_code == 403

    # 6. 系统文件管理器定位（mock subprocess.Popen 避免测试弹出资源管理器）
    popen_calls: list[Any] = []
    monkeypatch.setattr(ws_router.subprocess, "Popen", lambda args, **kw: popen_calls.append(args))
    r_rev_file = client.post("/api/workspace/entry/reveal", json={"rel_path": "hello.py"})
    assert r_rev_file.status_code == 200
    assert Path(r_rev_file.json()["abs_path"]).resolve() == (ws_root / "hello.py").resolve()
    r_rev_root = client.post("/api/workspace/entry/reveal", json={"rel_path": ""})
    assert r_rev_root.status_code == 200
    assert len(popen_calls) == 2
    assert client.post("/api/workspace/entry/reveal", json={"rel_path": "missing_xyz.py"}).status_code == 404

    # 7. 批量删除（同时删除文件与非空文件夹）
    r_del = client.post(
        "/api/workspace/entry/delete",
        json={"rel_paths": ["Renamed_Script.py", "sub_b"]},
    )
    assert r_del.status_code == 200
    assert set(r_del.json()["deleted"]) == {"Renamed_Script.py", "sub_b"}
    assert not (ws_root / "Renamed_Script.py").exists()
    assert not (ws_root / "sub_b").exists()

    # 8. 安全护栏：拦截项目根目录删除、Path-Jail 越权、.env 与 .git 保护
    assert client.post("/api/workspace/entry/delete", json={"rel_paths": [""]}).status_code == 400
    assert client.post("/api/workspace/entry/delete", json={"rel_paths": ["../outside.txt"]}).status_code == 403
    assert client.post("/api/workspace/entry/delete", json={"rel_paths": [".env"]}).status_code == 403
    assert client.post("/api/workspace/entry/delete", json={"rel_paths": [".git/config"]}).status_code == 403
    assert (
        client.post(
            "/api/workspace/entry/rename",
            json={"rel_path": ".env", "new_name": "env_leaked.txt"},
        ).status_code
        == 403
    )

    # 9. 校验新构建的前端产物包含完整右键菜单、文本拖选复制菜单、一键复制与新 API 接入
    _html, bundle_js, _css = _fetch_spa_bundle(client)
    for token in (
        "workspaceContextMenu",
        "复制绝对路径",
        "复制项目根目录地址",
        "在系统文件夹中显示",
        "创建副本",
        "/api/workspace/entry/delete",
        "/api/workspace/entry/rename",
        "/api/workspace/entry/copy",
        "/api/workspace/entry/reveal",
        "/api/workspace/entry/download",
        "textContextMenu",
        "复制选中内容",
        "引用到输入框",
        "复制整条提问",
        "复制整条回答",
        "复制全文",
        "填入输入框",
        "data-copy-block",
        "data-copy-btn",
    ):
        assert token in bundle_js, f"Missing context-menu token in bundle: {token}"


def test_project_picker_pinning_and_left_drawer_workspace_grouping(tmp_path: Path, monkeypatch) -> None:
    """验证搜索式项目选择器、项目目录/会话置顶持久化、左侧抽屉按项目分组及旧库平滑迁移。"""
    import sqlite3

    import app.routers.workspace as ws_router
    from app.db.database import AppDatabase

    # 1. 验证既有历史 SQLite（不含 is_pinned / pinned_at / workspace_id 列）零停机平滑迁移
    legacy_db_path = tmp_path / "legacy_app.sqlite"
    with sqlite3.connect(str(legacy_db_path)) as conn:
        conn.executescript(
            """
            CREATE TABLE users (
                user_id TEXT PRIMARY KEY,
                username TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE chats (
                chat_id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                title TEXT NOT NULL,
                mode TEXT NOT NULL DEFAULT 'chat',
                run_state_json TEXT NOT NULL DEFAULT '{}',
                history_json TEXT NOT NULL DEFAULT '[]',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE workspaces (
                workspace_id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                name TEXT NOT NULL,
                root_path TEXT NOT NULL,
                is_active INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL
            );
            INSERT INTO users VALUES ('u1', 'legacy', 'pbkdf2_sha256$00$00', '2026-01-01T00:00:00Z');
            INSERT INTO chats VALUES ('c1', 'u1', '老对话', 'chat', '{}', '[]', '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z');
            INSERT INTO workspaces VALUES ('w1', 'u1', 'old_ws', 'C:/old_ws', 1, '2026-01-01T00:00:00Z');
            """
        )
    migrated = AppDatabase(legacy_db_path)
    assert migrated.list_chats("u1")[0]["is_pinned"] is False
    assert migrated.list_chats("u1")[0]["workspace_id"] is None
    assert migrated.list_workspaces("u1")[0]["is_pinned"] is False

    # 2. 多项目目录挂载 + 置顶排序持久化 + 跨用户隔离
    ws_cfg = _make_isolated_ws(tmp_path)
    proj_alpha = tmp_path / "proj_alpha"
    proj_beta = tmp_path / "proj_beta"
    proj_alpha.mkdir()
    proj_beta.mkdir()

    app = create_app(web_settings=ws_cfg)
    c_alice = _login_client(app, username="pin_alice")
    c_bob = _login_client(app, username="pin_bob")

    # 触发默认工作区并挂载两个新项目
    w0 = c_alice.get("/api/workspace/list").json()["active"]
    wa = c_alice.post("/api/workspace/attach", json={"root_path": str(proj_alpha)}).json()["workspace"]
    wb = c_alice.post("/api/workspace/attach", json={"root_path": str(proj_beta)}).json()["workspace"]
    assert wb["is_active"] is True

    # 置顶非激活项目 proj_alpha -> 必须排在项目列表第 1 位
    r_pin_ws = c_alice.put(f"/api/workspace/{wa['workspace_id']}/pin", json={"pinned": True})
    assert r_pin_ws.status_code == 200
    assert r_pin_ws.json()["workspace"]["is_pinned"] is True
    ws_order = [w["workspace_id"] for w in c_alice.get("/api/workspace/list").json()["workspaces"]]
    assert ws_order[0] == wa["workspace_id"]

    # 跨用户隔离：Bob 不能置顶 Alice 的项目
    assert c_bob.put(f"/api/workspace/{wa['workspace_id']}/pin", json={"pinned": False}).status_code == 404

    # 支持直接打开任意（含非当前激活）项目的系统目录
    popen_calls: list[Any] = []
    monkeypatch.setattr(ws_router.subprocess, "Popen", lambda args, **kw: popen_calls.append(args))
    r_rev = c_alice.post(f"/api/workspace/{wa['workspace_id']}/reveal")
    assert r_rev.status_code == 200
    assert Path(r_rev.json()["abs_path"]).resolve() == proj_alpha.resolve()
    assert len(popen_calls) == 1

    # 3. 会话自动关联项目目录、手动调整归属、置顶会话与移除项目挂载不丢对话
    c_default = c_alice.post("/api/chats", json={"title": "Beta 默认会话"}).json()["chat"]
    assert c_default["workspace_id"] == wb["workspace_id"]

    c_alpha = c_alice.post(
        "/api/chats",
        json={"title": "Alpha 专属会话", "workspace_id": wa["workspace_id"]},
    ).json()["chat"]
    assert c_alpha["workspace_id"] == wa["workspace_id"]

    # 置顶较早的 c_default -> 必须排在会话列表最前
    r_pin_chat = c_alice.put(f"/api/chats/{c_default['chat_id']}/pin", json={"pinned": True})
    assert r_pin_chat.status_code == 200
    assert r_pin_chat.json()["chat"]["is_pinned"] is True
    chat_order = [c["chat_id"] for c in c_alice.get("/api/chats").json()["chats"]]
    assert chat_order[0] == c_default["chat_id"]

    # 将 c_default 改归入默认工作区 w0，再取消置顶
    r_move = c_alice.put(f"/api/chats/{c_default['chat_id']}/workspace", json={"workspace_id": w0["workspace_id"]})
    assert r_move.status_code == 200
    assert r_move.json()["chat"]["workspace_id"] == w0["workspace_id"]
    assert c_alice.put(f"/api/chats/{c_default['chat_id']}/pin", json={"pinned": False}).status_code == 200

    # 解除挂载 proj_alpha：本地磁盘目录必须完好保留，且关联会话 workspace_id 清空为 None 避免成为孤儿会话
    assert c_alice.delete(f"/api/workspace/{wa['workspace_id']}").status_code == 200
    assert proj_alpha.is_dir()
    chats_after_detach = {c["chat_id"]: c for c in c_alice.get("/api/chats").json()["chats"]}
    assert chats_after_detach[c_alpha["chat_id"]]["workspace_id"] is None

    # 4. 校验前端构建产物包含搜索式项目选择器、左侧抽屉置顶区与项目树
    _html, bundle_js, _css = _fetch_spa_bundle(client=c_alice)
    for token in (
        "headerProjectPickerTrigger",
        "railProjectPickerTrigger",
        "leftPinnedSection",
        "leftProjectsSection",
        "leftDrawerContextMenu",
        "搜索项目目录",
        "置顶该项目目录",
        "已置顶",
        "项目目录",
        "在此项目下新建对话",
        "composerResizeHandle",
        "leftRailResizeHandle",
        "rightRailResizeHandle",
        "dynopt_composer_height",
        "dynopt_left_rail_width",
        "dynopt_right_tree_width",
        "btnScrollToBottom",
        "回到最新输出",
    ):
        assert token in bundle_js, f"Missing project-drawer token in bundle: {token}"


def test_user_selectable_target_agent_routing_and_menu_bundle(tmp_path: Path) -> None:
    """校验 + 菜单子专员自选（既支持 Coordinator 自动调度，也支持用户手动直连 6 类专员）与后端/Plan 模式联动。"""
    from app.routers.chats import StreamTurnBody
    from dynopt.agents import build_research_team
    from dynopt.agents.common import normalize_target_agent

    # 1. 名称与别名规范化
    assert normalize_target_agent(None) == "auto"
    assert normalize_target_agent("") == "auto"
    assert normalize_target_agent("auto") == "auto"
    assert normalize_target_agent("paper_writer") == "PaperWriter"
    assert normalize_target_agent("PaperWriter") == "PaperWriter"
    assert normalize_target_agent("formulator") == "Formulator"
    assert normalize_target_agent("solver") == "Solver"
    assert normalize_target_agent("debugger") == "Debugger"
    assert normalize_target_agent("analyst") == "Analyst"
    assert normalize_target_agent("illustrator") == "Illustrator"
    assert normalize_target_agent("unknown_xyz") == "auto"

    # 2. ResearchTeam.resolve_starting_agent 自动调度 vs 用户显式指定
    team = build_research_team(execution_mode="standard")
    assert team.resolve_starting_agent("auto", has_history=False).name == "Coordinator"
    assert (
        team.resolve_starting_agent("auto", active_agent_name="PaperWriter", has_history=True).name
        == "PaperWriter"
    )
    for spec_name in ("Formulator", "Solver", "Debugger", "Analyst", "Illustrator", "PaperWriter"):
        chosen = team.resolve_starting_agent(spec_name, has_history=False)
        assert chosen.name == spec_name
        if spec_name == "Formulator":
            assert chosen.tool_use_behavior == "run_llm_again"

    # 3. Plan 只读模式下直连 Solver / Analyst 也会严格剥离写盘与重计算工具
    plan_team = build_research_team(execution_mode="plan")
    solver_plan_tools = {getattr(t, "name", "") for t in plan_team.solver.tools}
    analyst_plan_tools = {getattr(t, "name", "") for t in plan_team.analyst.tools}
    assert "run_in_cuda_sandbox" not in solver_plan_tools
    assert "list_solver_templates" in solver_plan_tools
    assert "run_python_analysis" not in analyst_plan_tools
    assert "plot_control_trajectories" not in analyst_plan_tools
    assert "read_document_file" in analyst_plan_tools

    # 4. API Schema 校验与前端 + 菜单构建产物校验
    body = StreamTurnBody(message="整理参考文献目录", target_agent="paper_writer")
    assert body.target_agent == "PaperWriter"
    assert StreamTurnBody(message="普通任务").target_agent == "auto"

    ws = _make_isolated_ws(tmp_path)
    seen_targets: list[str] = []

    async def _fake_runner(message, mode, run_state, history, approval_handler):
        seen_targets.append(str(run_state.target_agent))
        yield StreamEvent(
            event_type="done",
            agent_name="PaperWriter",
            stage="完成",
            content="已由 PaperWriter 按内置引用规则处理",
            metadata={"input_list": [{"role": "user", "content": message}, {"role": "assistant", "content": "ok"}]},
        )

    app = create_app(web_settings=ws, custom_runner=_fake_runner)
    client = TestClient(app)
    client.post("/api/auth/register", json={"username": "agent_picker", "password": "secret123"})
    chat_id = client.post("/api/chats", json={"title": "专员自选测试", "mode": "chat"}).json()["chat"]["chat_id"]
    resp = client.post(
        f"/api/chats/{chat_id}/stream",
        json={"message": "按内置引用规则拟定参考文献目录", "mode": "chat", "target_agent": "PaperWriter"},
    )
    assert resp.status_code == 200
    assert seen_targets == ["PaperWriter"]

    reloaded = client.get(f"/api/chats/{chat_id}").json()["chat"]
    user_items = [it["payload"] for it in reloaded["items"] if it["event_type"] == "user_message"]
    assert user_items[-1]["target_agent"] == "PaperWriter"

    _html, bundle_js, _css = _fetch_spa_bundle(client)
    for token in (
        "执行专员",
        "自动调度（Coordinator 判断）",
        "恢复自动调度",
        "data-target-agent",
        "data-active-target-agent",
        "dynopt_target_agent",
        "target_agent",
    ):
        assert token in bundle_js, f"Missing subagent picker token in bundle: {token}"
