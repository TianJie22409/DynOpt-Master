"""第 16、17、18 关全链路零 Token 外壳与架构解耦测试（真实数据零污染守卫）。

覆盖验收项：
    1. 内核与外壳严格解耦铁律：AST 扫描 `dynopt/` 全部源码，严禁导入 fastapi / uvicorn / starlette / app；
    2. 注册 / 登录 / Cookie 鉴权 / 登出 / 未授权 401 拦截；
    3. 多会话 CRUD + 无损 `item_json` 刷新回放；
    4. SSE 流 + 异步 Future HITL 审批弹窗并发唤醒恢复（零 Token 假流）；
    5. 网页拖拽上传 `.md` 文献直入隔离 RAG 并可检索命中；
    6. 零 Token 侧边看板 + Path-Jail 产物预览下载 + 越权读盘 403 拦截；
    7. `start.bat` 与 `test.bat` 100% 纯 ASCII 校验；
    8. 真实数据守卫：运行前后真实 `data/knowledge.sqlite` 与 `data/memory.sqlite` 字节数与时间戳严格零变化。
"""

from __future__ import annotations

import ast
import asyncio
import json
import socket
from pathlib import Path
from typing import Any, AsyncIterator, Literal

import httpx
import uvicorn
from fastapi.testclient import TestClient

from app.config import WebSettings
from app.main import create_app
from dynopt.context import RunState
from dynopt.hitl import ApprovalRequest
from dynopt.knowledge import KnowledgeBase, KnowledgeStore, LocalLexicalReranker, set_default_knowledge_base
from dynopt.memory import ResearchMemoryStore, set_default_memory_store
from dynopt.runner import ApprovalHandler, StreamEvent

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _snapshot_real_data() -> dict[str, tuple[int, int]]:
    snap: dict[str, tuple[int, int]] = {}
    for rel in ("data/knowledge.sqlite", "data/memory.sqlite", "data/app.sqlite"):
        p = PROJECT_ROOT / rel
        if p.is_file():
            st = p.stat()
            snap[rel] = (st.st_size, st.st_mtime_ns)
    return snap


def _build_isolated_settings(tmp_path: Path) -> WebSettings:
    data_dir = tmp_path / "data"
    runs_dir = tmp_path / "runs"
    papers_dir = data_dir / "papers"
    data_dir.mkdir(parents=True, exist_ok=True)
    runs_dir.mkdir(parents=True, exist_ok=True)
    papers_dir.mkdir(parents=True, exist_ok=True)
    return WebSettings(
        host="127.0.0.1",
        port=8002,
        app_db_path=data_dir / "app.sqlite",
        runs_dir=runs_dir,
        data_dir=data_dir,
        papers_upload_dir=papers_dir,
        static_dir=PROJECT_ROOT / "static",
        session_secret="unit_test_secret_key_for_dynopt",
    )


def test_kernel_strictly_decoupled_from_web_shell() -> None:
    """架构铁律：dynopt/ 核心内核严禁依赖 fastapi / uvicorn / starlette / app。"""
    forbidden = {"fastapi", "uvicorn", "starlette", "app"}
    for py_file in (PROJECT_ROOT / "dynopt").rglob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    assert top not in forbidden, f"{py_file} 违规导入 Web 依赖 {top}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                assert top not in forbidden, f"{py_file} 违规导入 Web 依赖 {top}"


def test_windows_batch_scripts_are_pure_ascii() -> None:
    for name in ("start.bat", "test.bat"):
        p = PROJECT_ROOT / name
        assert p.is_file(), f"缺少启动脚本: {name}"
        content = p.read_text(encoding="utf-8")
        assert content.isascii(), f"{name} 含非 ASCII 字符，Windows cmd 下可能乱码"
        assert "8002" in content if name == "start.bat" else "pytest" in content


def test_auth_chats_rag_upload_dashboard_and_path_jail(tmp_path: Path) -> None:
    """端到端同步测试：鉴权、多会话、RAG 拖拽入库、零 Token 看板、Path-Jail 防越权 + 真实数据零污染。"""
    before_real = _snapshot_real_data()
    ws = _build_isolated_settings(tmp_path)

    # 隔离本地知识库与长期记忆单例到 tmp_path
    iso_kb = KnowledgeBase(
        store=KnowledgeStore(ws.data_dir / "knowledge.sqlite"),
        embedding_client=None,
        rerank_client=LocalLexicalReranker(),
    )
    iso_mem = ResearchMemoryStore(ws.data_dir / "memory.sqlite")
    iso_mem.upsert("preferred_venue", "ieee_journal 10 pages", category="preference")
    set_default_knowledge_base(iso_kb)
    set_default_memory_store(iso_mem)

    try:
        # 造一份实验产物供看板与安全下载测试
        art_dir = ws.runs_dir / "demo_run_01" / "artifacts"
        art_dir.mkdir(parents=True, exist_ok=True)
        fake_png = art_dir / "trajectory_control.png"
        fake_png.write_bytes(b"\x89PNG\r\n\x1a\nfake_png_bytes")
        (art_dir / "metrics.json").write_text(json.dumps({"J_total": 1.6477}), encoding="utf-8")

        app = create_app(web_settings=ws)
        client = TestClient(app)

        # 首页与健康检查
        assert client.get("/").status_code == 200
        assert client.get("/api/health").json()["port"] == 8002

        # 未登录访问受保护接口 -> 401
        assert client.get("/api/chats").status_code == 401
        assert client.get("/api/dashboard/overview").status_code == 401

        # 注册 -> 重复注册报错 -> /me -> 登出 -> 重新登录
        r_reg = client.post("/api/auth/register", json={"username": "researcher1", "password": "secret123"})
        assert r_reg.status_code == 200
        assert client.post("/api/auth/register", json={"username": "researcher1", "password": "secret123"}).status_code == 400
        assert client.get("/api/auth/me").json()["user"]["username"] == "researcher1"

        client.post("/api/auth/logout")
        assert client.get("/api/auth/me").status_code == 401
        assert client.post("/api/auth/login", json={"username": "researcher1", "password": "wrong"}).status_code == 401
        assert client.post("/api/auth/login", json={"username": "researcher1", "password": "secret123"}).status_code == 200

        # 多会话创建与删除
        c1 = client.post("/api/chats", json={"title": "L6 MFG 测试", "mode": "solve"}).json()["chat"]
        c2 = client.post("/api/chats", json={"title": "临时会话", "mode": "chat"}).json()["chat"]
        assert len(client.get("/api/chats").json()["chats"]) == 2
        assert client.delete(f"/api/chats/{c2['chat_id']}").status_code == 200
        assert len(client.get("/api/chats").json()["chats"]) == 1

        # 拖拽上传论文 .md 直入隔离 RAG 并检索命中
        md_bytes = (
            b"# Congestion Mean-Field Games\n\n"
            b"We enforce Fokker-Planck mass conservation via conservative upwind flux and damped Fictitious Play.\n"
        )
        r_up = client.post(
            "/api/knowledge/upload",
            files={"file": ("mfg_note.md", md_bytes, "text/markdown")},
            data={"corpus_type": "paper"},
        )
        assert r_up.status_code == 200, r_up.text
        assert r_up.json()["ingest"]["chunk_count"] >= 1
        assert client.get("/api/knowledge/documents").json()["total"] == 1
        r_search = client.post("/api/knowledge/search", json={"query": "Fokker-Planck mass conservation", "top_k": 3})
        assert r_search.status_code == 200
        assert len(r_search.json()["hits"]) >= 1

        # 零 Token 侧边看板 + Path-Jail 安全预览 + 越权拦截
        ov = client.get("/api/dashboard/overview").json()
        assert ov["knowledge_doc_count"] == 1
        assert ov["benchmark"]["total_tasks"] == 60
        assert len(ov["runs"]) == 1
        assert len(ov["memories"]) == 1

        r_ok = client.get("/api/files/artifact", params={"path": str(fake_png)})
        assert r_ok.status_code == 200
        assert r_ok.content.startswith(b"\x89PNG")

        # 越权路径尝试读取项目 README.md -> 必须被 Path-Jail 403 拦截
        r_deny = client.get("/api/files/artifact", params={"path": str(PROJECT_ROOT / "README.md")})
        assert r_deny.status_code == 403
    finally:
        set_default_knowledge_base(None)
        set_default_memory_store(None)

    assert _snapshot_real_data() == before_real, "单元测试意外修改了真实 data/ 数据文件！"


def test_sse_stream_with_async_hitl_approval_and_lossless_reload(tmp_path: Path) -> None:
    """全异步并发测试：SSE 推流遇高危审批暂停 -> 网页端提交批准 -> 原地无缝恢复并无损落库。"""
    before_real = _snapshot_real_data()
    ws = _build_isolated_settings(tmp_path)

    async def fake_hitl_runner(
        message: str,
        mode: Literal["chat", "solve"],
        run_state: RunState,
        history: list[Any],
        approval_handler: ApprovalHandler,
    ) -> AsyncIterator[StreamEvent]:
        run_state.record_stage("stage3_solving")
        yield StreamEvent(event_type="stage_change", agent_name="Solver", stage="3/5 沙盒求解", content=f"收到任务({mode}): {message}")
        yield StreamEvent(event_type="tool_call", agent_name="Solver", stage="3/5 沙盒求解", content="run_in_cuda_sandbox", metadata={"arguments": '{"epochs": 5000}'})

        req = ApprovalRequest(
            tool_name="run_in_cuda_sandbox",
            risk_level="high",
            reason="检测到长耗时 GPU 训练任务（5000 epochs），请确认是否批准执行。",
            arguments_preview='{"epochs": 5000}',
            call_id="call_hitl_web_1",
        )
        approved = await approval_handler(req)
        if approved:
            yield StreamEvent(event_type="text_delta", agent_name="Coordinator", stage="completed", content="已获得人工批准，")
            yield StreamEvent(event_type="text_delta", agent_name="Coordinator", stage="completed", content="10D Deep BSDE 求解完成并通过 Hard Gate 校验。")
        else:
            yield StreamEvent(event_type="text_delta", agent_name="Coordinator", stage="completed", content="人工拒绝了该训练请求。")
        yield StreamEvent(
            event_type="done",
            agent_name="Coordinator",
            stage="completed",
            content="",
            metadata={"input_list": [{"role": "user", "content": message}, {"role": "assistant", "content": "ok"}]},
        )

    app = create_app(web_settings=ws, custom_runner=fake_hitl_runner)

    async def _run_async_flow() -> None:
        # 分配临时空闲端口启动真实 uvicorn ASGI 服务，真正端到端验证 TCP SSE 实时推流与并发 HITL 唤醒
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]

        config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
        server = uvicorn.Server(config)
        server_task = asyncio.create_task(server.serve())
        try:
            for _ in range(50):
                if server.started:
                    break
                await asyncio.sleep(0.05)

            async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}", trust_env=False, timeout=15.0) as client:
                r_reg = await client.post("/api/auth/register", json={"username": "hitl_user", "password": "pass1234"})
                assert r_reg.status_code == 200
                chat_id = (await client.post("/api/chats", json={"title": "HITL 审批流", "mode": "solve"})).json()["chat"]["chat_id"]

                events: list[dict[str, Any]] = []
                approved_sent = False

                async with client.stream(
                    "POST",
                    f"/api/chats/{chat_id}/stream",
                    json={"message": "运行 10D Deep BSDE 长训练", "mode": "solve"},
                ) as resp:
                    assert resp.status_code == 200
                    async for line in resp.aiter_lines():
                        if not line.startswith("data: "):
                            continue
                        ev = json.loads(line[6:])
                        events.append(ev)
                        if ev["event_type"] == "approval_required" and not approved_sent:
                            aid = ev["metadata"]["approval_id"]
                            dec = await client.post(f"/api/approvals/{aid}/decision", json={"approved": True})
                            assert dec.status_code == 200
                            approved_sent = True

                assert approved_sent, "SSE 流未触发 approval_required 事件"
                ev_types = [e["event_type"] for e in events]
                assert "stage_change" in ev_types
                assert "tool_call" in ev_types
                assert "approval_required" in ev_types
                assert "text_delta" in ev_types
                assert ev_types[-1] == "done"
                assert "已获得人工批准" in events[-1]["content"]

                # 模拟页面刷新：从 SQLite 无损回放完整轨迹与助手消息
                reloaded = (await client.get(f"/api/chats/{chat_id}")).json()["chat"]
                stored_types = [it["event_type"] for it in reloaded["items"]]
                assert "user_message" in stored_types
                assert "tool_call" in stored_types
                assert "approval_required" in stored_types
                assert "assistant_message" in stored_types
                assert len(reloaded["history"]) == 2
        finally:
            server.should_exit = True
            await server_task

    asyncio.run(_run_async_flow())
    assert _snapshot_real_data() == before_real
