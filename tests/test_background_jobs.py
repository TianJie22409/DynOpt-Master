"""异步后台训练 / 长耗时脚本管理与自动唤醒续聊零 Token 全链路测试。

覆盖验收项：
    1. 纯内核 `BackgroundJobManager`：后台启动 Python 脚本、实时状态查询、日志尾读、预期产物核查、API 密钥隔离；
    2. 后台任务强杀 `cancel_job`：快速终止进程树释放算力并标记 `cancelled`；
    3. HITL 四档权限（Request Review / Default / Auto / Turbo）+ Plan 只读模式拦截 + MiniMax 工具 Schema 兼容；
    4. 真实 TCP 端到端链路：
       - 用户提问 -> Agent 启动后台训练脚本并先结束当前轮回答；
       - 训练脚本继续在后台跑完并产出 `results/train_metrics.json`；
       - 常驻 SSE `/api/chats/{chat_id}/events` 实时收到 `jobs_snapshot` -> `background_job_update(job_started)` ->
         `background_job_update(job_finished)` -> `auto_resume_started` -> `text_delta` -> `done`；
       - Agent 自动唤醒读取真实指标并无损落盘到同一会话历史；
    5. 连续自动唤醒次数熔断（`max_auto_resume_depth`）：防止脚本反复崩溃导致死循环；
    6. 真实数据零污染守卫：`data/knowledge.sqlite` / `data/memory.sqlite` / `data/app.sqlite` 全程零变化。
"""

from __future__ import annotations

import asyncio
import json
import socket
import sys
import time
from pathlib import Path
from typing import Any, AsyncIterator, Literal

import httpx
import pytest
import uvicorn
from fastapi.testclient import TestClient

from app.config import WebSettings
from app.main import create_app
from dynopt.agents import build_research_team
from dynopt.agents.common import filter_agent_tools
from dynopt.context import RunState
from dynopt.hitl import HitlPolicy, evaluate_hitl_approval
from dynopt.runner import ApprovalHandler, StreamEvent
from dynopt.tools.background_jobs import (
    BackgroundJobManager,
    get_default_job_manager,
    set_default_job_manager,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _snapshot_real_data() -> dict[str, tuple[int, int]]:
    snap: dict[str, tuple[int, int]] = {}
    for rel in ("data/knowledge.sqlite", "data/memory.sqlite", "data/app.sqlite"):
        p = PROJECT_ROOT / rel
        if p.is_file():
            st = p.stat()
            snap[rel] = (st.st_size, st.st_mtime_ns)
    return snap


def _build_isolated_settings(tmp_path: Path, *, ws_root: Path) -> WebSettings:
    data_dir = tmp_path / "data"
    runs_dir = tmp_path / "runs"
    papers_dir = data_dir / "papers"
    data_dir.mkdir(parents=True, exist_ok=True)
    runs_dir.mkdir(parents=True, exist_ok=True)
    papers_dir.mkdir(parents=True, exist_ok=True)
    ws_root.mkdir(parents=True, exist_ok=True)
    return WebSettings(
        host="127.0.0.1",
        port=8002,
        app_db_path=data_dir / "app.sqlite",
        runs_dir=runs_dir,
        data_dir=data_dir,
        papers_upload_dir=papers_dir,
        default_workspace_root=ws_root,
        static_dir=PROJECT_ROOT / "static",
        session_secret="unit_test_bg_jobs_secret",
        require_auth=False,
    )


def _wait_job_done(mgr: BackgroundJobManager, job_id: str, timeout: float = 15.0) -> Any:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        rec = mgr.get_job(job_id)
        if rec is not None and rec.status != "running":
            return rec
        time.sleep(0.08)
    return mgr.get_job(job_id)


def test_background_job_manager_lifecycle_outputs_and_secret_stripping(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """内核管理器：异步拉起脚本、实时输出日志、核查产物并剥离敏感密钥环境变量。"""
    monkeypatch.setenv("MINIMAX_API_KEY", "sk-secret-must-not-leak")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-secret-must-not-leak")

    ws = tmp_path / "workspace"
    ws.mkdir(parents=True, exist_ok=True)
    script = ws / "train_pinn.py"
    script.write_text(
        "\n".join(
            [
                "import json, os, time",
                "from pathlib import Path",
                "print('Epoch 1/2 loss=0.4200', flush=True)",
                "time.sleep(0.25)",
                "print('Epoch 2/2 loss=0.0125', flush=True)",
                "out = Path('results')",
                "out.mkdir(parents=True, exist_ok=True)",
                "payload = {",
                "    'loss': 0.0125,",
                "    'converged': True,",
                "    'minimax_leaked': bool(os.environ.get('MINIMAX_API_KEY')),",
                "    'openai_leaked': bool(os.environ.get('OPENAI_API_KEY')),",
                "}",
                "(out / 'metrics.json').write_text(json.dumps(payload), encoding='utf-8')",
            ]
        ),
        encoding="utf-8",
    )

    events: list[tuple[str, str]] = []
    mgr = BackgroundJobManager(logs_root=tmp_path / "bg_logs")
    mgr.register_listener(lambda name, rec: events.append((name, rec.status)))

    try:
        started = mgr.start_job(
            f'"{sys.executable}" -u train_pinn.py',
            label="PINN 单元测试训练",
            cwd=ws,
            expected_outputs=["results/metrics.json"],
            on_complete_instruction="汇总 loss 并验证收敛",
            timeout_seconds=30,
        )
        assert started.status == "running"
        assert started.pid is not None
        assert Path(started.log_path).is_file()

        finished = _wait_job_done(mgr, started.job_id, timeout=15.0)
        assert finished is not None
        assert finished.status == "completed", f"unexpected status={finished.status} err={finished.error_message}"
        assert finished.exit_code == 0

        tail = mgr.read_log_tail(started.job_id, tail_lines=30)
        assert "Epoch 2/2 loss=0.0125" in tail

        outputs = mgr.inspect_outputs(finished)
        assert outputs["expected_outputs"][0]["exists"] is True
        metrics = json.loads((ws / "results" / "metrics.json").read_text(encoding="utf-8"))
        assert metrics["loss"] == 0.0125
        assert metrics["minimax_leaked"] is False
        assert metrics["openai_leaked"] is False

        assert [e[0] for e in events] == ["job_started", "job_finished"]
        assert events[-1][1] == "completed"
    finally:
        mgr.shutdown_all()


def test_background_job_cancel_kills_process_tree(tmp_path: Path) -> None:
    """取消长耗时后台任务应及时杀掉进程树并标记为 cancelled。"""
    ws = tmp_path / "workspace"
    ws.mkdir(parents=True, exist_ok=True)
    mgr = BackgroundJobManager(logs_root=tmp_path / "bg_logs")

    try:
        rec = mgr.start_job(
            f'"{sys.executable}" -u -c "import time; print(\'alive\', flush=True); time.sleep(60)"',
            label="长睡眠取消测试",
            cwd=ws,
            timeout_seconds=120,
        )
        assert rec.status == "running"
        time.sleep(0.35)

        t0 = time.monotonic()
        cancelled = mgr.cancel_job(rec.job_id)
        elapsed = time.monotonic() - t0
        assert cancelled is not None
        assert cancelled.status == "cancelled"
        assert elapsed < 6.0
        assert mgr.count_running() == 0
    finally:
        mgr.shutdown_all()


def test_background_job_hitl_permissions_plan_mode_and_minimax_schema() -> None:
    """校验四档权限策略、计划模式只读隔离以及 MiniMax 非 strict Schema 铁律。"""
    p_review = HitlPolicy(permission_mode="request_review")
    d1 = evaluate_hitl_approval("start_background_job", {"command": "python code/train.py"}, policy=p_review)
    assert d1 is not None
    assert d1.risk_level == "high"

    p_default = HitlPolicy(permission_mode="default")
    d2 = evaluate_hitl_approval("start_background_job", {"command": "python code/train.py"}, policy=p_default)
    assert d2 is not None
    assert d2.risk_level == "medium"

    p_auto = HitlPolicy(permission_mode="auto")
    d3 = evaluate_hitl_approval("start_background_job", {"command": "python code/train.py"}, policy=p_auto)
    assert d3 is None
    d4 = evaluate_hitl_approval("start_background_job", {"command": "rm -rf /tmp/dangerous"}, policy=p_auto)
    assert d4 is not None
    assert d4.risk_level == "high"

    p_turbo = HitlPolicy(permission_mode="turbo")
    d5 = evaluate_hitl_approval("start_background_job", {"command": "rm -rf /tmp/dangerous"}, policy=p_turbo)
    assert d5 is None

    # 校验后台长训练调度收拢到 Coder 与 Debugger，Coordinator 仅保留只读状态查询，Plan 模式屏蔽启动/取消
    team = build_research_team()
    coord_tools = {getattr(t, "name", ""): t for t in team.coordinator.tools}
    coder_tools = {getattr(t, "name", ""): t for t in team.coder.tools}
    dbg_tools = {getattr(t, "name", ""): t for t in team.debugger.tools}
    assert "get_background_job_status" in coord_tools
    assert "start_background_job" not in coord_tools
    assert "cancel_background_job" not in coord_tools
    for name in ("start_background_job", "get_background_job_status", "cancel_background_job"):
        assert name in coder_tools, f"Coder 缺少工具 {name}"
        assert name in dbg_tools, f"Debugger 缺少工具 {name}"
        assert name.isascii()
        assert getattr(coder_tools[name], "strict_json_schema", False) is False

    plan_tools = {getattr(t, "name", "") for t in filter_agent_tools(team.coder.tools, execution_mode="plan")}
    assert "start_background_job" not in plan_tools
    assert "cancel_background_job" not in plan_tools
    assert "get_background_job_status" in plan_tools


def test_end_to_end_turn_ends_then_script_finishes_auto_wakes_and_streams_sse(tmp_path: Path) -> None:
    """端到端真实 SSE 测试：首轮回答先结束 -> 后台脚本跑完 -> 常驻 SSE 实时推流自动唤醒续答并无损落库。"""
    before_real = _snapshot_real_data()
    ws_dir = tmp_path / "project_ws"
    (ws_dir / "code").mkdir(parents=True, exist_ok=True)
    train_script = ws_dir / "code" / "train_demo.py"
    train_script.write_text(
        "\n".join(
            [
                "import json, time",
                "from pathlib import Path",
                "print('Epoch 1/10 val_loss=0.18000', flush=True)",
                "time.sleep(0.55)",
                "print('Epoch 10/10 val_loss=0.00314', flush=True)",
                "out = Path('results')",
                "out.mkdir(parents=True, exist_ok=True)",
                "(out / 'train_metrics.json').write_text(",
                "    json.dumps({'val_loss': 0.00314, 'epoch': 10}), encoding='utf-8'",
                ")",
            ]
        ),
        encoding="utf-8",
    )

    ws = _build_isolated_settings(tmp_path, ws_root=ws_dir)
    launched_ids: list[str] = []
    wakeup_prompts: list[str] = []

    async def fake_bg_runner(
        message: str,
        mode: Literal["chat", "solve"],
        run_state: RunState,
        history: list[Any],
        approval_handler: ApprovalHandler,
    ) -> AsyncIterator[StreamEvent]:
        if "【系统后台任务完成自动唤醒通知】" not in message:
            # 第一轮：发起后台训练脚本后立即结束本轮回答
            mgr = get_default_job_manager()
            rec = mgr.start_job(
                f'"{sys.executable}" -u code/train_demo.py',
                label="Duffing PINN 后台训练",
                cwd=ws_dir,
                expected_outputs=["results/train_metrics.json"],
                on_complete_instruction="读取 results/train_metrics.json 并汇总最终 val_loss",
                auto_resume=True,
                timeout_seconds=60,
            )
            launched_ids.append(rec.job_id)
            reply = f"训练脚本已在后台启动（job_id={rec.job_id}），当前回答先结束，完成后将自动读取结果继续汇报。"
            yield StreamEvent(event_type="text_delta", agent_name="Coordinator", stage="启动后台任务", content=reply)
            yield StreamEvent(
                event_type="done",
                agent_name="Coordinator",
                stage="完成",
                content=reply,
                metadata={"input_list": [{"role": "user", "content": message}, {"role": "assistant", "content": reply}]},
            )
            return

        # 第二轮：由后台任务完成自动触发的续答轮
        wakeup_prompts.append(message)
        metrics_path = ws_dir / "results" / "train_metrics.json"
        data = json.loads(metrics_path.read_text(encoding="utf-8"))
        auto_reply = f"后台训练已完成并自动读取结果：最终 val_loss={data['val_loss']}，总轮次 {data['epoch']}。"
        yield StreamEvent(event_type="text_delta", agent_name="Coordinator", stage="自动分析结果", content=auto_reply)
        yield StreamEvent(
            event_type="done",
            agent_name="Coordinator",
            stage="完成",
            content=auto_reply,
            metadata={
                "input_list": list(history)
                + [{"role": "user", "content": message}, {"role": "assistant", "content": auto_reply}]
            },
        )

    app = create_app(web_settings=ws, custom_runner=fake_bg_runner)

    async def _run_e2e() -> None:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]

        config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
        server = uvicorn.Server(config)
        server_task = asyncio.create_task(server.serve())
        try:
            for _ in range(60):
                if server.started:
                    break
                await asyncio.sleep(0.05)

            async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}", trust_env=False, timeout=20.0) as client:
                chat_id = (await client.post("/api/chats", json={"title": "后台训练自动续答", "mode": "chat"})).json()["chat"]["chat_id"]

                sse_events: list[dict[str, Any]] = []
                snapshot_ready = asyncio.Event()
                auto_done_ready = asyncio.Event()

                async def _listen_chat_events() -> None:
                    async with client.stream("GET", f"/api/chats/{chat_id}/events") as resp:
                        assert resp.status_code == 200
                        async for line in resp.aiter_lines():
                            if not line.startswith("data: "):
                                continue
                            ev = json.loads(line[6:])
                            sse_events.append(ev)
                            if ev.get("event_type") == "jobs_snapshot":
                                snapshot_ready.set()
                            if ev.get("event_type") == "done" and ev.get("metadata", {}).get("autonomous_wakeup"):
                                auto_done_ready.set()
                                break

                sse_task = asyncio.create_task(_listen_chat_events())
                await asyncio.wait_for(snapshot_ready.wait(), timeout=5.0)

                # 首轮对话结束时后台任务仍在跑
                turn1_events: list[dict[str, Any]] = []
                async with client.stream(
                    "POST",
                    f"/api/chats/{chat_id}/stream",
                    json={"message": "请后台运行 code/train_demo.py 并等结果出来告诉我", "mode": "chat"},
                ) as resp:
                    assert resp.status_code == 200
                    async for line in resp.aiter_lines():
                        if line.startswith("data: "):
                            turn1_events.append(json.loads(line[6:]))

                assert turn1_events[-1]["event_type"] == "done"
                assert "当前回答先结束" in turn1_events[-1]["content"]
                assert len(launched_ids) == 1

                # 等待后台脚本结束并通过常驻 SSE 推送自动唤醒续答完成
                await asyncio.wait_for(auto_done_ready.wait(), timeout=12.0)
                await asyncio.wait_for(sse_task, timeout=5.0)

                ev_types = [e["event_type"] for e in sse_events]
                assert "jobs_snapshot" in ev_types
                assert "background_job_update" in ev_types
                assert "auto_resume_started" in ev_types, f"未收到 auto_resume_started，实际事件：{ev_types}"
                assert "text_delta" in ev_types
                assert ev_types[-1] == "done"
                assert "val_loss=0.00314" in sse_events[-1]["content"]

                assert len(wakeup_prompts) == 1
                assert "Epoch 10/10 val_loss=0.00314" in wakeup_prompts[0]
                assert "results/train_metrics.json" in wakeup_prompts[0]

                # 校验会话持久化与 REST 任务查询接口
                reloaded = (await client.get(f"/api/chats/{chat_id}")).json()["chat"]
                stored_types = [it["event_type"] for it in reloaded["items"]]
                assert "user_message" in stored_types
                assert "background_job_wakeup" in stored_types
                asst_msgs = [it["payload"] for it in reloaded["items"] if it["event_type"] == "assistant_message"]
                assert len(asst_msgs) == 2
                assert asst_msgs[1].get("autonomous_wakeup") is True
                assert "val_loss=0.00314" in asst_msgs[1]["content"]

                jobs_resp = (await client.get("/api/jobs", params={"chat_id": chat_id})).json()
                assert jobs_resp["running_count"] == 0
                assert len(jobs_resp["jobs"]) == 1
                job_id = launched_ids[0]
                detail = (await client.get(f"/api/jobs/{job_id}")).json()["job"]
                assert detail["status"] == "completed"
                assert "Epoch 10/10 val_loss=0.00314" in detail["log_tail"]
                assert detail["outputs"]["expected_outputs"][0]["exists"] is True
        finally:
            server.should_exit = True
            await server_task
            set_default_job_manager(None)

    asyncio.run(_run_e2e())
    assert _snapshot_real_data() == before_real, "测试意外修改了真实 data/ 数据库！"


def test_auto_resume_depth_circuit_breaker_prevents_infinite_crash_loop(tmp_path: Path) -> None:
    """连续自动唤醒达到上限（max_auto_resume_depth）时必须熔断，不再自动续跑并落库提示。"""
    before_real = _snapshot_real_data()
    ws_dir = tmp_path / "ws_breaker"
    ws = _build_isolated_settings(tmp_path, ws_root=ws_dir)
    wakeup_calls = 0

    async def fail_if_called(
        message: str,
        mode: Literal["chat", "solve"],
        run_state: RunState,
        history: list[Any],
        approval_handler: ApprovalHandler,
    ) -> AsyncIterator[StreamEvent]:
        nonlocal wakeup_calls
        wakeup_calls += 1
        yield StreamEvent(event_type="done", agent_name="Coordinator", stage="完成", content="should not run")

    app = create_app(web_settings=ws, custom_runner=fail_if_called)
    try:
        with TestClient(app) as client:
            me = client.get("/api/auth/me").json()["user"]
            chat = client.post("/api/chats", json={"title": "熔断保护测试", "mode": "chat"}).json()["chat"]
            chat_id = chat["chat_id"]
            user_id = me["user_id"]

            mgr: BackgroundJobManager = app.state.job_manager
            rec = mgr.start_job(
                f'"{sys.executable}" -u -c "import sys; print(\'CUDA OOM boom\', flush=True); sys.exit(1)"',
                label="崩溃熔断验证任务",
                cwd=ws_dir,
                chat_id=chat_id,
                user_id=user_id,
                auto_resume=True,
                auto_resume_depth=3,
                max_auto_resume_depth=3,
                timeout_seconds=30,
            )
            finished = _wait_job_done(mgr, rec.job_id, timeout=10.0)
            assert finished is not None
            assert finished.status == "failed"

            # 等待回调在事件循环中完成落盘
            deadline = time.monotonic() + 5.0
            notices: list[dict[str, Any]] = []
            while time.monotonic() < deadline:
                reloaded = client.get(f"/api/chats/{chat_id}").json()["chat"]
                notices = [
                    it["payload"]
                    for it in reloaded["items"]
                    if it["event_type"] == "background_job_notice"
                ]
                if notices:
                    break
                time.sleep(0.1)

            assert wakeup_calls == 0, "达到 max_auto_resume_depth 后不应再次自动唤醒 Agent！"
            assert len(notices) == 1
            assert notices[0]["metadata"]["auto_resume_capped"] is True
    finally:
        set_default_job_manager(None)

    assert _snapshot_real_data() == before_real
