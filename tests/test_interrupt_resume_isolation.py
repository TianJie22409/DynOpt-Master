"""打断后喊「继续」串台与跨工作区泄漏的测试先行（Test-First）零 Token 自动化测试套件。

严格在隔离 tmp_path 下运行，绝不接触真实 data/*.sqlite。
覆盖 5 类真实线上复现场景：
1. 首轮回答被打断后喊「继续」，必须保留首轮用户任务与中断前进展（不退回空历史乱猜工作区其他对话文件）；
2. 多轮对话中后续轮次被打断后喊「继续」，必须保留被打断的新指令（不回滚到更早一轮的旧目标）；
3. 进程异常崩溃/服务重启导致 chat_items 有记录但 history_json 滞后时，喊「继续」自动从本会话 chat_items 无损自愈且绝不串读其他会话；
4. 取消/中断后立刻发「继续」存在并发清理屏障，绝不抢读未刷盘的旧历史；
5. 每个会话严格绑定自身所属 workspace_id 执行，即使全局激活工作区已切换到其他项目也不串目录。
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, AsyncIterator, Literal

from fastapi.testclient import TestClient

from app.config import WebSettings
from app.main import create_app
from dynopt.context import RunState
from dynopt.runner import ApprovalHandler, StreamEvent
from dynopt.tools.workspace import get_active_workspace_root


def _make_isolated_app(tmp_path: Path):
    ws_default = tmp_path / "default_ws"
    ws_default.mkdir(parents=True, exist_ok=True)
    web_settings = WebSettings(
        app_db_path=tmp_path / "data" / "app.sqlite",
        runs_dir=tmp_path / "runs",
        data_dir=tmp_path / "data",
        papers_upload_dir=tmp_path / "data" / "papers",
        uploads_dir=tmp_path / "data" / "uploads",
        browser_shots_dir=tmp_path / "data" / "browser_shots",
        default_workspace_root=ws_default,
        static_dir=Path(__file__).resolve().parents[1] / "static",
        session_secret="test-secret-interrupt-resume",
        require_auth=False,
    )
    app = create_app(web_settings=web_settings, enable_mcp=False)
    return app


def _read_sse_events(resp) -> list[dict[str, Any]]:
    import json

    out: list[dict[str, Any]] = []
    for raw_line in resp.iter_lines():
        line = raw_line.decode("utf-8") if isinstance(raw_line, bytes) else str(raw_line)
        if line.startswith("data: "):
            try:
                out.append(json.loads(line[6:]))
            except Exception:
                pass
    return out


def test_first_turn_cancelled_then_continue_preserves_original_prompt(tmp_path: Path) -> None:
    """场景 1：首轮回答中途被 cancelled 打断，再喊「继续」时必须携带首轮问题与半截进展，绝不传空历史。"""
    app = _make_isolated_app(tmp_path)
    captured_calls: list[dict[str, Any]] = []

    async def fake_runner(
        message: str,
        mode: Literal["chat", "solve"],
        run_state: RunState,
        history: list[Any],
        approval_handler: ApprovalHandler,
    ) -> AsyncIterator[StreamEvent]:
        captured_calls.append({"message": message, "history": list(history)})
        if len(captured_calls) == 1:
            yield StreamEvent(
                event_type="tool_call",
                agent_name="Coordinator",
                stage="执行",
                content="edit_workspace_file",
                metadata={"arguments": '{"rel_path": "code/topic_b_solver.py"}'},
            )
            yield StreamEvent(
                event_type="tool_result",
                agent_name="Coordinator",
                stage="执行",
                content='{"status": "ok", "rel_path": "code/topic_b_solver.py"}',
            )
            yield StreamEvent(
                event_type="text_delta",
                agent_name="Coordinator",
                stage="生成回复",
                content="正在推进课题 B 的 J2 轨道控制脚本 code/topic_b_solver.py",
            )
            yield StreamEvent(
                event_type="cancelled",
                agent_name="Coordinator",
                stage="已取消",
                content="任务已由用户打断取消。",
                metadata={"partial_content": "正在推进课题 B 的 J2 轨道控制脚本 code/topic_b_solver.py"},
            )
            return

        yield StreamEvent(
            event_type="text_delta",
            agent_name="Coordinator",
            stage="生成回复",
            content="已接着课题 B 继续完成。",
        )
        yield StreamEvent(
            event_type="done",
            agent_name="Coordinator",
            stage="完成",
            content="已接着课题 B 继续完成。",
            metadata={
                "input_list": list(history)
                + [
                    {"role": "user", "content": message},
                    {"role": "assistant", "content": "已接着课题 B 继续完成。"},
                ]
            },
        )

    app.state.custom_runner = fake_runner

    with TestClient(app) as client:
        c_resp = client.post("/api/chats", json={"title": "新科研会话", "mode": "chat"})
        assert c_resp.status_code == 200
        chat_id = c_resp.json()["chat"]["chat_id"]

        # Turn 1：发送课题 B 请求并在中途被打断
        r1 = client.post(
            f"/api/chats/{chat_id}/stream",
            json={"message": "请帮我编写课题 B 的 J2 轨道分段控制脚本"},
        )
        assert r1.status_code == 200
        evs1 = _read_sse_events(r1)
        assert any(e.get("event_type") == "cancelled" for e in evs1)

        # Turn 2：用户喊「继续」
        r2 = client.post(f"/api/chats/{chat_id}/stream", json={"message": "继续"})
        assert r2.status_code == 200
        _read_sse_events(r2)

    assert len(captured_calls) == 2
    hist_for_continue = captured_calls[1]["history"]
    assert len(hist_for_continue) >= 2, f"首轮打断后 history 为空，导致模型看不到原任务: {hist_for_continue}"
    joined = "\n".join(str(x) for x in hist_for_continue)
    assert "课题 B 的 J2 轨道分段控制脚本" in joined
    assert "topic_b_solver.py" in joined


def test_mid_conversation_cancelled_turn_not_dropped_on_continue(tmp_path: Path) -> None:
    """场景 2（真实线上复现）：第 1 轮做 Automatica，第 2 轮「改投 IEEE TAC」被打断，第 3 轮「继续」不能退回 Automatica。"""
    app = _make_isolated_app(tmp_path)
    captured_calls: list[dict[str, Any]] = []

    async def fake_runner(
        message: str,
        mode: Literal["chat", "solve"],
        run_state: RunState,
        history: list[Any],
        approval_handler: ApprovalHandler,
    ) -> AsyncIterator[StreamEvent]:
        captured_calls.append({"message": message, "history": list(history)})
        turn_idx = len(captured_calls)
        if turn_idx == 1:
            ans = "已按 Automatica Elsevier 单栏模板完成初稿。"
            yield StreamEvent(event_type="text_delta", agent_name="PaperWriter", stage="写作", content=ans)
            yield StreamEvent(
                event_type="done",
                agent_name="PaperWriter",
                stage="完成",
                content=ans,
                metadata={
                    "input_list": [
                        {"role": "user", "content": message},
                        {"role": "assistant", "content": ans},
                    ]
                },
            )
            return
        if turn_idx == 2:
            yield StreamEvent(
                event_type="text_delta",
                agent_name="PaperWriter",
                stage="写作",
                content="已切到 IEEEtran 双栏模板，正在处理 8 处 overfull hbox。",
            )
            yield StreamEvent(
                event_type="cancelled",
                agent_name="PaperWriter",
                stage="已取消",
                content="任务已由用户点击 Cancel 打断取消。",
            )
            return

        yield StreamEvent(event_type="text_delta", agent_name="PaperWriter", stage="写作", content="继续处理 IEEE TAC。")
        yield StreamEvent(
            event_type="done",
            agent_name="PaperWriter",
            stage="完成",
            content="继续处理 IEEE TAC。",
            metadata={"input_list": list(history) + [{"role": "user", "content": message}, {"role": "assistant", "content": "继续处理 IEEE TAC。"}]},
        )

    app.state.custom_runner = fake_runner

    with TestClient(app) as client:
        chat_id = client.post("/api/chats", json={"title": "论文投稿", "mode": "chat"}).json()["chat"]["chat_id"]
        _read_sse_events(client.post(f"/api/chats/{chat_id}/stream", json={"message": "用 Automatica 模板写稿"}))
        _read_sse_events(client.post(f"/api/chats/{chat_id}/stream", json={"message": "改投 IEEE TAC，换双栏模板，控制 12 页以内"}))
        _read_sse_events(client.post(f"/api/chats/{chat_id}/stream", json={"message": "继续"}))

    assert len(captured_calls) == 3
    hist_t3 = captured_calls[2]["history"]
    joined = "\n".join(str(x) for x in hist_t3)
    assert "改投 IEEE TAC" in joined, f"被打断的第 2 轮新指令丢失，模型将错误退回 Automatica: {joined}"
    assert "IEEEtran 双栏模板" in joined


def test_hard_crash_uncommitted_items_recovered_strictly_from_own_chat(tmp_path: Path) -> None:
    """场景 3（真实线上复现）：进程硬崩溃导致 history_json 为空而 chat_items 有记录时，从本会话自愈且绝不串读其他会话。"""
    app = _make_isolated_app(tmp_path)
    captured_calls: list[dict[str, Any]] = []

    async def fake_runner(
        message: str,
        mode: Literal["chat", "solve"],
        run_state: RunState,
        history: list[Any],
        approval_handler: ApprovalHandler,
    ) -> AsyncIterator[StreamEvent]:
        captured_calls.append({"message": message, "history": list(history)})
        yield StreamEvent(event_type="text_delta", agent_name="Coordinator", stage="恢复", content="已恢复本会话 P0-1。")
        yield StreamEvent(
            event_type="done",
            agent_name="Coordinator",
            stage="完成",
            content="已恢复本会话 P0-1。",
            metadata={"input_list": list(history) + [{"role": "user", "content": message}, {"role": "assistant", "content": "已恢复本会话 P0-1。"}]},
        )

    app.state.custom_runner = fake_runner

    with TestClient(app) as client:
        # 会话 A（无关对话）
        chat_a = client.post("/api/chats", json={"title": "无关对话 A", "mode": "chat"}).json()["chat"]["chat_id"]
        db = app.state.db
        db.append_item(chat_a, role="user", event_type="user_message", payload={"content": "这是无关对话 A 的秘密内容 XYZ_OTHER_CHAT"})
        db.append_item(chat_a, role="assistant", event_type="assistant_message", payload={"content": "无关文件 other_secret.pdf"})

        # 会话 B：模拟首轮执行到第 81 步时服务端硬重启（chat_items 已有记录，但 chats.history_json 仍为 []）
        chat_b = client.post("/api/chats", json={"title": "IOPDQN 修订", "mode": "chat"}).json()["chat"]["chat_id"]
        db.append_item(
            chat_b,
            role="user",
            event_type="user_message",
            payload={"content": "请按 results/reviews/IOPDQN_checklist.md 完成 P0-1 最小燃料参照解"},
        )
        db.append_item(
            chat_b,
            role="system",
            event_type="tool_call",
            payload={
                "event_type": "tool_call",
                "agent_name": "Coordinator",
                "content": "read_workspace_file",
                "metadata": {"arguments": '{"rel_path": "results/reviews/IOPDQN_checklist.md"}'},
            },
        )
        db.append_item(
            chat_b,
            role="system",
            event_type="tool_result",
            payload={
                "event_type": "tool_result",
                "agent_name": "Coordinator",
                "content": '{"status": "ok", "rel_path": "results/reviews/IOPDQN_checklist.md"}',
                "metadata": {},
            },
        )

        # 用户在会话 B 喊「继续」
        r = client.post(f"/api/chats/{chat_b}/stream", json={"message": "继续"})
        assert r.status_code == 200
        _read_sse_events(r)

    assert len(captured_calls) == 1
    hist = captured_calls[0]["history"]
    joined = "\n".join(str(x) for x in hist)
    assert "P0-1 最小燃料参照解" in joined, f"未能从本会话 chat_items 自愈恢复崩溃前任务: {hist}"
    assert "IOPDQN_checklist.md" in joined
    assert "XYZ_OTHER_CHAT" not in joined
    assert "other_secret.pdf" not in joined


def test_errored_turn_still_preserves_user_prompt_for_continue(tmp_path: Path) -> None:
    """场景 4：某轮中途抛出异常（errored）后用户喊「继续」，必须保留该轮用户请求与出错前进展。"""
    app = _make_isolated_app(tmp_path)
    captured_calls: list[dict[str, Any]] = []

    async def fake_runner(
        message: str,
        mode: Literal["chat", "solve"],
        run_state: RunState,
        history: list[Any],
        approval_handler: ApprovalHandler,
    ) -> AsyncIterator[StreamEvent]:
        captured_calls.append({"message": message, "history": list(history)})
        if len(captured_calls) == 1:
            yield StreamEvent(
                event_type="text_delta",
                agent_name="Coder",
                stage="编码",
                content="已克隆 MP-DQN 骨架到 code/mpdqn_orbit/",
            )
            yield StreamEvent(
                event_type="error",
                agent_name="Coder",
                stage="编码",
                content="APITimeoutError: upstream timed out",
            )
            yield StreamEvent(
                event_type="done",
                agent_name="Coder",
                stage="错误结束",
                content="",
                metadata={"had_error": True},
            )
            return

        yield StreamEvent(event_type="text_delta", agent_name="Coder", stage="编码", content="已继续完成 MP-DQN 改参。")
        yield StreamEvent(
            event_type="done",
            agent_name="Coder",
            stage="完成",
            content="已继续完成 MP-DQN 改参。",
            metadata={"input_list": list(history) + [{"role": "user", "content": message}, {"role": "assistant", "content": "已继续完成 MP-DQN 改参。"}]},
        )

    app.state.custom_runner = fake_runner

    with TestClient(app) as client:
        chat_id = client.post("/api/chats", json={"title": "MP-DQN 编码", "mode": "chat"}).json()["chat"]["chat_id"]
        _read_sse_events(client.post(f"/api/chats/{chat_id}/stream", json={"message": "基于 mp_dqn_official 改写轨道脉冲控制代码"}))
        _read_sse_events(client.post(f"/api/chats/{chat_id}/stream", json={"message": "继续"}))

    assert len(captured_calls) == 2
    joined = "\n".join(str(x) for x in captured_calls[1]["history"])
    assert "基于 mp_dqn_official 改写轨道脉冲控制代码" in joined
    assert "code/mpdqn_orbit/" in joined


def test_chat_executes_in_its_own_bound_workspace_not_global_active_workspace(tmp_path: Path, monkeypatch) -> None:
    """场景 5（跨工作区串文件根因）：会话 A 绑定项目 A，全局切换到项目 B 后再回到会话 A 发消息，必须仍绑定项目 A 目录。"""
    app = _make_isolated_app(tmp_path)
    ws_a_dir = tmp_path / "project_alpha"
    ws_b_dir = tmp_path / "project_beta"
    ws_a_dir.mkdir(parents=True, exist_ok=True)
    ws_b_dir.mkdir(parents=True, exist_ok=True)
    (ws_a_dir / "alpha_only.txt").write_text("ALPHA", encoding="utf-8")
    (ws_b_dir / "beta_only.txt").write_text("BETA", encoding="utf-8")

    observed_ws_roots: list[Path] = []

    async def fake_stream_agent_turn(agent, run_input, *, run_state, **kwargs):
        observed_ws_roots.append(get_active_workspace_root().resolve())
        yield StreamEvent(event_type="text_delta", agent_name="Coordinator", stage="完成", content="ok")
        yield StreamEvent(
            event_type="done",
            agent_name="Coordinator",
            stage="完成",
            content="ok",
            metadata={"input_list": [{"role": "user", "content": "继续"}, {"role": "assistant", "content": "ok"}]},
        )

    import app.routers.chats as chats_mod

    monkeypatch.setattr(chats_mod, "stream_agent_turn", fake_stream_agent_turn)
    monkeypatch.setattr(app.state, "build_team_with_model", lambda *a, **kw: type("FakeTeam", (), {
        "resolve_starting_agent": lambda self, *x, **y: type("FakeAgent", (), {"name": "Coordinator"})()
    })())

    with TestClient(app) as client:
        # 挂载项目 A 与项目 B
        r_a = client.post("/api/workspace/attach", json={"root_path": str(ws_a_dir), "name": "Alpha"})
        assert r_a.status_code == 200
        ws_a_id = r_a.json()["workspace"]["workspace_id"]

        # 在项目 A 下创建会话 A
        chat_a = client.post("/api/chats", json={"title": "Alpha 会话", "mode": "chat", "workspace_id": ws_a_id}).json()["chat"]["chat_id"]

        # 挂载并把全局活动项目切换为项目 B（模拟用户在另一个会话切去做了项目 B）
        r_b = client.post("/api/workspace/attach", json={"root_path": str(ws_b_dir), "name": "Beta"})
        assert r_b.status_code == 200
        assert r_b.json()["workspace"]["root_path"] == str(ws_b_dir.resolve())

        # 回到会话 A 喊「继续」，必须严格在 ws_a_dir 下执行，绝不能串到 ws_b_dir！
        r_run = client.post(f"/api/chats/{chat_a}/stream", json={"message": "继续"})
        assert r_run.status_code == 200
        _read_sse_events(r_run)

    assert len(observed_ws_roots) == 1
    assert observed_ws_roots[0] == ws_a_dir.resolve(), (
        f"跨工作区串台：会话 A 绑定 {ws_a_dir.resolve()}，但实际运行在 {observed_ws_roots[0]}！"
    )


def test_reconcile_is_idempotent_for_completed_and_compacted_histories() -> None:
    """场景 6：正常已完成对话与已压缩历史零重复，且连续两次「继续」中第二次被打断仍可精准恢复。"""
    from app.routers.chats import reconcile_chat_history_from_items

    # 6a. 正常已完成多轮对话 -> 原样返回，不重复追加
    normal_hist = [
        {"role": "user", "content": "问题一"},
        {"role": "assistant", "content": "回答一"},
        {"role": "user", "content": "继续"},
        {"role": "assistant", "content": "回答二"},
    ]
    normal_items = [
        {"seq": 1, "event_type": "user_message", "payload": {"content": "问题一"}},
        {"seq": 2, "event_type": "assistant_message", "payload": {"content": "回答一"}},
        {"seq": 3, "event_type": "user_message", "payload": {"content": "继续"}},
        {"seq": 4, "event_type": "assistant_message", "payload": {"content": "回答二"}},
    ]
    assert reconcile_chat_history_from_items(normal_hist, normal_items) == normal_hist

    # 6b. 已压缩历史且最后轮次已完成 -> 原样返回，不重复追加
    compacted_hist = [
        {"role": "user", "content": "[历史科研对话安全压缩摘要]\n前 5 轮已完成。"},
        {"role": "assistant", "content": "明白，继续。"},
    ]
    assert reconcile_chat_history_from_items(compacted_hist, normal_items) == compacted_hist

    # 6c. 连续两次「继续」，第二次被打断未入 history -> 精准补回第二次打断进展
    items_with_second_cancel = normal_items + [
        {"seq": 5, "event_type": "user_message", "payload": {"content": "继续"}},
        {
            "seq": 6,
            "event_type": "tool_call",
            "payload": {"content": "compile_latex_pdf", "metadata": {"arguments": '{"project_dir": "manuscript/tac"}'}},
        },
        {"seq": 7, "event_type": "cancelled", "payload": {"content": "任务已由用户打断取消。"}},
    ]
    healed = reconcile_chat_history_from_items(normal_hist, items_with_second_cancel)
    assert len(healed) == len(normal_hist) + 2
    assert "manuscript/tac" in str(healed[-1])


def test_cancel_cleanup_barrier_prevents_stale_history_read(tmp_path: Path) -> None:
    """场景 7：用户点 Cancel 后立刻发「继续」，新请求必须等待旧任务清理屏障落盘后再读历史。"""
    app = _make_isolated_app(tmp_path)
    captured_calls: list[dict[str, Any]] = []

    async def fake_runner(
        message: str,
        mode: Literal["chat", "solve"],
        run_state: RunState,
        history: list[Any],
        approval_handler: ApprovalHandler,
    ) -> AsyncIterator[StreamEvent]:
        captured_calls.append({"message": message, "history": list(history)})
        yield StreamEvent(event_type="text_delta", agent_name="Coordinator", stage="完成", content="收到，接着干。")
        yield StreamEvent(
            event_type="done",
            agent_name="Coordinator",
            stage="完成",
            content="收到，接着干。",
            metadata={"input_list": list(history) + [{"role": "user", "content": message}, {"role": "assistant", "content": "收到，接着干。"}]},
        )

    app.state.custom_runner = fake_runner

    with TestClient(app) as client:
        me = client.get("/api/auth/me").json()["user"]
        chat_id = client.post("/api/chats", json={"title": "竞态屏障测试", "mode": "chat"}).json()["chat"]["chat_id"]
        db = app.state.db

        # 模拟一个尚未结束清理的旧任务：当被新请求 cancel_event 触发后，80ms 内写入中断历史并释放 cleanup_done
        async def _seed_pending_old_run() -> None:
            old_cancel = asyncio.Event()
            old_cleanup = asyncio.Event()

            async def _old_worker() -> None:
                try:
                    await old_cancel.wait()
                except asyncio.CancelledError:
                    pass
                await asyncio.sleep(0.08)
                db.update_chat_state(
                    chat_id,
                    history=[
                        {"role": "user", "content": "刚刚在旧任务中刚发出的课题 X 指令"},
                        {"role": "assistant", "content": "[本对话上一轮在执行中途被打断] 课题 X 已做到一半"},
                    ],
                )
                old_cleanup.set()

            old_task = asyncio.create_task(_old_worker())
            app.state.active_runs[chat_id] = {
                "user_id": me["user_id"],
                "cancel_event": old_cancel,
                "task": old_task,
                "cleanup_done": old_cleanup,
            }

        # 利用 TestClient 内部 portal 在应用事件循环中挂载旧任务
        assert client.portal is not None
        client.portal.call(_seed_pending_old_run)

        r = client.post(f"/api/chats/{chat_id}/stream", json={"message": "继续"})
        assert r.status_code == 200
        _read_sse_events(r)

    assert len(captured_calls) == 1
    joined = "\n".join(str(x) for x in captured_calls[0]["history"])
    assert "课题 X 指令" in joined, f"未等待旧任务清理屏障导致抢读空历史: {captured_calls[0]['history']}"

