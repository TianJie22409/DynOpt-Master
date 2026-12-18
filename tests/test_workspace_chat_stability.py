"""会话归属项目目录防漂移与项目列表稳定排序的 Test-First 零 Token 自动化测试套件。

严格运行于 pytest tmp_path，绝不触碰或污染真实 data/app.sqlite。
覆盖核心回归场景：
1. 切换激活项目目录时，项目列表顺序保持稳定不跳动（置顶项始终排最前按置顶时间倒序，非置顶项按创建时间固定顺序）；
2. 已有消息记录的旧对话严格锁死原目录：
   - 切换激活目录、新开其他对话、或尝试 PUT /api/chats/{id}/workspace 改归属均被拒绝（409），绝不漂移；
   - POST /api/chats/{id}/stream 即使携带其他 workspace_id 或全局激活目录已切走，也严格在原目录执行落盘；
   - 即使原工作区从侧边栏移除挂载（detach），旧对话仍保留 locked workspace_root 并在原目录执行，重新挂载时自动恢复归属；
3. 空白新对话与目标目录保持一致：
   - 未发消息前允许通过 PUT /api/chats/{id}/workspace 跟随切换到新目录；
   - 未发消息前直接发送首轮请求并携带目标 workspace_id 时，数据库归属与实际执行目录原子对齐一致，首轮发送后立即锁定。
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from app.config import WebSettings
from app.main import create_app
from dynopt.runner import StreamEvent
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
        session_secret="test-secret-ws-chat-stability",
        require_auth=False,
    )
    return create_app(web_settings=web_settings, enable_mcp=False)


def _read_sse_events(resp) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for raw_line in resp.iter_lines():
        line = raw_line.decode("utf-8") if isinstance(raw_line, bytes) else str(raw_line)
        if line.startswith("data: "):
            try:
                out.append(json.loads(line[6:]))
            except Exception:
                pass
    return out


def _patch_fake_kernel(app, monkeypatch, observed_roots: list[Path]) -> None:
    import app.routers.chats as chats_mod

    async def fake_stream_agent_turn(agent, run_input, *, run_state, **kwargs):
        observed_roots.append(get_active_workspace_root().resolve())
        yield StreamEvent(event_type="text_delta", agent_name="Coordinator", stage="完成", content="ok")
        yield StreamEvent(
            event_type="done",
            agent_name="Coordinator",
            stage="完成",
            content="ok",
            metadata={
                "input_list": [
                    {"role": "user", "content": "msg"},
                    {"role": "assistant", "content": "ok"},
                ]
            },
        )

    monkeypatch.setattr(chats_mod, "stream_agent_turn", fake_stream_agent_turn)
    monkeypatch.setattr(
        app.state,
        "build_team_with_model",
        lambda *a, **kw: type(
            "FakeTeam",
            (),
            {"resolve_starting_agent": lambda self, *x, **y: type("FakeAgent", (), {"name": "Coordinator"})()},
        )(),
    )


def test_workspace_list_order_stays_stable_when_switching_active_workspace(tmp_path: Path) -> None:
    """Bug 2 复现：切换不同激活项目目录时，左侧项目目录列表顺序绝不能上下跳动（置顶项除外）。"""
    app = _make_isolated_app(tmp_path)
    dir_a = tmp_path / "proj_a"
    dir_b = tmp_path / "proj_b"
    dir_c = tmp_path / "proj_c"
    for d in (dir_a, dir_b, dir_c):
        d.mkdir(parents=True, exist_ok=True)

    with TestClient(app) as client:
        w0 = client.get("/api/workspace/list").json()["active"]["workspace_id"]
        time.sleep(0.005)
        wa = client.post("/api/workspace/attach", json={"root_path": str(dir_a), "name": "A"}).json()["workspace"]["workspace_id"]
        time.sleep(0.005)
        wb = client.post("/api/workspace/attach", json={"root_path": str(dir_b), "name": "B"}).json()["workspace"]["workspace_id"]
        time.sleep(0.005)
        wc = client.post("/api/workspace/attach", json={"root_path": str(dir_c), "name": "C"}).json()["workspace"]["workspace_id"]

        # 初始顺序应严格按创建时间固定：[w0, wa, wb, wc]，不能因为 wc 是 active 就跳到最前
        order_init = [w["workspace_id"] for w in client.get("/api/workspace/list").json()["workspaces"]]
        assert order_init == [w0, wa, wb, wc], f"初始项目顺序因 is_active 跳动: {order_init}"

        # 依次切换激活项到 wa、wb、w0、wc，列表顺序必须纹丝不动
        for target_ws in (wa, wb, w0, wc):
            r_act = client.post(f"/api/workspace/{target_ws}/activate")
            assert r_act.status_code == 200
            listing = client.get("/api/workspace/list").json()
            assert listing["active"]["workspace_id"] == target_ws
            order_now = [w["workspace_id"] for w in listing["workspaces"]]
            assert order_now == [w0, wa, wb, wc], f"切换至 {target_ws} 后项目列表跳动: {order_now}"

        # 置顶 wb 后，wb 移到最前，其余保持原顺序 [wb, w0, wa, wc]；再切换激活项依然不跳动
        assert client.put(f"/api/workspace/{wb}/pin", json={"pinned": True}).status_code == 200
        expected_pinned = [wb, w0, wa, wc]
        for target_ws in (wc, wa, w0, wb):
            assert client.post(f"/api/workspace/{target_ws}/activate").status_code == 200
            order_now = [w["workspace_id"] for w in client.get("/api/workspace/list").json()["workspaces"]]
            assert order_now == expected_pinned, f"置顶后切换至 {target_ws} 时项目列表跳动: {order_now}"


def test_existing_chat_with_messages_is_strictly_locked_to_original_workspace(tmp_path: Path, monkeypatch) -> None:
    """Bug 1 复现：已有消息的旧对话「小A」必须锁死原目录 A，切换目录/新开对话/调改归属 API 均不得漂移。"""
    app = _make_isolated_app(tmp_path)
    dir_a = tmp_path / "proj_alpha"
    dir_b = tmp_path / "proj_beta"
    dir_a.mkdir()
    dir_b.mkdir()
    observed_roots: list[Path] = []
    _patch_fake_kernel(app, monkeypatch, observed_roots)

    with TestClient(app) as client:
        wa = client.post("/api/workspace/attach", json={"root_path": str(dir_a), "name": "Alpha"}).json()["workspace"]["workspace_id"]
        wb = client.post("/api/workspace/attach", json={"root_path": str(dir_b), "name": "Beta"}).json()["workspace"]["workspace_id"]
        assert client.post(f"/api/workspace/{wa}/activate").status_code == 200

        # 在目录 A 下创建「小A」并发首轮消息
        chat_a = client.post("/api/chats", json={"title": "小A", "workspace_id": wa}).json()["chat"]
        assert chat_a["has_messages"] is False
        assert chat_a["workspace_id"] == wa

        r1 = client.post(f"/api/chats/{chat_a['chat_id']}/stream", json={"message": "在目录 A 做第一轮"})
        assert r1.status_code == 200
        _read_sse_events(r1)
        assert observed_roots[-1] == dir_a.resolve()

        # 发完消息后，has_messages 必须为 True
        detail_a = client.get(f"/api/chats/{chat_a['chat_id']}").json()["chat"]
        assert detail_a["has_messages"] is True
        assert detail_a["workspace_id"] == wa
        assert Path(detail_a["workspace_root"]).resolve() == dir_a.resolve()

        # 切换到目录 B 并新开对话「小B」
        assert client.post(f"/api/workspace/{wb}/activate").status_code == 200
        chat_b = client.post("/api/chats", json={"title": "小B", "workspace_id": wb}).json()["chat"]
        assert chat_b["workspace_id"] == wb

        # 尝试通过 PUT /api/chats/{小A}/workspace 把已有消息的「小A」改到目录 B 或清空 -> 必须 409 拒绝
        r_move_b = client.put(f"/api/chats/{chat_a['chat_id']}/workspace", json={"workspace_id": wb})
        assert r_move_b.status_code == 409, f"已有消息的旧对话不应允许迁移目录，实际状态码 {r_move_b.status_code}"
        r_move_none = client.put(f"/api/chats/{chat_a['chat_id']}/workspace", json={"workspace_id": None})
        assert r_move_none.status_code == 409

        # 幂等传原目录 A 允许放行
        r_same = client.put(f"/api/chats/{chat_a['chat_id']}/workspace", json={"workspace_id": wa})
        assert r_same.status_code == 200

        # 在全局激活目录为 B 时，给「小A」发第二轮（甚至恶意/误传 workspace_id=wb），必须仍严格在目录 A 执行且归属不漂移
        r2 = client.post(
            f"/api/chats/{chat_a['chat_id']}/stream",
            json={"message": "继续目录 A 任务", "workspace_id": wb},
        )
        assert r2.status_code == 200
        _read_sse_events(r2)
        assert observed_roots[-1] == dir_a.resolve(), f"旧对话「小A」落盘串到了 {observed_roots[-1]}"

        chats_map = {c["chat_id"]: c for c in client.get("/api/chats").json()["chats"]}
        assert chats_map[chat_a["chat_id"]]["workspace_id"] == wa
        assert chats_map[chat_a["chat_id"]]["has_messages"] is True
        assert chats_map[chat_b["chat_id"]]["workspace_id"] == wb

        # 即使目录 A 从侧边栏解除挂载，旧对话「小A」发消息时仍锁死原磁盘目录 A，绝不串写进激活的目录 B！
        assert client.delete(f"/api/workspace/{wa}").status_code == 200
        r3 = client.post(f"/api/chats/{chat_a['chat_id']}/stream", json={"message": "卸载后继续"})
        assert r3.status_code == 200
        _read_sse_events(r3)
        assert observed_roots[-1] == dir_a.resolve(), f"卸载后旧对话串写到了 {observed_roots[-1]}"

        # 重新挂载目录 A 后，原锁死该路径的旧对话自动重新归属到目录 A
        wa_re = client.post("/api/workspace/attach", json={"root_path": str(dir_a), "name": "Alpha"}).json()["workspace"]["workspace_id"]
        chats_after_re = {c["chat_id"]: c for c in client.get("/api/chats").json()["chats"]}
        assert chats_after_re[chat_a["chat_id"]]["workspace_id"] == wa_re


def test_blank_chat_aligns_db_and_execution_workspace_on_switch_and_first_send(tmp_path: Path, monkeypatch) -> None:
    """期望行为 2：空白新对话在切换/新建项目后发首轮消息时，DB 归属与实际执行目录必须完全一致，随后锁死。"""
    app = _make_isolated_app(tmp_path)
    dir_a = tmp_path / "dir_a"
    dir_b = tmp_path / "dir_b"
    dir_a.mkdir()
    dir_b.mkdir()
    observed_roots: list[Path] = []
    _patch_fake_kernel(app, monkeypatch, observed_roots)

    with TestClient(app) as client:
        wa = client.post("/api/workspace/attach", json={"root_path": str(dir_a), "name": "DirA"}).json()["workspace"]["workspace_id"]
        wb = client.post("/api/workspace/attach", json={"root_path": str(dir_b), "name": "DirB"}).json()["workspace"]["workspace_id"]

        # 1. 先在 DirA 下创建空白对话
        assert client.post(f"/api/workspace/{wa}/activate").status_code == 200
        blank_chat = client.post("/api/chats", json={"title": "新科研会话", "workspace_id": wa}).json()["chat"]
        cid = blank_chat["chat_id"]
        assert blank_chat["workspace_id"] == wa
        assert blank_chat["has_messages"] is False

        # 2. 用户还未发消息就切换到 DirB，并直接发首轮消息（附带目标 workspace_id=wb）
        assert client.post(f"/api/workspace/{wb}/activate").status_code == 200
        r1 = client.post(
            f"/api/chats/{cid}/stream",
            json={"message": "在 DirB 跑第一个实验", "workspace_id": wb},
        )
        assert r1.status_code == 200
        _read_sse_events(r1)

        # 执行目录与数据库归属必须一致都是 DirB，不能出现「表面 DirB、实际写 DirA」或反之
        assert observed_roots[-1] == dir_b.resolve(), f"空白对话首轮未在目标 DirB 执行，实际在 {observed_roots[-1]}"
        updated = client.get(f"/api/chats/{cid}").json()["chat"]
        assert updated["workspace_id"] == wb, f"空白对话首轮后 DB workspace_id 未同步到 DirB: {updated['workspace_id']}"
        assert Path(updated["workspace_root"]).resolve() == dir_b.resolve()
        assert updated["has_messages"] is True

        # 3. 首轮完成后，再切回 DirA 并尝试改归属或发第二轮 -> 必须永久锁死在 DirB！
        assert client.post(f"/api/workspace/{wa}/activate").status_code == 200
        assert client.put(f"/api/chats/{cid}/workspace", json={"workspace_id": wa}).status_code == 409
        r2 = client.post(f"/api/chats/{cid}/stream", json={"message": "继续", "workspace_id": wa})
        assert r2.status_code == 200
        _read_sse_events(r2)
        assert observed_roots[-1] == dir_b.resolve()
        assert client.get(f"/api/chats/{cid}").json()["chat"]["workspace_id"] == wb


def test_locked_chat_rejects_stream_when_original_dir_deleted(tmp_path: Path, monkeypatch) -> None:
    """原目录被卸载且从磁盘删除后，已锁定旧对话必须拒绝执行（409），绝不静默漂移写入其他目录。"""
    import shutil

    app = _make_isolated_app(tmp_path)
    dir_a = tmp_path / "ephemeral_a"
    dir_b = tmp_path / "other_b"
    dir_a.mkdir()
    dir_b.mkdir()
    observed_roots: list[Path] = []
    _patch_fake_kernel(app, monkeypatch, observed_roots)

    with TestClient(app) as client:
        wa = client.post("/api/workspace/attach", json={"root_path": str(dir_a), "name": "EphA"}).json()["workspace"]["workspace_id"]
        wb = client.post("/api/workspace/attach", json={"root_path": str(dir_b), "name": "OtherB"}).json()["workspace"]["workspace_id"]
        assert client.post(f"/api/workspace/{wa}/activate").status_code == 200

        chat_a = client.post("/api/chats", json={"title": "锁定对话", "workspace_id": wa}).json()["chat"]
        r1 = client.post(f"/api/chats/{chat_a['chat_id']}/stream", json={"message": "首轮消息"})
        assert r1.status_code == 200
        _read_sse_events(r1)
        assert observed_roots[-1] == dir_a.resolve()

        # 切换到 B，卸载 A，并删除 A 目录
        assert client.post(f"/api/workspace/{wb}/activate").status_code == 200
        assert client.delete(f"/api/workspace/{wa}").status_code == 200
        shutil.rmtree(dir_a)

        # 继续在该对话发消息时必须返回 409，不能偷偷写入 dir_b
        count_before = len(observed_roots)
        r2 = client.post(f"/api/chats/{chat_a['chat_id']}/stream", json={"message": "续跑"})
        assert r2.status_code == 409
        assert "不存在" in r2.json().get("detail", "")
        assert len(observed_roots) == count_before


def test_frontend_bundle_contains_workspace_lock_ui_tokens() -> None:
    """验证前端构建产物 static/dist 包含已锁定会话提示及归属同步逻辑。"""
    dist_assets = Path(__file__).resolve().parents[1] / "static" / "dist" / "assets"
    js_files = sorted(dist_assets.glob("index-*.js"))
    assert js_files, "未找到前端构建产物 static/dist/assets/index-*.js"
    bundle_text = "\n".join(p.read_text(encoding="utf-8", errors="ignore") for p in js_files)
    assert "已有消息，归属目录已锁定" in bundle_text
    assert "has_messages" in bundle_text
    assert "rebindBlankActiveChat" in bundle_text

