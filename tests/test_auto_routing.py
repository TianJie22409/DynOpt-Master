"""方案 A（前置零 Token 意图路由 + 总控瘦身 + 跨领域热切换）自动化测试套件。"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from agents import FunctionTool
from fastapi.testclient import TestClient

from app.config import WebSettings
from app.main import create_app
from dynopt.agents import build_research_team, route_user_intent
from dynopt.runner import StreamEvent


def test_pre_router_direct_domain_accuracy_on_real_user_prompts() -> None:
    """验证真实高频科研指令在 auto 模式下首跳精准直达对应专员，不再全部堆进 Coordinator。"""
    cases = [
        # Reviewer（独立审稿，只出报告）
        ("帮我做这份 IOPDQN.pdf 的投稿前内审，模拟 Reviewer #2 查硬伤，只出报告不改稿", "Reviewer"),
        ("请审阅这篇投稿给 Acta Astronautica 的 PDF 稿件，出具正式 Referee Report", "Reviewer"),
        # Illustrator（Nature-Figure / PPTX 框架图 / 控制轨迹图）
        ("/skill nature-figure 润色这些数据可视化图案，每个都用单独的图，脉冲控制画 stem 图", "Illustrator"),
        ("帮我画一张可编辑 .pptx 方法框架图，符合顶刊风格", "Illustrator"),
        ("绘制脉冲控制图与状态轨迹图，按 Nature-Figure 风格出 SVG 和 PDF", "Illustrator"),
        # PaperWriter（模板迁移 / 写作 / BibTeX 引文 / 编译）
        ("改投 IEEE Trans Automatic Control，换 IEEEtran 双栏模板，注意 12 页控制", "PaperWriter"),
        ("请按参考文献引用规则审计 refs.bib 引文配额，并调用 compile_latex 编译 PDF", "PaperWriter"),
        ("把这篇论文的引言和实验章节写成投稿级 LaTeX 稿件", "PaperWriter"),
        # Coder（代码库复用 / 算法工程 / 后台训练）
        ("去本地私有代码库查 MP-DQN 骨架，克隆改参写轨道脉冲控制训练脚本并后台训练", "Coder"),
        ("基于 scikit-fem 和 fipy 编写有限元与有限体积 PDE 求解代码，先跑冒烟测试", "Coder"),
        ("把当前工作区已验证的代码沉淀入库到私有代码库", "Coder"),
        # Debugger（排障与物理校验失败修复）
        ("刚才的仿真出现 E2_DYNAMICS_RESIDUAL 校验失败和 NaN 发散，帮我排查报错原因", "Debugger"),
        # 显式点名移交
        ("这个任务直接交给 PaperWriter 来处理", "PaperWriter"),
        ("让 Coder 来写这个算法", "Coder"),
    ]
    for prompt, expected in cases:
        dec = route_user_intent(prompt, active_agent_name=None, has_history=False)
        assert dec.target_agent == expected, f"提示词 {prompt!r} 期望路由到 {expected}，实际得到 {dec}"
        assert dec.auto_routed is True


def test_pre_router_guards_mixed_tasks_anti_signals_and_continuations() -> None:
    """验证边界防误判：多阶段混合留总控、按清单改稿不误进只读 Reviewer、短续接留在原专员、跨领域平滑热切换。"""
    # 1. 反信号保护：按审稿修改清单改稿 -> PaperWriter（绝不能进只读 Reviewer！）
    d_fix_tex = route_user_intent("按这个修改清单 results/reviews/checklist.md 把 IOPDQN.tex 修改完善并重新编译 PDF")
    assert d_fix_tex.target_agent == "PaperWriter"

    # 2. 跨多阶段全链路需求 -> 留在 Coordinator 统筹拆解
    d_multi = route_user_intent("帮我做端到端全链路科研：查文献做选题交叉、写代码跑仿真，最后写出完整投稿论文")
    assert d_multi.target_agent == "Coordinator"
    assert d_multi.auto_routed is False

    # 3. 通用文献调研/问答 -> 留在 Coordinator
    d_lit = route_user_intent("从本地文献库里查一下航天器姿态控制和平均场博弈的相关论文有哪些")
    assert d_lit.target_agent == "Coordinator"
    assert d_lit.auto_routed is False

    # 4. 短续接指令（继续/写完了吗/好）-> 严格留在当前活跃专员
    for cont in ("继续", "jixu", "好", "写完了吗", "下一步"):
        d_stay = route_user_intent(cont, active_agent_name="PaperWriter", has_history=True)
        assert d_stay.target_agent == "PaperWriter"
        assert d_stay.auto_routed is False

    # 5. 后台任务完成自动唤醒通知 -> 绝不跳走，原样留给原负责专员
    d_wake = route_user_intent(
        "【系统后台任务完成自动唤醒通知】任务「MP-DQN 后台训练」已完成，请读取日志并汇报。",
        active_agent_name="Coder",
        has_history=True,
    )
    assert d_wake.target_agent == "Coder"
    assert d_wake.auto_routed is False

    # 6. 跨领域热切换：上一轮在 PaperWriter，新指令明确要求投稿前内审或重画图 -> 平滑切换！
    d_switch_rev = route_user_intent(
        "稿子改好了，现在帮我做一次投稿前内审，模拟 Reviewer #2 查硬伤，只出报告不改稿",
        active_agent_name="PaperWriter",
        has_history=True,
    )
    assert d_switch_rev.target_agent == "Reviewer"
    assert d_switch_rev.auto_routed is True
    assert d_switch_rev.switched_from == "PaperWriter"

    d_switch_fig = route_user_intent(
        "用 Nature-Figure 风格把图 3 的脉冲控制轨迹图重新画一下",
        active_agent_name="PaperWriter",
        has_history=True,
    )
    assert d_switch_fig.target_agent == "Illustrator"
    assert d_switch_fig.auto_routed is True
    assert d_switch_fig.switched_from == "PaperWriter"


def test_coordinator_slimmed_boundaries_and_explicit_override() -> None:
    """验证总控瘦身边界（不亲自改工作区文件/跑终端/启停后台训练）与用户显式指定最高优先级。"""
    team = build_research_team(model="dummy")
    coord_tools = {t.name for t in team.coordinator.tools if isinstance(t, FunctionTool)}

    # 总控瘦身：移除直接动手改代码与启停长训练的重工具，强制移交专员
    for removed in ("edit_workspace_file", "run_workspace_command", "start_background_job", "cancel_background_job"):
        assert removed not in coord_tools, f"总控仍残留重执行工具 {removed}"

    # 总控保留只读调研、轻算、状态监控与全部派单/移交能力
    for kept in (
        "list_workspace_files",
        "inspect_file_outline",
        "read_workspace_file",
        "search_workspace_code",
        "get_background_job_status",
        "run_python_analysis",
        "search_research_literature",
        "call_formulator",
        "call_solver",
        "call_analyst",
    ):
        assert kept in coord_tools, f"总控缺少核心统筹工具 {kept}"

    # Illustrator 补齐独立编辑与运行绘图脚本能力
    illu_tools = {t.name for t in team.illustrator.tools if isinstance(t, FunctionTool)}
    assert {"edit_workspace_file", "run_workspace_command", "audit_nature_figure", "plot_control_trajectories"}.issubset(
        illu_tools
    )

    # 用户显式指定永远覆盖自动路由（例如发审稿词但用户显式选 Coder -> 仍进 Coder）
    chosen, dec = team.resolve_starting_agent_with_route(
        "Coder",
        user_message="帮我做投稿前内审，模拟 Reviewer #2",
    )
    assert chosen.name == "Coder"
    assert dec.auto_routed is False


def test_web_stream_emits_transparent_auto_route_stage_event(tmp_path: Path, monkeypatch) -> None:
    """验证 Web 对话流在 auto 模式下自动直达专员时，向前端透出「自动意图路由」可视化事件。"""
    import json
    import app.routers.chats as chats_mod

    ws_dir = tmp_path / "ws"
    ws_dir.mkdir(parents=True, exist_ok=True)
    settings = WebSettings(
        app_db_path=tmp_path / "data" / "app.sqlite",
        runs_dir=tmp_path / "runs",
        data_dir=tmp_path / "data",
        papers_upload_dir=tmp_path / "data" / "papers",
        uploads_dir=tmp_path / "data" / "uploads",
        browser_shots_dir=tmp_path / "data" / "browser_shots",
        default_workspace_root=ws_dir,
        static_dir=Path(__file__).resolve().parents[1] / "static",
        session_secret="test-secret-auto-route",
        require_auth=False,
    )
    app = create_app(web_settings=settings, enable_mcp=False)

    routed_agents: list[str] = []

    async def fake_stream_agent_turn(agent, run_input, *, run_state, **kwargs):
        routed_agents.append(agent.name)
        yield StreamEvent(event_type="text_delta", agent_name=agent.name, stage="执行", content=f"{agent.name} 已接管")
        yield StreamEvent(
            event_type="done",
            agent_name=agent.name,
            stage="完成",
            content=f"{agent.name} 已接管",
            metadata={"input_list": [{"role": "user", "content": str(run_input)}, {"role": "assistant", "content": f"{agent.name} 已接管"}]},
        )

    monkeypatch.setattr(chats_mod, "stream_agent_turn", fake_stream_agent_turn)
    monkeypatch.setattr(
        app.state,
        "build_team_with_model",
        lambda *a, **kw: build_research_team(model="dummy"),
    )

    with TestClient(app) as client:
        cid = client.post("/api/chats", json={"title": "路由验证", "mode": "chat"}).json()["chat"]["chat_id"]
        r = client.post(
            f"/api/chats/{cid}/stream",
            json={"message": "请去私有代码库克隆 MP-DQN 并帮我改参写轨道控制训练代码", "target_agent": "auto"},
        )
        assert r.status_code == 200
        events = [
            json.loads(line[6:])
            for line in r.text.splitlines()
            if line.startswith("data: ")
        ]

    assert routed_agents == ["Coder"]
    route_evs = [e for e in events if e.get("event_type") == "stage_change" and e.get("stage") == "自动意图路由"]
    assert len(route_evs) == 1
    assert route_evs[0]["agent_name"] == "Coder"
    assert route_evs[0]["metadata"]["auto_routed"] is True
