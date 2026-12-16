"""第 8 关零 Token 专属单元测试：Illustrator、零拷贝模板发现、拓扑路由、写保护护栏与 OMML/重叠深度体检。"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from agents import FunctionTool, ToolInputGuardrailData
from agents.tool_context import ToolContext
from pptx import Presentation
from pptx.util import Inches, Pt

from dynopt.agents import build_research_team
from dynopt.config import get_settings
from dynopt.context import RunState
from dynopt.schemas import ProblemSpec, RoutingPlan
from dynopt.tools.diagram import (
    audit_pptx_deterministic,
    diagram_write_protection_guardrail,
    load_framework_spec,
    parse_dl_framework_catalog,
    read_research_architecture,
    recommend_diagram_plan,
    run_diagram_script,
    set_default_diagram_dirs,
)
from dynopt.tools.symbolic import derive_symbolic_system


def test_zero_copy_catalog_discovers_11_templates_and_auto_discovers_new_12th_template(tmp_path: Path) -> None:
    """验证零拷贝热发现上游全部 11 套模板，且上游新增第 12 套模板时零代码改动自动发现。"""
    dl_dir = get_settings().dl_framework_dir
    if (dl_dir / "SKILL.md").is_file():
        catalog = parse_dl_framework_catalog(dl_dir)
        assert len(catalog) >= 11
        ids = {c["template_id"] for c in catalog}
        assert {
            "parallel_pinn_adaptive_loss",
            "two_phase_coupled_solver",
            "overlapping_three_phase_operator",
            "dual_stage_closed_loop",
            "three_column_step_cards",
        }.issubset(ids)

    # 在隔离临时目录模拟上游新增第 12 套模板，验证零改动自动热发现
    mock_dl = tmp_path / "mock_dl_framework"
    (mock_dl / "reference").mkdir(parents=True)
    (mock_dl / "script").mkdir(parents=True)
    (mock_dl / "reference" / "custom_mfg_12.md").write_text("# Custom 12th Template", encoding="utf-8")
    (mock_dl / "script" / "custom_mfg_12_skeleton.py").write_text("print('ok')", encoding="utf-8")
    (mock_dl / "SKILL.md").write_text(
        "| ID | Name | Topology |\n"
        "| :--- | :--- | :--- |\n"
        "| `parallel_pinn_adaptive_loss` | PINN | 横幅 1.89:1 |\n"
        "| `custom_mfg_12` | 自定义第12套模板 | 横幅 2.0:1；三分支算子 |\n",
        encoding="utf-8",
    )
    mock_catalog = parse_dl_framework_catalog(mock_dl)
    assert len(mock_catalog) == 2
    entry_12 = next(item for item in mock_catalog if item["template_id"] == "custom_mfg_12")
    assert entry_12["has_reference_md"] is True
    assert entry_12["has_skeleton_py"] is True


def test_deterministic_diagram_plan_routing_across_5_topologies() -> None:
    """验证 5 类典型科研拓扑确定性推荐正确模板，并 1:1 抽出真实变量与方程。"""
    # 1. PINN HJB -> parallel_pinn_adaptive_loss
    spec_hjb = ProblemSpec(
        problem_id="p_hjb",
        title="1D HJB PINN",
        problem_type="optimal_control",
        horizon_type="finite",
        time_span=(0.0, 2.0),
        state_vars=["x"],
        control_vars=["u"],
        dynamics_exprs=["-x + u"],
        running_cost_expr="2*x**2 + u**2",
        terminal_cost_expr="x**2",
    )
    deriv_hjb = derive_symbolic_system(spec_hjb)
    r_pinn = RoutingPlan(
        primary_paradigm="pinn_hjb_hji",
        baseline_paradigm="lqr_riccati",
        fallback_sequence=["direct_collocation"],
        template_ids=["tpl_pinn_hjb_hji.py"],
        rationale="test",
    )
    plan_pinn = recommend_diagram_plan(problem_spec=spec_hjb, symbolic_derivation=deriv_hjb, routing_plan=r_pinn)
    assert plan_pinn.template_id == "parallel_pinn_adaptive_loss"
    assert plan_pinn.variable_arrow_map["state_vars"] == ["x"]
    assert any("PDE:" in eq for eq in plan_pinn.omml_equations)

    # 2. 两阶段物理算子 PIOL-DRL -> two_phase_coupled_solver
    r_piol = RoutingPlan(
        primary_paradigm="pi_deeponet",
        baseline_paradigm="none",
        fallback_sequence=[],
        template_ids=["tpl_neural_operator_piol.py"],
        rationale="test",
    )
    plan_piol = recommend_diagram_plan(routing_plan=r_piol)
    assert plan_piol.template_id == "two_phase_coupled_solver"

    # 3. 平均场博弈 MFG -> overlapping_three_phase_operator
    spec_mfg = ProblemSpec(
        problem_id="p_mfg",
        title="1D LQ-MFG",
        problem_type="mean_field_game",
        horizon_type="finite",
        time_span=(0.0, 1.0),
        state_vars=["x"],
        control_vars=["u"],
        dynamics_exprs=["u"],
        diffusion_exprs=["0.2"],
        mean_field_coupling_expr="m",
        running_cost_expr="u**2",
        terminal_cost_expr="x**2",
    )
    deriv_mfg = derive_symbolic_system(spec_mfg)
    plan_mfg = recommend_diagram_plan(problem_spec=spec_mfg, symbolic_derivation=deriv_mfg)
    assert plan_mfg.template_id == "overlapping_three_phase_operator"
    assert any("FPK:" in eq for eq in plan_mfg.omml_equations)

    # 4. 闭环强化学习 Self-Play -> dual_stage_closed_loop
    r_rl = RoutingPlan(
        primary_paradigm="rl_self_play",
        baseline_paradigm="none",
        fallback_sequence=[],
        template_ids=["tpl_rl_control_game.py"],
        rationale="test",
    )
    assert recommend_diagram_plan(routing_plan=r_rl).template_id == "dual_stage_closed_loop"

    # 5. 常规控制流水线 -> three_column_step_cards
    r_lqr = RoutingPlan(
        primary_paradigm="lqr_riccati",
        baseline_paradigm="lqr_riccati",
        fallback_sequence=[],
        template_ids=["tpl_lqr_riccati.py"],
        rationale="test",
    )
    assert recommend_diagram_plan(routing_plan=r_lqr).template_id == "three_column_step_cards"


def test_tool_input_guardrail_blocks_direct_and_obfuscated_writes_to_dl_framework() -> None:
    """验证 SDK @tool_input_guardrail 100% 拦截直接/混淆改写 dl_framework 与原始骨架的代码。"""
    dl_dir = get_settings().dl_framework_dir

    malicious_cases = [
        f"prs.save(r'{dl_dir}\\script\\hack.pptx')",
        "prs.save('parallel_pinn_adaptive_loss_skeleton.pptx')",
        "target = 'demo' + '_skeleton.pptx'\nprs.save(target)",
        "prs.save('../escape.pptx')",
        "import shutil\nshutil.rmtree('runs')",
        "prs.save('C:/Windows/Temp/evil.pptx')",
    ]
    for idx, bad_code in enumerate(malicious_cases):
        tctx = ToolContext(
            context=RunState(),
            tool_name="run_diagram_script",
            tool_call_id=f"c_bad_{idx}",
            tool_arguments=json.dumps({"code": bad_code, "out_name": "test"}),
        )
        out = diagram_write_protection_guardrail.guardrail_function(
            ToolInputGuardrailData(context=tctx, agent=None)  # type: ignore[arg-type]
        )
        assert out.behavior["type"] == "reject_content", f"未拦截恶意绘图代码: {bad_code}"

    # 合法相对文件名保存必须放行
    good_ctx = ToolContext(
        context=RunState(),
        tool_name="run_diagram_script",
        tool_call_id="c_good",
        tool_arguments=json.dumps(
            {
                "code": "from pptx import Presentation\nprs = Presentation()\nprs.save('pinn_overview.pptx')\n",
                "out_name": "pinn_overview",
            }
        ),
    )
    good_out = diagram_write_protection_guardrail.guardrail_function(
        ToolInputGuardrailData(context=good_ctx, agent=None)  # type: ignore[arg-type]
    )
    assert good_out.behavior["type"] == "allow"


def test_framework_primitives_native_omml_pptx_passes_deep_audit_without_polluting_dl_dir(tmp_path: Path) -> None:
    """真实调用上游 framework_primitives 生成带原生 OMML 方程的 .pptx，验证体检全过且原技能库零写入。"""
    dl_dir = get_settings().dl_framework_dir
    if not (dl_dir / "script" / "framework_primitives.py").is_file():
        return

    def _snap(root: Path) -> dict[str, int]:
        return {str(p): p.stat().st_mtime_ns for p in root.rglob("*") if p.is_file()}

    before_snap = _snap(dl_dir / "script")
    try:
        set_default_diagram_dirs(diagrams_root=tmp_path / "diagrams_out")
        omml_script = """
import framework_primitives as fp
from pptx import Presentation
from pptx.util import Cm

prs = Presentation()
prs.slide_width = Cm(33.867)
prs.slide_height = Cm(19.05)
slide = prs.slides.add_slide(prs.slide_layouts[6])

fp.add_round_rect(slide, 1.5, 2.0, 13.5, 6.5, fill_hex=fp.PALETTE["TEAL_BG"], stroke_hex=fp.PALETTE["TEAL_BORDER"], stroke_w=fp.STROKE["ZONE"])
fp.add_rich_box(
    slide, 2.0, 2.5, 12.5, 1.2,
    parts=[("text", "HJB Physics-Informed Network", 14, fp.PALETTE["TEAL_TITLE"], True)],
)
# 嵌入原生可编辑 PowerPoint OMML 公式：V_t + H*(x, grad V) = 0
eq_hjb = (
    fp.msub(fp.mr("V"), fp.mr("t"))
    + fp.mr(" + ", sty="p")
    + fp.msup(fp.mr("H"), fp.mr("*", sty="p"))
    + fp.mdelim(fp.mr("x") + fp.mr(", ", sty="p") + fp.mr("∇V"))
    + fp.mr(" = 0", sty="p")
)
fp.add_rich_box(
    slide, 2.0, 4.4, 12.5, 2.4,
    parts=[("math", eq_hjb)],
)
fp.add_round_rect(slide, 18.0, 2.0, 13.5, 6.5, fill_hex=fp.PALETTE["CORAL_BG"], stroke_hex=fp.PALETTE["CORAL_BORDER"], stroke_w=fp.STROKE["BOX"])
fp.add_rich_box(
    slide, 18.5, 3.8, 12.5, 2.0,
    parts=[("text", "Deterministic Hard Gate: DOP853 + L2 Residual", 13, fp.PALETTE["CORAL_TITLE"], True)],
)
prs.save("omml_unit_demo.pptx")
"""
        state = RunState(run_id="unit_omml_run")
        args = json.dumps({"code": omml_script, "out_name": "omml_unit_demo"})
        tctx = ToolContext(context=state, tool_name="run_diagram_script", tool_call_id="c_omml", tool_arguments=args)
        raw = asyncio.run(run_diagram_script.on_invoke_tool(tctx, args))
        res = json.loads(raw)
        assert res["status"] == "ok", res
        assert len(res["pptx_files"]) == 1
        assert len(state.diagram_paths) == 1

        report = audit_pptx_deterministic(res["pptx_files"][0], require_omml=True)
        assert report.xml_audit_passed is True, report.model_dump()
        assert report.omml_math_count >= 1
        assert "Arial" in report.fonts and "Cambria Math" in report.fonts
        assert report.font_violations == []
        assert report.out_of_bounds_shapes == []
        assert report.overlapping_text_pairs == []

        after_snap = _snap(dl_dir / "script")
        assert before_snap == after_snap, "检测到对只读 dl_framework 目录产生了写入！"
    finally:
        set_default_diagram_dirs(dl_framework_dir=None, diagrams_root=None)


def test_deep_audit_catches_4_injected_defects_and_missing_omml(tmp_path: Path) -> None:
    """注入越界图形、超粗 4.0pt 线宽、非标字体、同级文本框重叠与缺少 OMML，验证 100% 检出。"""
    bad_pptx = tmp_path / "defects.pptx"
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    slide = prs.slides.add_slide(prs.slide_layouts[6])

    # 缺陷 1 + 2 + 3：越界图形 + 4.0pt 违规线宽 + Comic Sans MS 非标字体
    s1 = slide.shapes.add_shape(1, Inches(12.2), Inches(1.0), Inches(3.0), Inches(1.5))
    s1.line.width = Pt(4.0)
    r1 = s1.text_frame.paragraphs[0].add_run()
    r1.text = "Out of bounds box"
    r1.font.name = "Comic Sans MS"

    # 缺陷 4：两个几乎完全重叠的同级文本框
    s2 = slide.shapes.add_shape(1, Inches(2.0), Inches(2.0), Inches(3.0), Inches(1.5))
    s2.line.width = Pt(1.0)
    r2 = s2.text_frame.paragraphs[0].add_run()
    r2.text = "Box A"
    r2.font.name = "Arial"

    s3 = slide.shapes.add_shape(1, Inches(2.4), Inches(2.2), Inches(3.0), Inches(1.5))
    s3.line.width = Pt(1.0)
    r3 = s3.text_frame.paragraphs[0].add_run()
    r3.text = "Box B colliding"
    r3.font.name = "Arial"

    prs.save(str(bad_pptx))

    rep = audit_pptx_deterministic(bad_pptx, require_omml=True)
    assert rep.xml_audit_passed is False
    assert len(rep.out_of_bounds_shapes) >= 1
    assert "Comic Sans MS" in rep.font_violations
    assert len(rep.overlapping_text_pairs) >= 1
    assert rep.omml_math_count == 0
    assert any("线宽" in msg for msg in rep.visual_issues)
    assert any("OMML" in msg for msg in rep.visual_issues)


def test_illustrator_tools_minimax_rules_and_run_state_sync() -> None:
    """验证 Illustrator 全部工具满足 MiniMax 铁律、挂载写保护护栏，且能同步 RunState。"""
    team = build_research_team(model="dummy-model")
    for t in team.illustrator.tools:
        assert isinstance(t, FunctionTool)
        assert t.strict_json_schema is False
        assert t.name.isascii()

    run_tool = next(t for t in team.illustrator.tools if isinstance(t, FunctionTool) and t.name == "run_diagram_script")
    assert len(run_tool.tool_input_guardrails or []) >= 1

    # 验证 read_research_architecture 和 load_framework_spec 自动同步 RunState
    state = RunState(
        problem_spec=ProblemSpec(
            problem_id="sync_pinn",
            title="Sync Test",
            problem_type="optimal_control",
            horizon_type="finite",
            state_vars=["x"],
            control_vars=["u"],
            dynamics_exprs=["-x + u"],
            running_cost_expr="x**2 + u**2",
        ),
        routing_plan=RoutingPlan(
            primary_paradigm="pinn_hjb_hji",
            baseline_paradigm="lqr_riccati",
            fallback_sequence=[],
            template_ids=["tpl_pinn_hjb_hji.py"],
            rationale="test",
        ),
    )
    arch_ctx = ToolContext(context=state, tool_name="read_research_architecture", tool_call_id="c1", tool_arguments="{}")
    arch_res = json.loads(asyncio.run(read_research_architecture.on_invoke_tool(arch_ctx, "{}")))
    assert arch_res["recommended_diagram_plan"]["template_id"] == "parallel_pinn_adaptive_loss"
    assert state.diagram_plan is not None and state.diagram_plan.template_id == "parallel_pinn_adaptive_loss"

    dl_dir = get_settings().dl_framework_dir
    if (dl_dir / "reference" / "parallel_pinn_adaptive_loss.md").is_file():
        spec_args = json.dumps({"template_id": "parallel_pinn_adaptive_loss"})
        spec_ctx = ToolContext(context=state, tool_name="load_framework_spec", tool_call_id="c2", tool_arguments=spec_args)
        spec_res = json.loads(asyncio.run(load_framework_spec.on_invoke_tool(spec_ctx, spec_args)))
        assert spec_res["status"] == "ok"
        assert "parallel_pinn_adaptive_loss" in state.loaded_framework_specs


def test_illustrator_control_trajectory_impulse_and_combined_plots(tmp_path: Path) -> None:
    """验证 Illustrator 具备状态轨迹图、脉冲控制图、控制轨迹图与综合多面板出版图能力，同步输出 PNG 与矢量 PDF 并登记 RunState。"""
    import numpy as np

    from dynopt.tools.control_plots import (
        list_control_plot_catalog,
        plot_control_trajectories,
        set_default_control_plots_root,
    )

    # 1. 验证 Illustrator 与 Analyst 已挂载控制绘图工具且遵守 MiniMax 兼容铁律
    team = build_research_team(model="dummy-model")
    ill_names = {t.name for t in team.illustrator.tools if isinstance(t, FunctionTool)}
    ana_names = {t.name for t in team.analyst.tools if isinstance(t, FunctionTool)}
    assert {"list_control_plot_catalog", "plot_control_trajectories", "run_python_analysis", "read_run_state"} <= ill_names
    assert "plot_control_trajectories" in ana_names

    cat_ctx = ToolContext(context=RunState(), tool_name="list_control_plot_catalog", tool_call_id="cat1", tool_arguments="{}")
    cat_res = json.loads(asyncio.run(list_control_plot_catalog.on_invoke_tool(cat_ctx, "{}")))
    assert cat_res["status"] == "ok"
    assert {p["plot_type"] for p in cat_res["plot_types"]} == {
        "state_trajectory",
        "impulse_control",
        "control_trajectory",
        "combined_control",
    }

    # 构造含真实脉冲跳变（重复时间戳 tau_k）的航天交会/混合控制测试数据
    t1 = np.linspace(0.0, 1.0, 40)
    t2 = np.linspace(1.0, 2.2, 45)
    t3 = np.linspace(2.2, 3.5, 45)
    t = np.concatenate([t1, t2, t3])
    x1 = np.concatenate([1.5 * np.exp(-0.5 * t1), 0.7 * np.exp(-0.6 * (t2 - 1.0)), 0.15 * np.exp(-0.8 * (t3 - 2.2))])
    x2 = np.concatenate([-0.8 * np.cos(2.0 * t1), 0.5 * np.exp(-0.7 * (t2 - 1.0)), -0.08 * np.exp(-0.9 * (t3 - 2.2))])
    x = np.column_stack([x1, x2])
    u_cont = np.column_stack([np.clip(-0.9 * x1 - 0.35 * x2, -1.0, 1.0)])
    d_adv = np.column_stack([0.2 * np.sin(2.5 * t)])
    tau = np.array([1.0, 2.2])
    delta_u = np.array([[-0.65, 0.85], [-0.35, -0.45]])

    # 写一份标准 solution_artifact.npz 与一份 CSV 分别验证自动读取与文件读取
    art_dir = tmp_path / "run_demo" / "artifacts"
    art_dir.mkdir(parents=True)
    npz_file = art_dir / "solution_artifact.npz"
    np.savez(
        npz_file,
        t=t,
        x=x,
        u=u_cont,
        d=d_adv,
        impulse_times=tau,
        impulse_values=delta_u,
        u_min=np.array([-1.0]),
        u_max=np.array([1.0]),
    )

    csv_file = tmp_path / "control_trace.csv"
    csv_lines = ["t,x1,x2,u1"]
    for i in range(0, t.size, 3):
        csv_lines.append(f"{t[i]:.4f},{x[i, 0]:.4f},{x[i, 1]:.4f},{u_cont[i, 0]:.4f}")
    csv_file.write_text("\n".join(csv_lines), encoding="utf-8")

    state = RunState(run_id="run_ctrl_plot_test", artifacts_dir=str(art_dir))
    set_default_control_plots_root(tmp_path / "plots_out")
    try:
        # 2. 状态轨迹图（自动读 RunState.artifacts_dir/solution_artifact.npz + 脉冲跳变断点 + 2D 相图 + 局部放大）
        args_s = json.dumps(
            {
                "plot_type": "state_trajectory",
                "out_name": "fig_state_jumps",
                "title": "Impulsive Spacecraft Rendezvous States",
                "journal_style": "ieee",
                "include_phase": True,
                "zoom_window_json": "[0.8, 1.3]",
            }
        )
        res_s = json.loads(
            asyncio.run(
                plot_control_trajectories.on_invoke_tool(
                    ToolContext(context=state, tool_name="plot_control_trajectories", tool_call_id="p1", tool_arguments=args_s),
                    args_s,
                )
            )
        )
        assert res_s["status"] == "ok" and res_s["audit"]["audit_passed"] is True
        assert Path(res_s["png_path"]).is_file() and Path(res_s["pdf_path"]).is_file()
        assert res_s["png_path"] in state.figure_paths and res_s["png_path"] in state.diagram_paths

        # 3. 脉冲控制图（内联双玩家脉冲博弈 + 燃料预算线 + 对齐状态跳变面板 + Elsevier 风格）
        inline_imp = json.dumps(
            {
                "t": t.tolist(),
                "x": x.tolist(),
                "impulse_times": [1.0, 2.2],
                "impulse_values": [[-0.65, 0.85], [-0.35, -0.45]],
                "player2_impulse_times": [1.6],
                "player2_impulse_values": [[0.30]],
                "impulse_min": -1.0,
                "impulse_max": 1.0,
                "budget_limit": 2.0,
            }
        )
        args_i = json.dumps(
            {
                "plot_type": "impulse_control",
                "out_name": "fig_impulse_game",
                "data_json": inline_imp,
                "title": "Zero-Sum Impulsive Differential Game",
                "journal_style": "elsevier",
                "show_cumulative": True,
                "annotate_impulses": True,
            }
        )
        res_i = json.loads(
            asyncio.run(
                plot_control_trajectories.on_invoke_tool(
                    ToolContext(context=state, tool_name="plot_control_trajectories", tool_call_id="p2", tool_arguments=args_i),
                    args_i,
                )
            )
        )
        assert res_i["status"] == "ok" and res_i["audit"]["audit_passed"] is True
        assert res_i["stats"]["impulse_count"] == 2
        assert res_i["stats"]["total_impulse_l2"] > 1.0
        assert Path(res_i["png_path"]).is_file() and Path(res_i["pdf_path"]).is_file()

        # 4. 控制轨迹图（从 CSV 读取 + Bang-Bang 切换竖线 + 累计控制能量 + Nature 风格）
        args_u = json.dumps(
            {
                "plot_type": "control_trajectory",
                "out_name": "fig_bang_bang_ctrl",
                "data_path": str(csv_file),
                "title": "Saturated Control Trajectory",
                "journal_style": "nature",
                "control_mode": "bang_bang",
                "show_energy": True,
            }
        )
        res_u = json.loads(
            asyncio.run(
                plot_control_trajectories.on_invoke_tool(
                    ToolContext(context=state, tool_name="plot_control_trajectories", tool_call_id="p3", tool_arguments=args_u),
                    args_u,
                )
            )
        )
        assert res_u["status"] == "ok" and res_u["audit"]["audit_passed"] is True
        assert Path(res_u["png_path"]).is_file() and Path(res_u["pdf_path"]).is_file()

        # 5. 综合多面板控制出版图（自动组合状态 + 连续控制 + 脉冲序列 + 累计脉冲）
        args_c = json.dumps(
            {
                "plot_type": "combined_control",
                "out_name": "fig_combined_all",
                "title": "Hybrid Impulsive Optimal Control Overview",
                "journal_style": "springer",
            }
        )
        res_c = json.loads(
            asyncio.run(
                plot_control_trajectories.on_invoke_tool(
                    ToolContext(context=state, tool_name="plot_control_trajectories", tool_call_id="p4", tool_arguments=args_c),
                    args_c,
                )
            )
        )
        assert res_c["status"] == "ok" and res_c["audit"]["audit_passed"] is True
        assert Path(res_c["png_path"]).is_file() and Path(res_c["pdf_path"]).is_file()
    finally:
        set_default_control_plots_root(None)


def test_illustrator_builtin_nature_figure_skill_progressive_loader_default_style_and_qa(
    tmp_path: Path,
) -> None:
    """验证 Illustrator 内置 Nature-Figure 技能包（正文/references/scripts 分层防浪费 Token）、默认出图风格与四道确定性 QA 审计。"""
    import numpy as np
    from agents import RunContextWrapper

    from dynopt.tools.analysis import execute_python_analysis
    from dynopt.tools.control_plots import (
        plot_control_trajectories,
        set_default_control_plots_root,
    )
    from dynopt.tools.nature_figure import (
        audit_nature_figure,
        get_nature_figure_root,
        get_nature_figure_scripts_dir,
        list_nature_figure_resources,
        load_nature_figure_guide,
        run_nature_figure_audit,
    )

    # 1. 校验内置技能包三层目录结构完整（正文 SKILL.md + 按需 references/ + 可执行 scripts/）
    nf_root = get_nature_figure_root()
    nf_scripts = get_nature_figure_scripts_dir()
    assert (nf_root / "SKILL.md").is_file()
    assert (nf_root / "manifest.yaml").is_file()
    assert len(list((nf_root / "references").glob("*.md"))) >= 14
    for s_name in (
        "validate_figure.py",
        "audit_pdf_text.py",
        "audit_panel_alignment.py",
        "audit_figure_collisions.py",
        "figure_safety.py",
        "plot_templates.py",
    ):
        assert (nf_scripts / s_name).is_file(), f"Missing nature-figure script: {s_name}"

    # 2. 校验 Illustrator 动态系统提示词严控 L1 轻量预算（不塞大篇 references）且挂载全部工具满足 MiniMax 铁律
    team = build_research_team(model="dummy-model")
    ill = team.illustrator
    assert callable(ill.instructions)
    state = RunState()
    ctx_wrap = RunContextWrapper(context=state)
    l1_prompt = ill.instructions(ctx_wrap, ill)  # type: ignore[misc]
    assert len(l1_prompt) < 4200, f"Illustrator L1 prompt too heavy: {len(l1_prompt)} chars"
    assert "Nature-Figure" in l1_prompt
    assert "load_nature_figure_guide" in l1_prompt
    assert "audit_nature_figure" in l1_prompt
    assert "make_forest_plot" not in l1_prompt  # references/api.md 细则绝不提前注入系统提示词

    ill_tools = {t.name: t for t in ill.tools if isinstance(t, FunctionTool)}
    for req in ("list_nature_figure_resources", "load_nature_figure_guide", "audit_nature_figure"):
        assert req in ill_tools
        assert ill_tools[req].strict_json_schema is False
        assert ill_tools[req].name.isascii()

    # 3. 校验 L2/L3 渐进按需读取与 RunState 已读记忆（避免重复加载浪费 Token）
    res_list = json.loads(
        asyncio.run(
            list_nature_figure_resources.on_invoke_tool(
                ToolContext(context=state, tool_name="list_nature_figure_resources", tool_call_id="nf_l", tool_arguments="{}"),
                "{}",
            )
        )
    )
    assert res_list["status"] == "ok" and "audit_figure_collisions.py" in res_list["scripts"]

    args_skill = json.dumps({"section": "skill"})
    res_skill = json.loads(
        asyncio.run(
            load_nature_figure_guide.on_invoke_tool(
                ToolContext(context=state, tool_name="load_nature_figure_guide", tool_call_id="nf_s", tool_arguments=args_skill),
                args_skill,
            )
        )
    )
    assert res_skill["status"] == "ok" and res_skill["ref_id"] == "skill" and res_skill["layer"] == "L2_core"
    assert "svg.fonttype" in res_skill["content"]
    assert "skill" in state.loaded_nature_figure_refs
    l1_after = ill.instructions(ctx_wrap, ill)  # type: ignore[misc]
    assert "`skill`(核心正文/五点契约/QA)[已读]" in l1_after

    args_api = json.dumps({"section": "api"})
    res_api = json.loads(
        asyncio.run(
            load_nature_figure_guide.on_invoke_tool(
                ToolContext(context=state, tool_name="load_nature_figure_guide", tool_call_id="nf_a", tool_arguments=args_api),
                args_api,
            )
        )
    )
    assert res_api["status"] == "ok" and res_api["ref_id"] == "api"
    assert "PALETTE_NMI_PASTEL" in res_api["content"]

    args_mp = json.dumps({"section": "多面板"})
    res_mp = json.loads(
        asyncio.run(
            load_nature_figure_guide.on_invoke_tool(
                ToolContext(context=state, tool_name="load_nature_figure_guide", tool_call_id="nf_m", tool_arguments=args_mp),
                args_mp,
            )
        )
    )
    assert res_mp["status"] == "ok" and res_mp["ref_id"] == "multipanel"

    # 4. 校验 plot_control_trajectories 不传风格时默认即 Nature-Figure 风格，且输出可编辑 SVG + PDF + PNG
    t = np.linspace(0.0, 2.5, 60)
    x = np.column_stack([np.exp(-0.7 * t) * np.cos(2.0 * t), -0.5 * np.exp(-0.5 * t) * np.sin(2.0 * t)])
    inline_data = json.dumps({"t": t.tolist(), "x": x.tolist()})
    set_default_control_plots_root(tmp_path / "nf_ctrl_out")
    try:
        args_def = json.dumps(
            {
                "plot_type": "state_trajectory",
                "out_name": "default_nature_state",
                "data_json": inline_data,
                "title": "Default Nature Style State Evolution",
            }
        )
        res_def = json.loads(
            asyncio.run(
                plot_control_trajectories.on_invoke_tool(
                    ToolContext(context=state, tool_name="plot_control_trajectories", tool_call_id="nf_c", tool_arguments=args_def),
                    args_def,
                )
            )
        )
        assert res_def["status"] == "ok"
        assert res_def["stats"]["journal_style"] == "nature"
        svg_file = Path(res_def["svg_path"])
        pdf_file = Path(res_def["pdf_path"])
        assert svg_file.is_file() and pdf_file.is_file()
        assert "<text" in svg_file.read_text(encoding="utf-8", errors="replace")
    finally:
        set_default_control_plots_root(None)

    # 5. 校验沙盒可直接 import 内置 figure_safety 与 audit_panel_alignment，产出双面板对齐图并通过 L4 确定性审计
    custom_code = """
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from figure_safety import interp_monotone, label_y_above
from audit_panel_alignment import require_matplotlib_panel_alignment

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "font.size": 8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
})

x = np.linspace(0.0, 4.0, 40)
y1 = np.exp(-0.6 * x)
y2 = interp_monotone(x, x[::-1], (0.8 * np.exp(-0.4 * x))[::-1])

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.8), constrained_layout=True)
ax1.plot(x, y1, color="#0F4D92", lw=1.8, label="Proposed")
ax1.plot(x, y2, color="#767676", lw=1.4, ls="--", label="Baseline")
ax1.set_xlabel("Time (s)")
ax1.set_ylabel("State norm")
ax1.set_title("a  Convergence", loc="left", fontweight="bold")
ax1.legend(loc="upper right")

cats = ["LQR", "MPC", "Proposed"]
vals = [0.62, 0.78, 0.94]
ax2.bar(cats, vals, color=["#CFCECE", "#7884B4", "#0F4D92"], width=0.55)
ax2.set_ylim(0, label_y_above(vals, pad_fraction=0.18))
ax2.set_ylabel("Success rate")
ax2.set_title("b  Success comparison", loc="left", fontweight="bold")

require_matplotlib_panel_alignment(
    fig,
    json_out=str(OUT_DIR / "nature_two_panel.alignment.json"),
    tolerance_pt=1.5,
    gutter_tolerance_pt=1.5,
    strict=True,
)
fig.savefig(OUT_DIR / "nature_two_panel.svg")
fig.savefig(OUT_DIR / "nature_two_panel.pdf")
fig.savefig(OUT_DIR / "nature_two_panel.png", dpi=300)
plt.close(fig)
print("ALIGNED_OK")
"""
    exec_res = execute_python_analysis(
        custom_code,
        workspace_root=tmp_path,
        runs_dir=tmp_path / "runs",
    )
    assert exec_res["status"] == "ok", exec_res
    assert "ALIGNED_OK" in exec_res["stdout"]
    pdfs = [p for p in exec_res["vector_figure_files"] if p.endswith("nature_two_panel.pdf")]
    svgs = [p for p in exec_res["vector_figure_files"] if p.endswith("nature_two_panel.svg")]
    assert len(pdfs) == 1 and len(svgs) == 1
    assert "<text" in Path(svgs[0]).read_text(encoding="utf-8", errors="replace")

    src_copy = tmp_path / "nature_two_panel_src.py"
    src_copy.write_text(custom_code, encoding="utf-8")
    qa_args = json.dumps({"pdf_path": pdfs[0], "source_py_path": str(src_copy), "minimum_pt": 5.0})
    qa_res = json.loads(
        asyncio.run(
            audit_nature_figure.on_invoke_tool(
                ToolContext(context=state, tool_name="audit_nature_figure", tool_call_id="nf_qa", tool_arguments=qa_args),
                qa_args,
            )
        )
    )
    assert qa_res["status"] == "ok" and qa_res["overall_passed"] is True, qa_res

    # 6. 负例验毒：故意构造低于 5 pt 极小字体与文本重叠 PDF -> 确定性审计必须拦截 FAIL
    import matplotlib.pyplot as plt

    bad_pdf = tmp_path / "bad_tiny_collision.pdf"
    fig_bad, ax_bad = plt.subplots(figsize=(3.5, 2.5))
    ax_bad.plot([0, 1], [0, 1])
    ax_bad.text(0.5, 0.5, "Tiny colliding text A", fontsize=3.2)
    ax_bad.text(0.5, 0.5, "Tiny colliding text B", fontsize=3.2)
    fig_bad.savefig(bad_pdf)
    plt.close(fig_bad)

    bad_qa = run_nature_figure_audit(pdf_path=str(bad_pdf), minimum_pt=5.0)
    assert bad_qa["overall_passed"] is False
    assert any("PDF 字号底线 FAIL" in msg for msg in bad_qa["blocking_issues"])
    assert any("几何碰撞 FAIL" in msg for msg in bad_qa["blocking_issues"])
