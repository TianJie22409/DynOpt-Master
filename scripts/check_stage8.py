"""第 8 关真实环境联调验收脚本：Illustrator（MiniMax-M4 + 零拷贝 dl_framework + 原生 OMML + PowerPoint COM 多轮精修）。"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dynopt.agents import build_research_team
from dynopt.config import load_settings
from dynopt.context import RunState
from dynopt.runner import render_event_to_console, stream_agent_turn
from dynopt.schemas import ProblemSpec, RoutingPlan, VerificationMetrics, VerificationReport
from dynopt.tools.diagram import get_dl_framework_dir, parse_dl_framework_catalog
from dynopt.tools.symbolic import derive_symbolic_system
from dynopt.tracing import enable_local_jsonl_tracing


def _dir_snapshot(root: Path) -> dict[str, int]:
    return {str(p): p.stat().st_mtime_ns for p in root.rglob("*") if p.is_file()}


async def main() -> None:
    settings = load_settings(project_root=PROJECT_ROOT)
    tracer = enable_local_jsonl_tracing(settings)
    print(f"已启用本地 JSONL 轨迹落盘：{tracer.current_log_path}")

    dl_dir = get_dl_framework_dir()
    catalog = parse_dl_framework_catalog(dl_dir)
    assert len(catalog) >= 11, f"期望发现至少 11 套上游 dl_framework 模板，实际仅 {len(catalog)}"
    print(f"[通过] 零拷贝热发现 {len(catalog)} 套 dl_framework 模板（目录：{dl_dir}）。")

    before_snap = _dir_snapshot(dl_dir / "script")

    # 构造一份已通过确定性校验的真实 PINN-HJB 科研 RunState（真实 SymPy 推导）
    spec = ProblemSpec(
        problem_id="stage8_pinn_hjb",
        title="1D Nonlinear HJB PINN with Hard Boundary Ansatz",
        problem_type="optimal_control",
        horizon_type="finite",
        time_span=(0.0, 2.0),
        state_vars=["x"],
        control_vars=["u"],
        dynamics_exprs=["-x + u"],
        running_cost_expr="0.5*(2*x**2 + u**2)",
        terminal_cost_expr="0.5*x**2",
        initial_state=[1.5],
        is_autonomous=True,
    )
    deriv = derive_symbolic_system(spec)
    state = RunState(
        run_id="stage8_live_pinn_hjb",
        user_prompt="基于刚验证通过的 PINN-HJB 求解流程绘制顶刊级方法总览框架图",
        problem_spec=spec,
        symbolic_derivation=deriv,
        routing_plan=RoutingPlan(
            primary_paradigm="pinn_hjb_hji",
            baseline_paradigm="lqr_riccati",
            fallback_sequence=["direct_collocation"],
            template_ids=["tpl_pinn_hjb_hji.py"],
            rationale="PINN HJB 求解",
        ),
        verification_report=VerificationReport(
            passed=True,
            failed_checks=[],
            metrics=VerificationMetrics(ode_rollout_max_error=6.34e-4, pde_residual_l2=2.64e-3),
            diagnostic_summary="Hard Gate PASS",
            actionable_fix_hints=[],
        ),
    )

    team = build_research_team(settings=settings)
    history = None

    # ---------------- 第 1 轮：完整读架构 -> 选模板 -> 读规范 -> 写 OMML 脚本 -> 体检 -> 导出 PNG ----------------
    print("\n================ [第 1 轮] MiniMax-M4 Illustrator 首版框架图生成与 XML/PNG 双闭环 ================")
    prompt_r1 = (
        "请基于当前 RunState 中的 PINN-HJB 求解流程，快速产出首版方法总览框架图（不用等我确认模板，也不要过度心算坐标）：\n"
        "1. 调用 `read_research_architecture`、`list_framework_templates` 和 `load_framework_spec('parallel_pinn_adaptive_loss')`；\n"
        "2. 直接套用速查表里的三区坐标写一个 50-70 行的 `framework_primitives` 脚本（左区状态与 HJB 方程、中区 PINN 与最优控制律、右区自适应损失与 Hard Gate），"
        "含 2 个原生 OMML 公式（`fp.add_rich_box(..., parts=[('math', omml_str)])`）和 2 根主流程箭头，保存为 `pinn_hjb_v1.pptx` 并调 `run_diagram_script`；\n"
        "3. 调 `audit_framework_pptx(pptx_path, require_omml=True)`（如有告警再按报告修正）和 `render_pptx_to_png(pptx_path, export_pdf=True)`，完成后简短汇报文件路径。"
    )
    bag1: dict = {"inline_text": False}
    reply_r1 = ""
    async for ev in stream_agent_turn(team.illustrator, prompt_r1, run_state=state, max_turns=12):
        render_event_to_console(ev, state_bag=bag1)
        if ev.event_type == "done":
            reply_r1 = ev.content
            history = ev.metadata.get("input_list")

    assert state.diagram_plan is not None and state.diagram_plan.template_id == "parallel_pinn_adaptive_loss"
    assert "parallel_pinn_adaptive_loss" in state.loaded_framework_specs, "未调用 load_framework_spec 阅读规范"
    assert state.latest_diagram_audit is not None, "未执行 audit_framework_pptx"
    assert state.latest_diagram_audit.xml_audit_passed is True, f"首版 XML 体检未通过: {state.latest_diagram_audit.model_dump()}"
    assert state.latest_diagram_audit.omml_math_count >= 1, "首版缺少原生 OMML 数学公式"
    assert state.latest_diagram_audit.png_path and Path(state.latest_diagram_audit.png_path).is_file(), "未导出首版 PNG"
    assert "**" not in reply_r1 and "——" not in reply_r1, f"回复含 AI 味符号: {reply_r1}"
    print(
        f"  [第 1 轮通过] PPTX={state.latest_diagram_audit.pptx_path}, "
        f"OMML块={state.latest_diagram_audit.omml_math_count}, PNG={state.latest_diagram_audit.png_path}"
    )

    # ---------------- 第 2 轮：多轮对话精修迭代 ----------------
    print("\n================ [第 2 轮] 多轮交互精修与二次体检导出 ================")
    prompt_r2 = (
        "第一版整体很好，请做一轮精修：在图右侧验证区把标题改成 `Hard Gate: DOP853 + HJB L2 <= 3e-3`，"
        "另存为新文件名 `pinn_hjb_v2.pptx`，重新跑 `run_diagram_script`、`audit_framework_pptx(require_omml=True)` 和 `render_pptx_to_png`，"
        "确认全部体检通过后汇报新版文件路径。"
    )
    bag2: dict = {"inline_text": False}
    reply_r2 = ""
    r2_input = (history or []) + [{"role": "user", "content": prompt_r2}]
    async for ev in stream_agent_turn(team.illustrator, r2_input, run_state=state, max_turns=10):
        render_event_to_console(ev, state_bag=bag2)
        if ev.event_type == "done":
            reply_r2 = ev.content

    assert state.latest_diagram_audit is not None
    assert state.latest_diagram_audit.iteration_round >= 2
    assert "v2" in Path(state.latest_diagram_audit.pptx_path).name.lower()
    assert state.latest_diagram_audit.xml_audit_passed is True, f"第 2 轮体检未通过: {state.latest_diagram_audit.model_dump()}"
    assert state.latest_diagram_audit.omml_math_count >= 1
    assert state.latest_diagram_audit.png_path and Path(state.latest_diagram_audit.png_path).is_file()
    assert "**" not in reply_r2 and "——" not in reply_r2

    after_snap = _dir_snapshot(dl_dir / "script")
    assert before_snap == after_snap, "检测到对只读 dl_framework 原目录产生了写入或修改！"

    print(
        f"  [第 2 轮通过] PPTX={state.latest_diagram_audit.pptx_path}, "
        f"轮次={state.latest_diagram_audit.iteration_round}, OMML块={state.latest_diagram_audit.omml_math_count}, "
        f"PNG={state.latest_diagram_audit.png_path}, 原技能库零污染。"
    )
    print("\n============================================================")
    print("第 8 关（Illustrator 学术框架图专员）真实环境联调验收全部通过。")
    print("============================================================")


if __name__ == "__main__":
    asyncio.run(main())
