"""第 4 关真实环境验收脚本 + 流式去 AI 味交互质检台（--chat）。

用法 1（一键跑通第 4 关真机验收：检验第 3 关 GPU PINN 与 LQR 产物 + 流式人类风格 MiniMax 质检）：
    D:\\anaconda3\\envs\\MyPytorch\\python.exe scripts\\check_stage4.py

用法 2（启动第 4 关流式交互质检台，边看逐字流式输出边指挥 Agent 跑沙盒并做多维硬校验）：
    D:\\anaconda3\\envs\\MyPytorch\\python.exe scripts\\check_stage4.py --chat
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

from agents import Agent

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dynopt.config import load_settings
from dynopt.llm import build_llm_model
from dynopt.sandbox import (
    LocalCudaSandbox,
    list_solver_templates,
    read_solver_template,
    run_in_cuda_sandbox,
    set_default_sandbox,
)
from dynopt.schemas import ProblemSpec
from dynopt.streaming import run_agent_streamed, with_human_style
from dynopt.tools.symbolic import derive_optimal_control_system, derive_symbolic_system
from dynopt.verifiers import (
    DeterministicVerifier,
    set_default_verifier_runs_dir,
    verify_solution_artifacts,
)

STAGE4_VERIFIER_INSTRUCTIONS = """你是 DynOpt-Master 的物理与博弈质检助手（第 4 关原型）。

工作原则：
1. 判断任何数值求解是否合格时，严禁只看 loss 凭感觉下结论，必须调用 `verify_solution_artifacts`
   执行确定性多维校验（符号核验、独立 DOP853 闭环积分、约束边界、Hamiltonian 守恒、HJB/HJI 残差与 Nash 间隙）。
2. 如果用户还没运行求解脚本，也可以先调用 `derive_optimal_control_system` 与沙盒工具跑出产物，再立刻提交给 `verify_solution_artifacts` 检验。
3. 拿到校验报告后，如实汇报通过状态、核心数值误差、失败原因分类（E2 到 E5）以及下一步建议。
"""


def build_stage4_agent(settings, model_override: str | None = None) -> Agent:
    model = build_llm_model(settings, model_name=model_override)
    return Agent(
        name="DynOptVerifierAgent",
        instructions=with_human_style(STAGE4_VERIFIER_INSTRUCTIONS),
        model=model,
        tools=[
            derive_optimal_control_system,
            list_solver_templates,
            read_solver_template,
            run_in_cuda_sandbox,
            verify_solution_artifacts,
        ],
    )


def ensure_stage3_artifacts(sandbox: LocalCudaSandbox) -> tuple[Path, Path]:
    """确保待检验的 RTX 5060 Ti PINN 与 Riccati LQR 真实产物存在（复用第 3 关产物，若缺失自动现跑）。"""
    pinn_art = sandbox.runs_dir / "stage3_pinn_gpu" / "artifacts"
    lqr_art = sandbox.runs_dir / "stage3_agent_lqr" / "artifacts"
    tpl_dir = PROJECT_ROOT / "templates"

    if not (pinn_art / "solution_artifact.npz").is_file():
        code = (tpl_dir / "tpl_pinn_hjb_hji.py").read_text(encoding="utf-8")
        sandbox.execute(code, run_id="stage3_pinn_gpu", timeout_seconds=120.0)

    if not (lqr_art / "solution_artifact.npz").is_file():
        # 运行与 PINN 完全对应的 1D LQR 基准
        lqr_code = (tpl_dir / "tpl_lqr_riccati.py").read_text(encoding="utf-8")
        patched = lqr_code.replace("T_FINAL = 5.0", "T_FINAL = 2.0").replace(
            "X0 = np.array([1.0, 0.0], dtype=float)", "X0 = np.array([1.5], dtype=float)"
        ).replace(
            "A = np.array([[0.0, 1.0], [-1.0, -0.2]], dtype=float)", "A = np.array([[-1.0]], dtype=float)"
        ).replace(
            "B1 = np.array([[0.0], [1.0]], dtype=float)", "B1 = np.array([[1.0]], dtype=float)"
        ).replace(
            "B2 = np.zeros((2, 0), dtype=float)", "B2 = np.zeros((1, 0), dtype=float)"
        ).replace(
            "Q = np.eye(2, dtype=float)", "Q = np.array([[2.0]], dtype=float)"
        ).replace(
            "S_F = np.eye(2, dtype=float)", "S_F = np.array([[1.0]], dtype=float)"
        )
        sandbox.execute(patched, run_id="stage3_agent_lqr", timeout_seconds=60.0)
    return pinn_art, lqr_art


def check_real_artifacts(sandbox: LocalCudaSandbox) -> tuple[bool, ProblemSpec, float]:
    """[1/2] 对第 3 关真机 RTX 5060 Ti PINN 与 Riccati LQR 产物执行确定性多维硬校验。"""
    print("\n[1/2] 对第 3 关真实 GPU PINN 与 Riccati 产物执行确定性校验")
    pinn_art, lqr_art = ensure_stage3_artifacts(sandbox)

    spec_1d_lqr = ProblemSpec(
        problem_id="L1-01-real",
        title="1D Finite-Horizon LQR (dx=-x+u, L=0.5*(2x^2+u^2), Phi=0.5*x^2)",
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
        is_linear_quadratic=True,
    )
    deriv = derive_symbolic_system(spec_1d_lqr)
    lqr_metrics = json.loads((lqr_art / "metrics.json").read_text(encoding="utf-8"))
    baseline_v0 = float(lqr_metrics.get("V0_analytic", 0.823832))

    verifier = DeterministicVerifier()
    rep_lqr = verifier.verify(spec_1d_lqr, lqr_art, derivation=deriv, baseline_value=baseline_v0)
    rep_pinn = verifier.verify(spec_1d_lqr, pinn_art, derivation=deriv, baseline_value=baseline_v0)

    print(
        f"  Riccati LQR 产物校验: passed={rep_lqr.passed}, "
        f"rollout_err={rep_lqr.metrics.ode_rollout_max_error:.3e}, "
        f"H_drift={rep_lqr.metrics.hamiltonian_drift_max:.3e}, "
        f"val_rel_err={rep_lqr.metrics.value_vs_baseline_rel_err:.3e}"
    )
    print(
        f"  RTX 5060 Ti PINN 产物校验: passed={rep_pinn.passed}, "
        f"rollout_err={rep_pinn.metrics.ode_rollout_max_error:.3e}, "
        f"HJB_L2={rep_pinn.metrics.pde_residual_l2:.3e}, "
        f"val_rel_err={rep_pinn.metrics.value_vs_baseline_rel_err:.3e}"
    )
    return bool(rep_lqr.passed and rep_pinn.passed), spec_1d_lqr, baseline_v0


async def check_live_streaming_agent(
    settings,
    spec: ProblemSpec,
    baseline_v0: float,
    model_override: str | None,
) -> bool:
    """[2/2] 实测 MiniMax-M4 流式输出 + 人类自然表达 + 真实调用 verify_solution_artifacts。"""
    target_model = model_override or settings.llm_model
    print(f"\n[2/2] 流式输出 + 去 AI 味表达 + 校验工具实测（模型: {target_model}）")
    agent = build_stage4_agent(settings, model_override=model_override)
    prompt = (
        "请你调用 verify_solution_artifacts 检查沙盒目录 run_id 为 `stage3_pinn_gpu` 的 GPU PINN 求解结果，"
        f"已知它对应的问题是：一维有限时域 LQR，动力学 dx/dt = -x + u，运行代价 0.5*(2*x**2 + u**2)，终端代价 0.5*x**2，"
        f"初值 x(0) = 1.5，时域 [0, 2]，解析基准代价 baseline_value = {baseline_v0:.6f}。"
        "请用自然简练的中文告诉我校验有没有通过，以及最关键的几项真实误差。"
    )
    print(f"用户提问: {prompt}")
    summary = await run_agent_streamed(
        agent,
        prompt,
        assistant_label="DynOptVerifierAgent",
    )

    called_names = [c["tool"] for c in summary.called_tools]
    has_ai_markdown = ("**" in summary.final_text) or ("——" in summary.final_text) or ("---" in summary.final_text)
    print(
        f"\n流式诊断: 收到 {summary.streamed_chunk_count} 个文本流分片, "
        f"调用工具={called_names}, 残留AI味符号={has_ai_markdown}"
    )
    return (
        summary.streamed_chunk_count > 1
        and "verify_solution_artifacts" in called_names
        and not has_ai_markdown
        and bool(summary.final_text)
    )


async def interactive_chat_loop(settings, model_override: str | None) -> int:
    """第 4 关流式交互质检对话台（自然人类表达，实时逐字打印）。"""
    target_model = model_override or settings.llm_model
    agent = build_stage4_agent(settings, model_override=model_override)
    history: list | None = None

    print(f"DynOpt-Master 第 4 关流式质检台（模型: {target_model}）")
    print("快捷命令: /runs 查看已有沙盒产物 | /reset 清空上下文 | exit 退出")

    while True:
        try:
            user_text = input("\n你: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n已退出第 4 关质检台。")
            return 0

        if not user_text:
            continue
        if user_text.lower() in {"exit", "quit", "q"}:
            print("已退出第 4 关质检台。")
            return 0
        if user_text == "/reset":
            history = None
            print("对话历史已清空。")
            continue
        if user_text == "/runs":
            runs_dir = settings.resolved_runs_dir
            items = sorted(runs_dir.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True)[:10] if runs_dir.is_dir() else []
            print(f"最近 {len(items)} 次沙盒运行目录:")
            for p in items:
                print(f"  {p.name}")
            continue

        run_input = user_text if history is None else history + [{"role": "user", "content": user_text}]
        try:
            summary = await run_agent_streamed(
                agent,
                run_input,
                assistant_label="DynOptVerifierAgent",
            )
            history = summary.input_list
        except Exception as exc:
            print(f"运行出错: {type(exc).__name__}: {exc}")


def main() -> int:
    parser = argparse.ArgumentParser(description="DynOpt-Master 第 4 关确定性校验引擎验收与流式交互台")
    parser.add_argument("--chat", action="store_true", help="启动流式交互质检对话台")
    parser.add_argument("--model", type=str, default=None, help="临时覆盖主对话模型名称")
    args = parser.parse_args()

    settings = load_settings(project_root=PROJECT_ROOT)
    sandbox = LocalCudaSandbox.from_settings(settings)
    set_default_sandbox(sandbox, templates_dir=PROJECT_ROOT / "templates")
    set_default_verifier_runs_dir(settings.resolved_runs_dir)

    if args.chat:
        return asyncio.run(interactive_chat_loop(settings, args.model))

    art_ok, spec, baseline_v0 = check_real_artifacts(sandbox)
    live_ok = asyncio.run(check_live_streaming_agent(settings, spec, baseline_v0, args.model))
    all_ok = art_ok and live_ok
    print(f"\n第 4 关真实环境验收结论: {'PASS' if all_ok else 'FAIL'}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
