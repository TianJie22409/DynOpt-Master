"""第 10 & 11 关真机 RTX 5060 Ti CUDA 验收脚本（零 LLM Token，实跑 5 大前沿模板 + 六维硬门禁 + 自动出图）。

验收覆盖：
    1. L4 1D 热方程 Dirichlet 边界控制（Crank-Nicolson 离散伴随法）
    2. L5 10D 非线性 HJB 随机控制（Deep BSDE + Cole-Hopf 精确解析锚点对照）
    3. L6 1D 拥挤厌恶平均场博弈（耦合 HJB-FPK 守恒迎风 + 阻尼 Fictitious Play）
    4. L7-A PI-DeepONet 参数族控制算子（24 组未见参数零样本泛化 + Riccati DRE 锚点）
    5. L7-B PI-FNO 1D PDE 频域神经算子（粗网格 N=32 训练 -> 细网格 N=128 零样本跨分辨率泛化）
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dynopt.config import get_settings
from dynopt.sandbox import LocalCudaSandbox, get_templates_dir
from dynopt.schemas import BoxConstraint, ProblemSpec
from dynopt.tools.symbolic import derive_symbolic_system
from dynopt.verifiers import DeterministicVerifier


def main() -> int:
    tpl_dir = get_templates_dir()
    plot_code = (tpl_dir / "tpl_plot_report.py").read_text(encoding="utf-8")
    verifier = DeterministicVerifier()
    settings = get_settings()

    with tempfile.TemporaryDirectory(prefix="dynopt_stage10_11_") as tmp:
        sandbox = LocalCudaSandbox(runs_dir=Path(tmp), science_python=settings.science_python)
        all_passed = True

        # 1. L4 PDE 边界控制
        pde_spec = ProblemSpec(
            problem_id="L4-VERIFY",
            title="1D Heat Equation Dirichlet Boundary Control",
            problem_type="pde_control",
            horizon_type="finite",
            time_span=(0.0, 1.0),
            state_vars=["y"],
            spatial_vars=["xi1"],
            control_vars=["u"],
            parameters={"alpha": 0.15, "r": 0.05, "q_f": 10.0},
            dynamics_exprs=["alpha * y_xi1_xi1"],
            boundary_conditions=["y(0, t) = 0", "y(1, t) = u(t)"],
            running_cost_expr="0.5 * r * u**2",
            terminal_cost_expr="0.5 * q_f * y**2",
            control_bounds=[BoxConstraint(var_name="u", lower=-5.0, upper=5.0)],
        )
        pde_deriv = derive_symbolic_system(pde_spec)
        res_pde = sandbox.execute((tpl_dir / "tpl_pde_boundary_control.py").read_text(encoding="utf-8"), run_id="verify_l4_pde")
        rep_pde = verifier.verify(pde_spec, res_pde.artifacts_dir, derivation=pde_deriv)
        plot_pde = sandbox.execute(plot_code, run_id="verify_l4_pde", timeout_seconds=45.0)
        print(
            f"[1/5 L4 PDE] pass={rep_pde.passed} | pde_l2={rep_pde.metrics.pde_residual_l2:.2e} "
            f"| kkt={rep_pde.metrics.adjoint_kkt_residual:.2e} | bc={rep_pde.metrics.terminal_bc_error:.2e} "
            f"| figs={len(plot_pde.figure_files)}"
        )
        all_passed &= rep_pde.passed and len(plot_pde.figure_files) >= 1

        # 2. L5 10D Deep BSDE
        bsde_spec = ProblemSpec(
            problem_id="L5-VERIFY",
            title="10D Nonlinear HJB Deep BSDE (Cole-Hopf Benchmark)",
            problem_type="stochastic_control",
            horizon_type="finite",
            time_span=(0.0, 1.0),
            state_vars=[f"x{i}" for i in range(1, 11)],
            control_vars=[f"u{i}" for i in range(1, 11)],
            parameters={"sigma": 1.4142135623730951},
            dynamics_exprs=[f"2*u{i}" for i in range(1, 11)],
            diffusion_exprs=["sigma" for _ in range(10)],
            running_cost_expr=" + ".join(f"u{i}**2" for i in range(1, 11)),
            terminal_cost_expr="log(0.5 + 0.5*(" + " + ".join(f"x{i}**2" for i in range(1, 11)) + "))",
            initial_state=[0.0] * 10,
        )
        res_bsde = sandbox.execute((tpl_dir / "tpl_deep_bsde_shjb.py").read_text(encoding="utf-8"), run_id="verify_l5_bsde")
        rep_bsde = verifier.verify(bsde_spec, res_bsde.artifacts_dir)
        plot_bsde = sandbox.execute(plot_code, run_id="verify_l5_bsde", timeout_seconds=45.0)
        print(
            f"[2/5 L5 BSDE 10D] pass={rep_bsde.passed} | bsde_mse={rep_bsde.metrics.bsde_terminal_mse:.4f} "
            f"| rel_err={rep_bsde.metrics.value_vs_baseline_rel_err:.2%} | device={res_bsde.metrics.get('device')} "
            f"| figs={len(plot_bsde.figure_files)}"
        )
        all_passed &= rep_bsde.passed and len(plot_bsde.figure_files) >= 1

        # 3. L6 1D Congestion MFG
        mfg_spec = ProblemSpec(
            problem_id="L6-VERIFY",
            title="1D Congestion-Aversion Mean-Field Game",
            problem_type="mean_field_game",
            horizon_type="finite",
            time_span=(0.0, 1.0),
            state_vars=["x"],
            control_vars=["u"],
            parameters={"q": 0.5, "kappa": 1.2, "nu": 0.35},
            dynamics_exprs=["u"],
            diffusion_exprs=["nu"],
            mean_field_coupling_expr="kappa * m",
            running_cost_expr="0.5 * (q * x**2 + u**2)",
            terminal_cost_expr="0.5 * x**2",
        )
        mfg_deriv = derive_symbolic_system(mfg_spec)
        res_mfg = sandbox.execute((tpl_dir / "tpl_mfg_coupled_solver.py").read_text(encoding="utf-8"), run_id="verify_l6_mfg")
        rep_mfg = verifier.verify(mfg_spec, res_mfg.artifacts_dir, derivation=mfg_deriv)
        plot_mfg = sandbox.execute(plot_code, run_id="verify_l6_mfg", timeout_seconds=45.0)
        print(
            f"[3/5 L6 MFG] pass={rep_mfg.passed} | mass_drift={rep_mfg.metrics.mfg_mass_conservation_drift:.2e} "
            f"| neg={rep_mfg.metrics.mfg_negativity_max:.2e} | exploit={rep_mfg.metrics.mfg_exploitability_gap:.2%} "
            f"| hjb_l2={rep_mfg.metrics.pde_residual_l2:.3f} | fpk_l2={rep_mfg.metrics.fpk_residual_l2:.3f} "
            f"| figs={len(plot_mfg.figure_files)}"
        )
        all_passed &= rep_mfg.passed and len(plot_mfg.figure_files) >= 1

        # 4. L7-A PI-DeepONet
        don_spec = ProblemSpec(
            problem_id="L7A-VERIFY",
            title="Parameterized 1D Optimal Control PI-DeepONet",
            problem_type="optimal_control",
            horizon_type="finite",
            time_span=(0.0, 1.0),
            state_vars=["x"],
            control_vars=["u"],
            parameters={"a": -0.8, "q": 1.2, "r": 1.0},
            parameter_family={"a": (-1.5, -0.2), "q": (0.5, 2.5), "r": (0.5, 2.0)},
            dynamics_exprs=["a * x + u"],
            running_cost_expr="0.5 * (q * x**2 + r * u**2)",
            terminal_cost_expr="0.5 * x**2",
        )
        res_don = sandbox.execute((tpl_dir / "tpl_neural_operator_piol.py").read_text(encoding="utf-8"), run_id="verify_l7a_deeponet")
        rep_don = verifier.verify(don_spec, res_don.artifacts_dir)
        plot_don = sandbox.execute(plot_code, run_id="verify_l7a_deeponet", timeout_seconds=45.0)
        print(
            f"[4/5 L7-A PI-DeepONet] pass={rep_don.passed} | in_dist_l2={rep_don.metrics.operator_in_dist_rel_l2:.2%} "
            f"| ood_l2={rep_don.metrics.operator_ood_rel_l2:.2%} | speedup={rep_don.metrics.operator_inference_speedup:.1f}x "
            f"| figs={len(plot_don.figure_files)}"
        )
        all_passed &= rep_don.passed and len(plot_don.figure_files) >= 1

        # 5. L7-B PI-FNO (coarse 32 -> fine 128 zero-shot)
        fno_spec = ProblemSpec(
            problem_id="L7B-VERIFY",
            title="1D PDE Feedback Control PI-FNO (32 -> 128 Cross-Resolution)",
            problem_type="pde_control",
            horizon_type="finite",
            time_span=(0.0, 1.0),
            state_vars=["y"],
            spatial_vars=["xi1"],
            control_vars=["u"],
            parameters={"nu": 0.08, "k": 0.35},
            input_function_family="Periodic GRF initial profiles (N_coarse=32 -> N_fine=128)",
            dynamics_exprs=["nu * y_xi1_xi1 - k * y"],
            running_cost_expr="y**2 + u**2",
            terminal_cost_expr="0",
        )
        fno_code = (tpl_dir / "tpl_neural_operator_piol.py").read_text(encoding="utf-8").replace(
            'ARCH = "pi_deeponet"', 'ARCH = "pi_fno"'
        )
        res_fno = sandbox.execute(fno_code, run_id="verify_l7b_fno")
        rep_fno = verifier.verify(fno_spec, res_fno.artifacts_dir)
        plot_fno = sandbox.execute(plot_code, run_id="verify_l7b_fno", timeout_seconds=45.0)
        print(
            f"[5/5 L7-B PI-FNO 32->128] pass={rep_fno.passed} | in_dist_l2={rep_fno.metrics.operator_in_dist_rel_l2:.2%} "
            f"| cross_res_128_l2={rep_fno.metrics.operator_ood_rel_l2:.2%} | speedup={rep_fno.metrics.operator_inference_speedup:.1f}x "
            f"| figs={len(plot_fno.figure_files)}"
        )
        all_passed &= rep_fno.passed and len(plot_fno.figure_files) >= 1

        if not all_passed:
            print("DETAILS:")
            for name, r in [("PDE", rep_pde), ("BSDE", rep_bsde), ("MFG", rep_mfg), ("DeepONet", rep_don), ("FNO", rep_fno)]:
                if not r.passed:
                    print(name, json.dumps(r.model_dump(mode="json"), ensure_ascii=False))
            return 1

    print("\nALL 5 FRONTIER BENCHMARKS (L4 / L5 / L6 / L7-A / L7-B) HARD GATE PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
