"""确定性六维校验引擎主控（全 6 大领域硬门禁 + E0-E5 结构化错误归因）。

架构角色：
    本引擎充当整个 DynOpt-Master 的客观物理裁判，只认确定性数值误差与符号恒等，
    覆盖 ODE/博弈、PDE 伴随 KKT、Deep BSDE/SHJB、MFG 质量守恒与 Exploitability、
    以及 PI-DeepONet / PI-FNO 神经算子跨场景泛化，输出强类型 `VerificationReport`。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np

from dynopt.schemas import (
    ProblemSpec,
    SymbolicDerivation,
    VerificationMetrics,
    VerificationReport,
)
from dynopt.verifiers.checks import (
    check_dynamics_and_constraints,
    check_hjb_hji_residual,
    check_invariants_and_bc,
    check_mfg_coupled_equilibrium,
    check_nash_exploitability,
    check_neural_operator_generalization,
    check_pde_control_kkt,
    check_stochastic_bsde_shjb,
    check_symbolic_consistency,
    compile_problem,
    load_policy_evaluator,
)


@dataclass
class VerifierThresholds:
    """各校验维度的默认硬门禁阈值（严格对齐 README 第 6.3 节）。"""

    ode_rollout_tol: float = 1e-2
    control_violation_tol: float = 1e-5
    terminal_bc_tol: float = 1e-2
    hamiltonian_drift_tol: float = 1e-2
    pde_residual_l2_tol: float = 5e-2
    pde_kkt_tol: float = 5e-2
    pde_bc_tol: float = 5e-2
    bsde_terminal_mse_tol: float = 5e-2
    mfg_pde_l2_tol: float = 1e-1
    mfg_fpk_l2_tol: float = 1e-1
    mfg_mass_drift_tol: float = 1e-2
    mfg_negativity_tol: float = 1e-6
    mfg_exploitability_tol: float = 5e-2
    operator_in_dist_tol: float = 5e-2
    operator_ood_tol: float = 8e-2
    baseline_rel_err_tol: float = 5e-2
    nash_gap_tol: float = 5e-2


class DeterministicVerifier:
    """确定性六维科学校验主引擎（纯 Python 计算，零 LLM 主观判断）。"""

    def __init__(self, thresholds: Optional[VerifierThresholds] = None) -> None:
        self.thresholds = thresholds or VerifierThresholds()

    def verify(
        self,
        spec: ProblemSpec,
        artifacts_dir: Path | str,
        *,
        derivation: Optional[SymbolicDerivation] = None,
        baseline_value: Optional[float] = None,
    ) -> VerificationReport:
        """对指定任务产物目录 `runs/<run_id>/artifacts/` 执行全套六维确定性硬校验。"""
        art_dir = Path(artifacts_dir)
        npz_path = art_dir / "solution_artifact.npz"
        policy_path = art_dir / "policy_eval.py"
        metrics_path = art_dir / "metrics.json"

        failed_checks: list[str] = []
        diagnostics: list[str] = []
        fix_hints: list[str] = []
        metrics = VerificationMetrics()

        # 先检查产物三件套基本完整性
        metrics_json: Optional[dict[str, Any]] = None
        if metrics_path.is_file():
            try:
                metrics_json = json.loads(metrics_path.read_text(encoding="utf-8"))
            except Exception as exc:
                failed_checks.append("artifacts_metrics_json")
                diagnostics.append(f"metrics.json 解析失败: {exc}")

        if not npz_path.is_file() or not policy_path.is_file():
            missing = [p.name for p in (npz_path, policy_path) if not p.is_file()]
            return VerificationReport(
                passed=False,
                failed_checks=["artifacts_missing"],
                metrics=metrics,
                error_category="E0_RUNTIME_CRASH",
                diagnostic_summary=f"产物目录 {art_dir} 缺少标准文件: {missing}",
                actionable_fix_hints=[
                    "检查沙盒脚本是否异常退出，确保未破坏模板 # [FIXED_SOLVER_DRIVER] 中的三件套保存代码。"
                ],
            )

        with np.load(npz_path, allow_pickle=False) as raw_npz:
            npz_data = {k: raw_npz[k].copy() for k in raw_npz.files}

        # 识别是否属于神经算子或前沿领域（PDE / 随机 BSDE / MFG）
        is_operator = (
            ("operator_arch" in npz_data)
            or ("operator_in_dist_rel_l2" in npz_data)
            or bool(spec.parameter_family)
            or bool(spec.input_function_family)
        )
        is_frontier = is_operator or spec.problem_type in (
            "pde_control",
            "stochastic_control",
            "mean_field_game",
        )

        # 维度 1：符号与维度一致性（全 6 大领域均适用；神经算子仅在传入 derivation 时校验符号）
        sym_npz = {} if is_frontier else npz_data
        sym_ok, sym_errs = check_symbolic_consistency(spec, derivation, sym_npz)
        if not sym_ok:
            failed_checks.append("symbolic_consistency")
            diagnostics.extend(sym_errs)
            fix_hints.append(
                "回退 Formulator 按第 5.1 节统一极小化约定重新由 SymPy 推导伴随、Itô 二阶项与 HJB/FPK 方程。"
            )

        # 加载独立策略接口（确认标准三件套均合法可加载）
        policy_fn = None
        try:
            policy_fn = load_policy_evaluator(policy_path)
        except Exception as exc:
            failed_checks.append("policy_eval_load")
            diagnostics.append(f"加载 policy_eval.py 失败: {exc}")
            fix_hints.append("修复 policy_eval.py 导出代码，确保提供无重依赖的 eval_policy(x, t) -> (u, d)。")

        # ------------------------------------------------------------------
        # 路径 A：前沿领域专项硬校验（L4 PDE / L5 BSDE / L6 MFG / L7 PIOL）
        # ------------------------------------------------------------------
        if is_frontier:
            if is_operator:
                in_l2, ood_l2, speedup, op_pde, op_errs = check_neural_operator_generalization(
                    spec,
                    npz_data,
                    metrics_json,
                    in_dist_tol=self.thresholds.operator_in_dist_tol,
                    ood_tol=self.thresholds.operator_ood_tol,
                )
                metrics.operator_in_dist_rel_l2 = in_l2
                metrics.operator_ood_rel_l2 = ood_l2
                metrics.operator_inference_speedup = speedup
                metrics.pde_residual_l2 = op_pde
                if in_l2 is None or not np.isfinite(in_l2) or in_l2 > self.thresholds.operator_in_dist_tol:
                    failed_checks.append("operator_in_dist_generalization")
                    fix_hints.append("扩充参数/GRF 输入采样覆盖面、增大训练轮次或核对物理残差项权重，降低未见场景 L2 误差。")
                if ood_l2 is not None and (not np.isfinite(ood_l2) or ood_l2 > self.thresholds.operator_ood_tol):
                    failed_checks.append("operator_ood_generalization")
                    fix_hints.append("PI-FNO 跨分辨率失真时检查频域截断模式数 FNO_MODES 与周期填充，或补充物理频域约束。")
                if op_errs:
                    diagnostics.extend(op_errs)

            elif spec.problem_type == "pde_control":
                pde_l2, kkt_res, bc_err, ctrl_viol, diverged, pde_errs = check_pde_control_kkt(
                    spec,
                    npz_data,
                    metrics_json,
                    pde_l2_tol=self.thresholds.pde_residual_l2_tol,
                    kkt_tol=self.thresholds.pde_kkt_tol,
                    bc_tol=self.thresholds.pde_bc_tol,
                    constraint_tol=self.thresholds.control_violation_tol,
                )
                metrics.pde_residual_l2 = pde_l2
                metrics.adjoint_kkt_residual = kkt_res
                metrics.terminal_bc_error = bc_err
                metrics.control_violation_max = ctrl_viol
                metrics.closed_loop_diverged = diverged
                if diverged:
                    failed_checks.append("closed_loop_stability")
                if ctrl_viol > self.thresholds.control_violation_tol:
                    failed_checks.append("control_bounds")
                if pde_l2 is not None and (not np.isfinite(pde_l2) or pde_l2 > self.thresholds.pde_residual_l2_tol):
                    failed_checks.append("pde_state_residual")
                    fix_hints.append("PDE 离散格式不稳定或残差偏大，请加密网格或采用无条件稳定的 Crank-Nicolson 隐式格式。")
                if kkt_res is not None and (not np.isfinite(kkt_res) or kkt_res > self.thresholds.pde_kkt_tol):
                    failed_checks.append("adjoint_kkt_residual")
                    fix_hints.append("增加 L-BFGS-B 迭代步数并核对离散伴随边界耦合项梯度符号。")
                if bc_err is not None and (not np.isfinite(bc_err) or bc_err > self.thresholds.pde_bc_tol):
                    failed_checks.append("terminal_bc")
                    fix_hints.append("核对 PDE Dirichlet/Neumann 边界控制施加位置与初值相容性。")
                if pde_errs:
                    diagnostics.extend(pde_errs)

            elif spec.problem_type == "stochastic_control":
                bsde_mse, rel_err, ito_err, st_errs = check_stochastic_bsde_shjb(
                    spec,
                    derivation,
                    npz_data,
                    metrics_json,
                    baseline_value=baseline_value,
                    bsde_mse_tol=self.thresholds.bsde_terminal_mse_tol,
                    baseline_rel_tol=self.thresholds.baseline_rel_err_tol,
                )
                metrics.bsde_terminal_mse = bsde_mse
                metrics.value_vs_baseline_rel_err = rel_err
                if ito_err:
                    failed_checks.append("symbolic_consistency")
                    fix_hints.append("补齐随机 HJB 方程的 Itô 二阶扩散项 1/2*Tr(sigma*sigma^T*Hessian(V))。")
                if bsde_mse is not None and (not np.isfinite(bsde_mse) or bsde_mse > self.thresholds.bsde_terminal_mse_tol):
                    failed_checks.append("bsde_terminal_mse")
                    fix_hints.append("Deep BSDE 终端鞅误差过大：增加训练步数、批次路径数或使用对偶变量降方差。")
                if rel_err is not None and (not np.isfinite(rel_err) or rel_err > self.thresholds.baseline_rel_err_tol):
                    failed_checks.append("value_vs_baseline")
                    fix_hints.append("Y0 相对解析/Cole-Hopf 基准偏差过大：检查扩散矩阵 sigma 缩放、学习率衰减与时间离散步数。")
                if st_errs:
                    diagnostics.extend(st_errs)

            elif spec.problem_type == "mean_field_game":
                hjb_l2, fpk_l2, m_drift, neg_max, mfg_gap, diverged, mfg_errs = check_mfg_coupled_equilibrium(
                    spec,
                    npz_data,
                    metrics_json,
                    pde_l2_tol=self.thresholds.mfg_pde_l2_tol,
                    fpk_l2_tol=self.thresholds.mfg_fpk_l2_tol,
                    mass_drift_tol=self.thresholds.mfg_mass_drift_tol,
                    neg_tol=self.thresholds.mfg_negativity_tol,
                    mfg_gap_tol=self.thresholds.mfg_exploitability_tol,
                )
                metrics.pde_residual_l2 = hjb_l2
                metrics.fpk_residual_l2 = fpk_l2
                metrics.mfg_mass_conservation_drift = m_drift
                metrics.mfg_negativity_max = neg_max
                metrics.mfg_exploitability_gap = mfg_gap
                metrics.closed_loop_diverged = diverged
                if diverged:
                    failed_checks.append("closed_loop_stability")
                if neg_max is not None and neg_max > self.thresholds.mfg_negativity_tol:
                    failed_checks.append("mfg_nonnegativity")
                    fix_hints.append("MFG 密度出现负值：启用一阶守恒迎风格式或 Softmax/exp 重参数化确保 m(x,t) >= 0。")
                if m_drift is not None and m_drift > self.thresholds.mfg_mass_drift_tol:
                    failed_checks.append("mfg_mass_conservation")
                    fix_hints.append("MFG 质量漂移超标：在守恒通量推进与 Fictitious Play 混合后强制执行单位积分质量守恒。")
                if mfg_gap is not None and mfg_gap >= self.thresholds.mfg_exploitability_tol:
                    failed_checks.append("mfg_exploitability")
                    fix_hints.append("增加阻尼 Fictitious Play 迭代轮次并减小步长，降低 MFG Exploitability 间隙。")
                if hjb_l2 is not None and hjb_l2 > self.thresholds.mfg_pde_l2_tol:
                    failed_checks.append("hjb_hji_pde_residual")
                if fpk_l2 is not None and fpk_l2 > self.thresholds.mfg_fpk_l2_tol:
                    failed_checks.append("fpk_pde_residual")
                if mfg_errs:
                    diagnostics.extend(mfg_errs)

            error_category = self._classify_error(failed_checks)
            passed = len(failed_checks) == 0
            summary = (
                "全部适用六维确定性物理与算子校验项通过（Hard Gate PASS）。"
                if passed
                else f"校验未通过（归因: {error_category}），失败项 {failed_checks}。详情：{' '.join(diagnostics)}"
            )
            return VerificationReport(
                passed=passed,
                failed_checks=list(dict.fromkeys(failed_checks)),
                metrics=metrics,
                error_category=error_category,
                diagnostic_summary=summary,
                actionable_fix_hints=list(dict.fromkeys(fix_hints)),
            )

        # ------------------------------------------------------------------
        # 路径 B：经典 ODE 最优控制与双人零和微分博弈 5 维硬校验
        # ------------------------------------------------------------------
        try:
            compiled = compile_problem(spec, derivation=derivation)
        except Exception as exc:
            return VerificationReport(
                passed=False,
                failed_checks=["problem_compilation"],
                metrics=metrics,
                error_category="E1_FORMULATION",
                diagnostic_summary=f"ProblemSpec 数学表达式无法编译（请检查缺失参数或语法）: {exc}",
                actionable_fix_hints=["核对 ProblemSpec.parameters 与 dynamics_exprs/running_cost_expr 中的符号定义。"],
            )

        # 维度 2：独立 DOP853 闭环前向积分与约束检查
        rollout_x = None
        rollout_cost: Optional[float] = None
        if policy_fn is not None:
            dyn_out = check_dynamics_and_constraints(
                compiled,
                npz_data,
                policy_fn,
                rollout_tol=self.thresholds.ode_rollout_tol,
                constraint_tol=self.thresholds.control_violation_tol,
            )
            metrics.ode_rollout_max_error = dyn_out.ode_rollout_max_error
            metrics.control_violation_max = dyn_out.control_violation_max
            metrics.closed_loop_diverged = dyn_out.closed_loop_diverged
            rollout_x = dyn_out.rollout_x
            rollout_cost = dyn_out.rollout_cost

            if dyn_out.closed_loop_diverged:
                failed_checks.append("closed_loop_stability")
            if dyn_out.ode_rollout_max_error is not None and dyn_out.ode_rollout_max_error > self.thresholds.ode_rollout_tol:
                failed_checks.append("ode_rollout_consistency")
            if dyn_out.control_violation_max > self.thresholds.control_violation_tol:
                failed_checks.append("control_bounds")
            if dyn_out.errors:
                diagnostics.extend(dyn_out.errors)
                fix_hints.append("检查控制律符号、饱和投影 clip 边界与离散步长；若 BVP 发散请启用同伦延拓或降级直接配点法。")

        # 维度 3：终端边界、自治 Hamiltonian 守恒律与共轭点检测
        term_err, h_drift, conj_detected, inv_errs = check_invariants_and_bc(
            compiled,
            npz_data,
            rollout_x,
            metrics_json,
            terminal_bc_tol=self.thresholds.terminal_bc_tol,
            hamiltonian_drift_tol=self.thresholds.hamiltonian_drift_tol,
        )
        metrics.terminal_bc_error = term_err
        metrics.hamiltonian_drift_max = h_drift
        metrics.conjugate_point_detected = conj_detected
        if conj_detected:
            failed_checks.append("conjugate_point")
            fix_hints.append("已检测到 LQ 博弈共轭点，请增大干扰衰减系数 gamma 或缩短控制时域 T。")
        if term_err is not None and term_err > self.thresholds.terminal_bc_tol:
            failed_checks.append("terminal_bc")
        if h_drift is not None and h_drift > self.thresholds.hamiltonian_drift_tol:
            failed_checks.append("hamiltonian_conservation")
        if inv_errs:
            diagnostics.extend(inv_errs)

        # 维度 4：独立测试集 HJB/HJI 残差与零值塌缩防线
        rel_l2, rel_linf, collapsed, pde_errs = check_hjb_hji_residual(
            compiled,
            npz_data,
            pde_l2_tol=self.thresholds.pde_residual_l2_tol,
        )
        metrics.pde_residual_l2 = rel_l2
        metrics.pde_residual_linf = rel_linf
        if collapsed:
            failed_checks.append("pinn_zero_collapse")
            fix_hints.append("PINN 发生零值塌缩：开启硬边界 Ansatz V = Phi(x) + (T-t)*N(x,t) 与逆向因果时间加权。")
        if rel_l2 is not None and rel_l2 > self.thresholds.pde_residual_l2_tol:
            failed_checks.append("hjb_hji_pde_residual")
            fix_hints.append("提高 PINN 训练轮次或配点数，启用 RAD 自适应残差重采样或递减人工粘性项。")
        if pde_errs:
            diagnostics.extend(pde_errs)

        # 基准价值函数对照（如提供解析解或高精度经典基准）
        if baseline_value is not None and rollout_cost is not None and np.isfinite(rollout_cost):
            rel_err = abs(rollout_cost - float(baseline_value)) / (abs(float(baseline_value)) + 1e-6)
            metrics.value_vs_baseline_rel_err = float(rel_err)
            if rel_err > self.thresholds.baseline_rel_err_tol:
                failed_checks.append("value_vs_baseline")
                diagnostics.append(
                    f"独立闭环代价 {rollout_cost:.6f} 相对基准值 {baseline_value:.6f} 误差 {rel_err:.2%} 超过阈值 {self.thresholds.baseline_rel_err_tol:.0%}。"
                )

        # 维度 5：双人零和博弈 Best-Response 攻防检验（Nash 间隙）
        if policy_fn is not None and not metrics.closed_loop_diverged and not conj_detected:
            nash_gap, nash_errs = check_nash_exploitability(
                compiled,
                npz_data,
                policy_fn,
                nash_gap_tol=self.thresholds.nash_gap_tol,
            )
            metrics.nash_exploitability_gap = nash_gap
            if nash_gap is not None and nash_gap >= self.thresholds.nash_gap_tol:
                failed_checks.append("nash_exploitability")
                diagnostics.extend(nash_errs)
                fix_hints.append("双人零和博弈未达鞍点均衡：请检查控制/干扰极值符号，或对 Self-Play 增加交替最佳响应轮次与历史策略池。")

        # 按根因优先级确定主错误归因标签（E0 / E2 / E4 / E3 / E5）
        error_category = self._classify_error(failed_checks)
        passed = len(failed_checks) == 0
        summary = (
            "全部适用确定性物理与博弈校验项通过（Hard Gate PASS）。"
            if passed
            else f"校验未通过（归因: {error_category}），失败项 {failed_checks}。详情：{' '.join(diagnostics)}"
        )

        return VerificationReport(
            passed=passed,
            failed_checks=list(dict.fromkeys(failed_checks)),
            metrics=metrics,
            error_category=error_category,
            diagnostic_summary=summary,
            actionable_fix_hints=list(dict.fromkeys(fix_hints)),
        )

    @staticmethod
    def _classify_error(failed_checks: list[str]) -> Optional[str]:
        if not failed_checks:
            return None
        fc = set(failed_checks)
        if "symbolic_consistency" in fc:
            return "E2_SYMBOLIC"
        if "policy_eval_load" in fc or "artifacts_metrics_json" in fc or "artifacts_missing" in fc:
            return "E0_RUNTIME_CRASH"
        # 零值塌缩、BSDE 鞅发散或神经算子泛化失败属于最明确的 SciML 训练失效，归因 E4
        if fc & {
            "pinn_zero_collapse",
            "bsde_terminal_mse",
            "operator_in_dist_generalization",
            "operator_ood_generalization",
        }:
            return "E4_SCIML_COLLAPSE"
        # MFG 负密度、质量漂移或博弈/MFG Exploitability 失衡归因 E5
        if fc & {
            "nash_exploitability",
            "mfg_nonnegativity",
            "mfg_mass_conservation",
            "mfg_exploitability",
        }:
            return "E5_GAME_EQUILIBRIUM"
        # 控制越界、闭环发散、终端/动力学失配、PDE 离散边界或共轭点归因 E3
        if fc & {
            "control_bounds",
            "closed_loop_stability",
            "ode_rollout_consistency",
            "terminal_bc",
            "conjugate_point",
            "hamiltonian_conservation",
            "pde_state_residual",
            "adjoint_kkt_residual",
        }:
            return "E3_NUMERICAL_BC"
        if fc & {"hjb_hji_pde_residual", "fpk_pde_residual", "value_vs_baseline"}:
            return "E4_SCIML_COLLAPSE"
        return "E3_NUMERICAL_BC"
