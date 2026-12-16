"""六维确定性校验指标、诊断报告与最终科研分析报告的 Pydantic 数据契约。

对应 README 第 5.2 节的 3 个核心模型：
    5. VerificationMetrics —— 跨 6 维物理/随机/博弈/算子校验指标集合
    6. VerificationReport  —— 确定性校验器硬门禁裁决与 E0-E5 错误归因
    7. ResearchReport      —— Analyst 生成的带溯源科研结论（接受 OutputGuardrail 硬核验）
"""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field


class VerificationMetrics(BaseModel):
    """六维确定性校验引擎产出的全部量化数值指标（零 LLM 主观打分）。"""

    ode_rollout_max_error: Optional[float] = Field(
        default=None, description="独立 DOP853 闭环前向积分最大轨迹误差"
    )
    terminal_bc_error: Optional[float] = Field(
        default=None, description="终端状态/边界条件误差"
    )
    control_violation_max: float = Field(
        default=0.0, description="控制或状态约束最大越界量（合法时应为 0）"
    )
    hamiltonian_drift_max: Optional[float] = Field(
        default=None, description="自治系统 Hamiltonian 守恒相对漂移"
    )
    pde_residual_l2: Optional[float] = Field(
        default=None, description="独立测试集 HJB / HJI / SHJB / PDE 相对 L2 残差"
    )
    pde_residual_linf: Optional[float] = Field(
        default=None, description="独立测试集相对 L_inf 最大残差"
    )
    adjoint_kkt_residual: Optional[float] = Field(
        default=None, description="PDE 边界/分布控制状态+伴随 KKT 系统残差"
    )
    bsde_terminal_mse: Optional[float] = Field(
        default=None, description="Deep BSDE 终端鞅匹配误差 E|Y_T - Phi(X_T)|^2"
    )
    fpk_residual_l2: Optional[float] = Field(
        default=None, description="MFG 前向 Fokker-Planck-Kolmogorov 方程独立网格残差"
    )
    mfg_mass_conservation_drift: Optional[float] = Field(
        default=None, description="MFG 概率质量守恒漂移 max_t |int m(x,t)dx - 1|"
    )
    mfg_negativity_max: Optional[float] = Field(
        default=None, description="MFG 群体密度非负违约 max(0, -m(x,t))"
    )
    value_vs_baseline_rel_err: Optional[float] = Field(
        default=None, description="与解析解或经典高精度基准对比的价值函数相对误差"
    )
    closed_loop_diverged: bool = Field(
        default=False, description="独立闭环前向仿真是否发生数值发散或 NaN/Inf"
    )
    nash_exploitability_gap: Optional[float] = Field(
        default=None, description="双人零和博弈单边 Best-Response 归一化 Nash 间隙"
    )
    mfg_exploitability_gap: Optional[float] = Field(
        default=None, description="MFG 代表性个体偏离最优响应的归一化收益间隙"
    )
    operator_in_dist_rel_l2: Optional[float] = Field(
        default=None, description="神经算子在分布内未见场景上的平均相对 L2 误差"
    )
    operator_ood_rel_l2: Optional[float] = Field(
        default=None, description="神经算子在分布外或跨分辨率网格上的零样本相对 L2 误差"
    )
    operator_inference_speedup: Optional[float] = Field(
        default=None, description="神经算子相对单场景从头求解的推理加速倍数"
    )
    conjugate_point_detected: bool = Field(
        default=False, description="是否检测到 LQ 博弈共轭点或有限时间逃逸现象"
    )


class VerificationReport(BaseModel):
    """确定性六维校验器输出的硬门禁裁决单（决定进入 Analyst 还是 handoff 给 Debugger）。"""

    passed: bool = Field(description="硬门禁总判定结果：True 表示全部适用维度达标")
    failed_checks: list[str] = Field(description="未通过的校验项名称列表")
    metrics: VerificationMetrics = Field(description="本次校验实测得到的全量指标")
    error_category: Optional[
        Literal[
            "E0_RUNTIME_CRASH",
            "E1_FORMULATION",
            "E2_SYMBOLIC",
            "E3_NUMERICAL_BC",
            "E4_SCIML_COLLAPSE",
            "E5_GAME_EQUILIBRIUM",
        ]
    ] = Field(default=None, description="结构化主错误归因标签（通过时为 None）")
    diagnostic_summary: str = Field(description="供 Debugger 与人类快速定位根因的诊断摘要")
    actionable_fix_hints: list[str] = Field(description="针对错误归因的可执行修复建议列表")


class ResearchReport(BaseModel):
    """Analyst 生成的科研分析报告契约（关键数值必须接受 OutputGuardrail 确定性比对）。"""

    problem_id: str = Field(description="对应的问题唯一标识")
    verification_passed: bool = Field(description="对应求解是否通过六维硬门禁校验")
    claimed_metrics: dict[str, float] = Field(
        description="报告中引用的关键量化指标字典，供 OutputGuardrail 与真实产物逐项核对"
    )
    verified_conclusions: list[str] = Field(
        description="已由解析解或确定性六维校验严格支撑的结论"
    )
    empirical_observations: list[str] = Field(
        description="仅在当前采样初值/参数域成立的经验观察（严禁夸大为全局定理）"
    )
    limitations_and_failure_modes: list[str] = Field(
        description="方法适用边界、数值局限与潜在失效机理"
    )
    citations: list[str] = Field(description="引用的文献库溯源标识列表")
    figure_paths: list[str] = Field(description="本次生成的实验可视化图像路径列表")
    markdown_body: str = Field(description="完整 Markdown 格式科研分析正文")
