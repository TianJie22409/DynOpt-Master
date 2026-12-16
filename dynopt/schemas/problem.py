"""科研问题建模、符号推导与求解路由相关的 Pydantic 数据契约。

对应 README 第 5.2 节的 4 个核心模型：
    1. BoxConstraint      —— 单个变量的上下界约束
    2. ProblemSpec        —— 跨 6 大领域统一的标准科研问题规范书
    3. SymbolicDerivation —— SymPy 推导出的 Hamiltonian / 伴随 / HJB-HJI / Itô / FPK 方程
    4. RoutingPlan        —— 求解器范式选择与降级路线图
"""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field, model_validator


class BoxConstraint(BaseModel):
    """单个标量变量（状态、控制或干扰）的盒式区间约束：`lower <= var_name <= upper`。"""

    var_name: str = Field(description="变量符号名称，如 x1、u、d")
    lower: Optional[float] = Field(default=None, description="下界；None 表示无下界")
    upper: Optional[float] = Field(default=None, description="上界；None 表示无上界")

    @model_validator(mode="after")
    def _validate_bounds_order(self) -> BoxConstraint:
        if self.lower is not None and self.upper is not None and self.lower > self.upper:
            raise ValueError(
                f"变量 '{self.var_name}' 的约束下界 ({self.lower}) 不能大于上界 ({self.upper})"
            )
        return self


class ProblemSpec(BaseModel):
    """跨领域统一科研问题规范书（Stage 1 Formulator 输出的标准交接单）。

    数学约定（严格遵守 README 第 5.1 节）：
        - 全局极小化代价，二次型默认采用标准形式，权重显式写在表达式中；
        - 控制者 u 极小化代价，干扰/对手 d 极大化代价；
        - 所有数学表达式均为 SymPy 可解析字符串（如 '0.5*(x1**2 + u**2)'）。
    """

    problem_id: str = Field(description="问题唯一标识，如 L1-01 或 user_lqr_01")
    title: str = Field(description="问题中文或英文标题")
    problem_type: Literal[
        "optimal_control",
        "zero_sum_game",
        "pde_control",
        "stochastic_control",
        "mean_field_game",
    ] = Field(description="问题所属物理/控制领域分类")
    horizon_type: Literal["finite", "infinite", "free_final_time"] = Field(
        description="时域类型：有限时域、无穷时域或自由终端时间"
    )
    time_span: Optional[tuple[float, float]] = Field(
        default=None,
        description="有限时域时间区间 (t0, T)；无穷时域或自由终时可为 None",
    )
    state_vars: list[str] = Field(description="状态变量列表，如 ['x1', 'x2'] 或 PDE 场变量 ['y']")
    spatial_vars: list[str] = Field(
        default_factory=list,
        description="PDE 空间变量列表，如 ['xi1', 'xi2']",
    )
    control_vars: list[str] = Field(description="极小化控制变量列表，如 ['u'] 或 ['u1', 'u2']")
    disturbance_vars: list[str] = Field(
        default_factory=list,
        description="双人零和博弈中的极大化干扰/逃逸变量列表，单人控制为空",
    )
    parameters: dict[str, float] = Field(
        default_factory=dict,
        description="已知数值参数字典，如 {'q': 1.0, 'r': 0.5, 'mu': 1.0}",
    )
    dynamics_exprs: list[str] = Field(
        description="SymPy 可解析的 ODE / PDE / SDE 漂移项表达式列表，顺序与 state_vars 一一对应"
    )
    diffusion_exprs: list[str] = Field(
        default_factory=list,
        description=(
            "SDE 扩散矩阵 sigma 或 MFG 噪声强度 nu 表达式。"
            "标量/对角扩散可直接传每维元素列表（如 ['sigma'] 或 ['s1', 's2']）；"
            "多维矩阵可按行展平（长度 n_x * n_w）或传单元素标量噪声 nu（MFG）"
        ),
    )
    boundary_conditions: list[str] = Field(
        default_factory=list,
        description="PDE 边界条件与边界控制表达式列表",
    )
    initial_density_expr: Optional[str] = Field(
        default=None,
        description="MFG 初始群体分布表达式 m_0(x)",
    )
    mean_field_coupling_expr: Optional[str] = Field(
        default=None,
        description="MFG 拥挤/交互耦合项 F(x, m)（将自动纳入运行代价或 HJB）",
    )
    parameter_family: dict[str, tuple[float, float]] = Field(
        default_factory=dict,
        description="神经算子多场景参数区间，如 {'gamma': (1.2, 5.0)}",
    )
    input_function_family: Optional[str] = Field(
        default=None,
        description="神经算子输入函数族描述（如 GRF 初始分布或边界轮廓族）",
    )
    running_cost_expr: str = Field(
        description="运行代价表达式 L(x, u, d, t)（权重显式写出，如标准二次型 '0.5*(x1**2 + u**2)'）"
    )
    terminal_cost_expr: str = Field(
        default="0",
        description="终端代价表达式 Phi(x(T)) 或 G(x, m(T))",
    )
    initial_state: list[float] = Field(
        default_factory=list,
        description="初始状态数值向量 x(0)",
    )
    terminal_state_constraints: dict[str, Optional[float]] = Field(
        default_factory=dict,
        description="终端状态约束字典：指定数值表示固定终端，None 表示自由终端",
    )
    state_domain: list[BoxConstraint] = Field(
        default_factory=list,
        description="状态空间求解/采样区域盒式边界",
    )
    control_bounds: list[BoxConstraint] = Field(
        default_factory=list,
        description="控制输入饱和约束，如 |u| <= u_max",
    )
    disturbance_bounds: list[BoxConstraint] = Field(
        default_factory=list,
        description="博弈干扰输入约束",
    )
    physical_assumptions: list[str] = Field(
        default_factory=list,
        description="问题建模隐含的物理或数学假设清单",
    )
    literature_citations: list[str] = Field(
        default_factory=list,
        description="RAG 检索命中的文献溯源标签",
    )
    is_autonomous: bool = Field(default=True, description="动力学与代价是否不显含时间 t")
    is_linear_quadratic: bool = Field(default=False, description="是否为线性-二次型（LQ）结构")
    is_well_posed: bool = Field(
        default=True,
        description="问题是否良定；若信息缺失应标 False 并在 missing_info 说明，禁止编造参数",
    )
    missing_info: list[str] = Field(
        default_factory=list,
        description="当 is_well_posed=False 时，列出缺失的关键参数或条件",
    )

    @model_validator(mode="after")
    def _validate_consistency(self) -> ProblemSpec:
        if self.time_span is not None and self.time_span[1] <= self.time_span[0]:
            raise ValueError(
                f"时间区间 time_span={self.time_span} 不合法，必须满足终时大于初时 (T > t0)"
            )
        # 仅在问题声明为良定时检查状态维数与动力学方程个数一致
        if self.is_well_posed and len(self.state_vars) != len(self.dynamics_exprs):
            raise ValueError(
                f"状态变量个数 ({len(self.state_vars)}) 与动力学方程个数 ({len(self.dynamics_exprs)}) 必须一致"
            )
        return self


class SymbolicDerivation(BaseModel):
    """SymPy 符号推演引擎输出的精确理论方程契约（彻底杜绝大模型手推正负号幻觉）。"""

    hamiltonian_expr: str = Field(description="Hamiltonian 表达式 H = L + lam^T * f")
    costate_vars: list[str] = Field(description="协态/伴随变量列表，如 ['lam_x1', 'lam_x2']")
    costate_odes: list[str] = Field(
        description="伴随方程右端项列表，对应 d(lam_i)/dt = -dH/dx_i"
    )
    optimal_control_law: list[str] = Field(
        description="极小化最优控制律 u*(x, lam, t)（若有饱和约束则带 clip 投影）"
    )
    optimal_disturbance_law: list[str] = Field(
        default_factory=list,
        description="零和博弈极大化最优干扰律 d*(x, lam, t)",
    )
    isaacs_condition_verified: Optional[bool] = Field(
        default=None,
        description="双人零和博弈 Isaacs 鞍点条件验证结果（单人控制为 None）",
    )
    hjb_or_hji_pde_expr: str = Field(
        description="完整的 HJB / HJI / Stochastic HJB / MFG-HJB 偏微分方程（= 0 形式）"
    )
    adjoint_pde_expr: Optional[str] = Field(
        default=None,
        description="PDE 边界/分布控制逆向伴随方程（= 0 形式）",
    )
    ito_diffusion_term: Optional[str] = Field(
        default=None,
        description="随机最优控制 Itô 二阶扩散项 1/2 * Tr(sigma * sigma^T * Hessian(V)) 或 BSDE 生成元",
    )
    fpk_pde_expr: Optional[str] = Field(
        default=None,
        description="平均场博弈（MFG）前向 Fokker-Planck-Kolmogorov 方程（= 0 形式）",
    )
    transversality_conditions: list[str] = Field(
        description="终端横截条件或边界最优性条件列表"
    )
    sympy_check_passed: bool = Field(
        description="SymPy 符号一致性校验是否全部通过（正负号、驻点、Itô/FPK 符号）"
    )
    derivation_notes: list[str] = Field(
        default_factory=list,
        description="推导过程附注（如二阶凸凹性校验、控制饱和投影说明、算子约定提醒）",
    )


class RoutingPlan(BaseModel):
    """求解范式路由计划（决定优先使用哪套极简白盒模板及失败时的降级序列）。"""

    primary_paradigm: Literal[
        "lqr_riccati",
        "bvp_pmp",
        "direct_collocation",
        "pinn_hjb_hji",
        "rl_self_play",
        "pde_adjoint_collocation",
        "pinn_pde_control",
        "deep_bsde",
        "pinn_stochastic_hjb",
        "mfg_hjb_fpk_pinn",
        "mfg_fictitious_play_rl",
        "pi_deeponet",
        "pi_fno",
        "piol_coupled",
    ] = Field(description="首选数值/SciML 求解范式")
    baseline_paradigm: Optional[
        Literal[
            "lqr_riccati",
            "bvp_pmp",
            "direct_collocation",
            "pde_adjoint_collocation",
            "none",
        ]
    ] = Field(default=None, description="对照验证用的经典高精度基准范式")
    fallback_sequence: list[str] = Field(
        description="主范式失败或 Debugger 触发降级时的备选求解范式队列"
    )
    template_ids: list[str] = Field(
        description="对应调用的 templates/ 白盒模板文件名列表"
    )
    rationale: str = Field(description="选择该求解范式与降级路径的数学/工程依据")
