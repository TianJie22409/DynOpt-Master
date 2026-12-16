# DynOpt-Master 统一数学约定规范（Unified Mathematical Conventions）

本文档是 DynOpt-Master 的数学根基规范，为全部智能体（`Formulator`、`Solver`、`DeterministicVerifier`、`Debugger`、`Analyst`、`PaperWriter`）、SymPy 符号推演引擎、白盒求解模板与确定性校验器提供唯一的一套数学约定、符号体系、跨框架映射与校验准则。

使用方式：受理常规最优控制或微分博弈任务时，优先遵守第 0 章核心约定并由 SymPy 确定性推导；涉及脉冲控制、非零和博弈、PDE 伴随控制、平均场博弈、强化学习、PINN/神经算子或航天器轨道姿态任务时，通过 `load_math_convention_section` 按需读取对应章节细则。任何偏离本文档默认约定的外部论文写法，必须在模型定义与输出中显式声明。

## 目录

- [0. 全局约定](#0-全局约定)
- [1. 符号与对象体系](#1-符号与对象体系)
- [2. 动力系统与混合系统](#2-动力系统与混合系统)
- [3. 最优控制与 PDE 伴随控制](#3-最优控制与-pde-伴随控制)
- [4. 脉冲最优控制](#4-脉冲最优控制)
- [5. 微分博弈](#5-微分博弈)
- [6. 平均场博弈与平均场控制（MFG / MFC）](#6-平均场博弈与平均场控制mfg--mfc)
- [7. 强化学习（RL）](#7-强化学习rl)
- [8. 物理信息神经网络与神经算子（PINN / PIOL）](#8-物理信息神经网络与神经算子pinn--piol)
- [9. 航天器动力学模型与坐标系](#9-航天器动力学模型与坐标系)
- [10. 应用任务谱系与方法选择矩阵](#10-应用任务谱系与方法选择矩阵)
- [11. 统一映射关系](#11-统一映射关系)
- [12. 数值求解与确定性校验规范](#12-数值求解与确定性校验规范)
- [13. 常见失效模式与修复动作](#13-常见失效模式与修复动作)
- [14. 输出与汇报规范](#14-输出与汇报规范)

---

## 0. 全局约定

### 0.1 全局极小化约定

所有代价泛函、博弈目标与时间/燃料指标一律采用全局极小化表述：

- 最优控制：极小化代价 $J$。
- 双人零和微分博弈：极小化方为控制者 $u$（Player 1），极大化方为干扰/对手 $d$（Player 2，部分文献记 $v$）。
- 多人非零和博弈：每位玩家 $i$ 各自极小化自身代价 $J_i$。
- 平均场博弈（MFG）：代表性个体在给定群体分布 $m$ 下极小化自身代价。
- 强化学习（RL）：与控制侧等价转化为极小化负累积回报 $J(\pi) = -\mathbb{E}_\pi[G_\pi]$；在 RL 算法章节中同时保留最大化回报 $G_\pi$ 的标准写法并显式标明符号对应关系。

### 0.2 代价泛函与标准二次型默认形式

一般有限时域代价泛函记为：

$$
J(u, d) = \Phi(x(T)) + \int_{t_0}^{T} L(t, x(t), u(t), d(t))\,dt
$$

二次型代价默认采用标准教科书形式（所有权重系数在 SymPy 表达式 `running_cost_expr` 与 `terminal_cost_expr` 中显式写出）。对于标准 LQR：

$$
\dot{x} = Ax + Bu, \qquad
J(u) = \frac{1}{2}x(T)^\top S_f x(T) + \frac{1}{2}\int_{t_0}^{T}\bigl(x^\top Q x + u^\top R u\bigr)\,dt
$$

其中 $Q = Q^\top \succeq 0$，$S_f = S_f^\top \succeq 0$，$R = R^\top \succ 0$。对应的 Hamiltonian、伴随变量（协态）$\lambda(t)$ 与最优控制律为：

$$
H(t, x, u, \lambda) = \frac{1}{2}\bigl(x^\top Q x + u^\top R u\bigr) + \lambda^\top (Ax + Bu)
$$

$$
u^* = -R^{-1} B^\top \lambda
$$

无穷时域稳态矩阵 $P$ 满足代数 Riccati 方程 $A^\top P + P A + Q - P B R^{-1} B^\top P = 0$（与 `scipy.linalg.solve_continuous_are(A, B, Q, R)` 完全一致），值函数与闭环最优反馈律分别为：

$$
V(x) = \frac{1}{2} x^\top P x, \qquad \lambda = \nabla_x V(x) = P x, \qquad u^*(x) = -R^{-1} B^\top P x
$$

在该默认形式下，协态 $\lambda$、值函数梯度 $\nabla_x V$ 与 $Px$ 三者严格相等，消除了多余的因子 2 换算。若具体题目或外部复现论文采用不同的显式权重（例如直接给定 $L = x^\top Q x + u^\top R u$ 或非二次代价），按原题表达式原样填入 `running_cost_expr` 与 `terminal_cost_expr`，由 SymPy 自动求导保持一致。

### 0.3 极小化与极大化的 Hamiltonian 记号（Isaacs 条件）

记 $H(t, x, u, d, \lambda) = L(t, x, u, d) + \lambda^\top f(t, x, u, d)$ 为极小化语义 Hamiltonian。当双人零和博弈满足 Isaacs 鞍点条件：

$$
H^*(t, x, \lambda) = \min_{u \in \mathcal{U}} \max_{d \in \mathcal{D}} H(t, x, u, d, \lambda) = \max_{d \in \mathcal{D}} \min_{u \in \mathcal{U}} H(t, x, u, d, \lambda)
$$

时，博弈有值（上下值函数重合），HJI 方程良定；若极小化与极大化不可交换（Isaacs 条件不成立），必须在输出中显式声明上下值函数分离，不得强行宣称鞍点存在。

### 0.4 随机情形的 Itô 二阶扩散项

受控 Itô 随机微分方程（SDE）：

$$
dX_t = b(t, X_t, u_t)\,dt + \sigma(t, X_t, u_t)\,dW_t
$$

对应的二阶无穷小生成元为：

$$
\mathcal{L}^{u} V = b(t, x, u)^\top \nabla_x V + \frac{1}{2}\operatorname{Tr}\!\bigl(\sigma(t, x, u)\sigma(t, x, u)^\top \nabla_x^2 V\bigr)
= \sum_{i=1}^{n} b_i\,\partial_{x_i} V + \frac{1}{2}\sum_{i,j=1}^{n}(\sigma\sigma^\top)_{ij}\,\partial_{x_i}\partial_{x_j} V
$$

随机 HJB 方程中必须完整包含 Itô 二阶扩散项 $+\frac{1}{2}\operatorname{Tr}(\sigma\sigma^\top \nabla_x^2 V)$；该系数 $\frac{1}{2}$ 源于随机微积分 Itô 引理，属于固有数学项，严禁遗漏或改写。

### 0.5 硬约束优先于软惩罚

任何初值条件、终端条件、空间边界条件或控制盒式约束，凡可在网络结构或求解参数化中精确满足的（例如硬终端 Ansatz $V_\theta(x, t) = \Phi(x) + (T - t) N_\theta(x, t)$、投影/截断映射、守恒有限体积与 Softplus 归一化层），一律优先采用硬约束而非软惩罚项。仅在无法直接参数化时使用软惩罚，并配合自适应梯度/残差加权。

### 0.6 时域、终端条件与贴现率

- 有限时域：$t \in [t_0, T]$，$T > t_0$（默认 $t_0 = 0$）。
- 无穷时域：$t \in [0, \infty)$，代价需满足镇定性、贴现收敛或平均代价良定条件。
- 自由终端时间：需显式附加终端流形条件 $\psi(x(T), T) = 0$ 及横截条件 $H^*(T, x^*(T), \lambda^*(T)) + \partial_T \Phi(x^*(T), T) = 0$（自治且终端代价不显含 $T$ 时退化为 $H^*(T) = 0$）。
- 贴现率记号：连续控制与博弈侧统一记 $\rho \ge 0$（因子 $e^{-\rho t}$），离散 RL 侧统一记 $\gamma \in [0, 1)$；同一文档跨框架并存时须显式声明 $\gamma = e^{-\rho \Delta t}$ 的对应关系。

### 0.7 记号与数值求解默认规范

- 矩阵用大写字母（如 $A, B, Q, R, P$），向量用小写字母或下标（如 $x, u, d, \lambda$）。
- 伴随/协态记号分工：
  - 确定性 ODE / PMP 协态统一记 $\lambda(t)$（SymPy 变量名 `lam_x1` 等；部分文献记 $p(t)$）；
  - PDE 逆向伴随场统一记 $p(\xi, t)$；
  - 随机动态规划 FBSDE / Deep BSDE 对偶过程记 $(Y_t, Z_t)$，其中 $Y_t = V(X_t, t)$、$Z_t = \sigma^\top \nabla_x V(X_t, t)$；
  - 随机最大值原理（SMP）伴随过程记 $(p_t, q_t)$。
- 微分算子：梯度 $\nabla_x V$，Hessian $\nabla_x^2 V$，拉普拉斯 $\Delta V$，散度 $\nabla_x \cdot (\cdot)$。
- 数值积分默认：确定性闭环验证统一使用高精度显式 `DOP853`；刚性 ODE 或微分 Riccati 方程（DRE）使用隐式 `Radau` / `BDF`；抛物型 PDE 与耦合 HJB–FPK 扩散项优先隐式 Crank-Nicolson / 守恒迎风格式。
- 数值诚信原则：所有结论性指标必须来自确定性校验产物（`VerificationReport` / `metrics.json`），禁止口头估算或未经校验的臆测数值。

---

## 1. 符号与对象体系

### 1.1 统一对象表

| 记号 | 名称 | 类型 / 域 | 说明 |
| :--- | :--- | :--- | :--- |
| $n_x$（或 $n$） | 状态维数 | $\mathbb{N}$ | $x \in \mathbb{R}^{n_x}$ |
| $n_u$（或 $m$） | 控制维数 | $\mathbb{N}$ | $u \in \mathcal{U} \subseteq \mathbb{R}^{n_u}$ |
| $n_d$ | 干扰 / 对手维数 | $\mathbb{N}$ | $d \in \mathcal{D} \subseteq \mathbb{R}^{n_d}$（单人控制时 $n_d = 0$） |
| $x$ | 状态向量 | $\mathbb{R}^{n_x}$ | ODE / SDE 有限维状态 |
| $y(\xi, t)$ | 分布状态场 | 函数空间 | PDE 空间坐标 $\xi \in \Omega$ |
| $u$ | 连续控制 | $\mathcal{U}$ | 极小化控制者（Player 1） |
| $\upsilon_k$ / $\Delta v_k$ | 脉冲控制幅值 | $\mathcal{V}$ | 跳变时刻 $\tau_k$ 施加的瞬时冲量 |
| $d$ | 干扰 / 对手控制 | $\mathcal{D}$ | 零和博弈极大化方（Player 2） |
| $m(\cdot, t)$ | 群体概率密度 | $\mathcal{P}(\Omega)$ | MFG / MFC 分布场，满足 $m \ge 0,\;\int_\Omega m\,dx = 1$ |
| $t_0, T$ | 初始 / 终端时刻 | $\mathbb{R}$ | 有限时域默认 $[0, T]$ |
| $x_0$ | 初始状态 | $\mathbb{R}^{n_x}$ | 给定初值 |
| $L(t, x, u, d)$ | 运行代价 | $\mathbb{R}$ | 极小化语义 |
| $\Phi(x(T))$ | 终端代价 | $\mathbb{R}$ | MFG 终端记 $G(x, m(\cdot, T))$ |
| $V(t, x)$ | 值函数 | $\mathbb{R}$ | 极小化语义最优剩余代价 |
| $\lambda(t)$ | PMP 协态（伴随向量） | $\mathbb{R}^{n_x}$ | 沿最优轨满足 $\lambda(t) = \nabla_x V(t, x^*(t))$ |
| $p(\xi, t)$ | PDE 伴随场 | 函数空间 | 逆向伴随偏微分方程解 |
| $\pi$ | 策略 | $\Delta(\mathcal{A} \mid \cdot)$ | RL 随机或确定性策略 |
| $V^\pi, Q^\pi, A^\pi$ | 状态值 / 动作值 / 优势函数 | $\mathbb{R}$ | RL 语义 |

### 1.2 状态的马尔可夫完备性原则

状态向量必须满足马尔可夫性：给定当前状态，未来演化分布与过去历史条件独立。若问题存在部分可观测（POMDP）、时滞、未知参数或非合作博弈私有信息，必须通过增广状态（信念状态、有限历史窗口、时滞堆栈、参数估计或计时器变量）显式闭合状态定义，禁止直接套用完全观测马尔可夫公式。

---

## 2. 动力系统与混合系统

### 2.1 连续动力系统

确定性系统：

$$
\dot{x}(t) = f(t, x(t), u(t), d(t)), \qquad x(t_0) = x_0
$$

随机系统（Itô SDE）：

$$
dX_t = b(t, X_t, u_t)\,dt + \sigma(t, X_t, u_t)\,dW_t, \qquad X_{t_0} = x_0
$$

二阶机械 / 航天器系统应显式降阶为一阶增广状态向量 $x = [q^\top, \dot{q}^\top]^\top$：

$$
\ddot{q} = h(t, q, \dot{q}, u) \;\Longleftrightarrow\; \frac{d}{dt}\begin{bmatrix}q \\ \dot{q}\end{bmatrix} = \begin{bmatrix}\dot{q} \\ h(t, q, \dot{q}, u)\end{bmatrix}
$$

### 2.2 混合系统（流 + 跳）

四元组定义 $\mathcal{H} = (C, D, F, G)$：

$$
\dot{x} \in F(x, u), \quad x \in C; \qquad
x^{+} \in G(x, \upsilon), \quad x \in D
$$

- $C \subseteq \mathbb{R}^{n_x}$：流集（flow set），允许连续演化的区域；
- $D \subseteq \mathbb{R}^{n_x}$：跳集（jump set），允许瞬时跃迁的触发区域；
- $F$：流映射（连续漂移）；$G$：跳映射（瞬时状态更新）。

当 $D = \emptyset$ 时退化为连续时间 ODE 系统；当 $C = \emptyset$ 时退化为纯离散时间系统。

### 2.3 周期冲量模型与计时器状态

当冲量只能在固定周期 $T_p$ 或受最小时间间隔约束触发时，必须引入计时器状态 $\tau$ 将时间触发事件编码进流集与跳集：

$$
\begin{cases}
\delta\dot{X} = A\,\delta X, \quad \dot{\tau} = 1, & (\delta X, \tau) \in C := \{\tau \le T_p\} \\[1mm]
\delta X^{+} = \delta X + B\upsilon, \quad \tau^{+} = 0, & (\delta X, \tau) \in D := \{\tau = T_p\}
\end{cases}
$$

### 2.4 脉冲系统稳定性判据

- Lyapunov 稳定：$\forall \epsilon > 0,\;\exists \delta(\epsilon) > 0$，当 $\|x(t_0)\| < \delta$ 时对一切 $t \ge t_0$ 有 $\|x(t)\| < \epsilon$。
- 渐近稳定：Lyapunov 稳定且 $\lim_{t \to \infty} x(t) = 0$。
- 预设时间稳定：Lyapunov 稳定且对给定有限时间 $T > 0$ 有 $\lim_{t \to T} x(t) = 0$。
- 线性脉冲衰减匹配判据：若存在 Lyapunov 函数满足流段 $V(t) \le e^{a(t - t_k)} V(t_k^+)$ 与跳段 $V(t_k^+) \le e^{-d} V(t_k^-)$（$d > 0$），需保证脉冲间隔与衰减率满足 $a \Delta t_k - d < 0$（或稳定流段与不稳定跳段反向平衡）。

---

## 3. 最优控制与 PDE 伴随控制

### 3.1 问题陈述

$$
\min_{u(\cdot) \in \mathcal{U}_{\text{ad}}} \quad
J(u) = \Phi(x(T)) + \int_{t_0}^{T} L(t, x(t), u(t))\,dt
$$

受制于状态方程 $\dot{x} = f(t, x, u)$、初值 $x(t_0) = x_0$、可选路径约束 $g(t, x, u) \le 0$、终端约束 $\psi(x(T), T) = 0$ 及控制盒式约束 $u_{\min} \le u \le u_{\max}$。

### 3.2 Hamiltonian 与 Pontryagin 极小值原理（PMP）

定义极小化 Hamiltonian：

$$
H(t, x, u, \lambda) = L(t, x, u) + \lambda^\top f(t, x, u)
$$

一阶必要条件给出最优状态、伴随变量（协态）与极小化条件：

$$
\begin{aligned}
\dot{x}^*(t) &= f(t, x^*(t), u^*(t)), \qquad x^*(t_0) = x_0 \\[1mm]
\dot{\lambda}^*(t) &= -\nabla_x H(t, x^*(t), u^*(t), \lambda^*(t)), \qquad \lambda^*(T) = \nabla_x \Phi(x^*(T))\;\text{（自由终端）} \\[1mm]
u^*(t) &= \arg\min_{u \in \mathcal{U}} H(t, x^*(t), u, \lambda^*(t))
\end{aligned}
$$

存在不等式路径约束 $g(t, x, u) \le 0$ 时，引入拉格朗日乘子 $\mu(t) \ge 0$ 构造增广 Hamiltonian $H_c = H + \mu^\top g$，并满足互补松弛条件 $\mu^\top g = 0$。自治系统（$f, L$ 不显含 $t$）沿最优轨严格满足 Hamiltonian 守恒律 $\frac{d}{dt} H^*(x^*(t), \lambda^*(t)) \equiv 0$。

### 3.3 动态规划与 HJB 方程

Bellman 最优性原理导出逆向偏微分方程（HJB）：

$$
\partial_t V(t, x) + \min_{u \in \mathcal{U}}\bigl\{L(t, x, u) + \nabla_x V(t, x)^\top f(t, x, u)\bigr\} = 0, \qquad V(T, x) = \Phi(x)
$$

无穷时域自治系统对应静态方程 $H^*(x, \nabla_x V(x)) = 0$ 且 $V(0) = 0$。在标准二次型控制仿射情形（$L = \frac{1}{2}(x^\top Q x + u^\top R u)$，$f = f_0(x) + B(x)u$）下，无约束最优反馈律为：

$$
u^*(t, x) = -R^{-1} B(x)^\top \nabla_x V(t, x)
$$

### 3.4 粘性解要求

一般非线性、控制饱和、状态约束、零和特征线交叉或脉冲障碍问题下，HJB/HJI 不存在经典 $C^1$ 光滑解，必须按 Crandall–Lions 粘性解（viscosity solution）框架理解与求解，避免盲目用光滑强形式在扭结区过拟合。

### 3.5 线性二次型（LQR）与 Riccati 方程

连续时间标准二次型 LQR（$J = \frac{1}{2}x(T)^\top S_f x(T) + \frac{1}{2}\int_0^T (x^\top Q x + u^\top R u)\,dt$）：

- 有限时域微分 Riccati 方程（DRE）：
  $$
  -\dot{P}(t) = A^\top P(t) + P(t)A + Q - P(t) B R^{-1} B^\top P(t), \qquad P(T) = S_f
  $$
- 无穷时域代数 Riccati 方程（ARE）：
  $$
  A^\top P + P A + Q - P B R^{-1} B^\top P = 0
  $$
  取唯一稳定化正定解 $P \succ 0$，闭环反馈律为 $u^*(x) = -K^* x$，其中连续时间最优增益 $K^* = R^{-1} B^\top P$，且 $A - B K^*$ 为 Hurwitz 稳定矩阵。
- 离散时间对比（$x_{k+1} = A_d x_k + B_d u_k$）：离散代数 Riccati 方程（DARE）对应最优增益为 $K_d^* = (R + B_d^\top P_d B_d)^{-1} B_d^\top P_d A_d$，严禁与连续时间增益混用。

### 3.6 随机最优控制（Stochastic HJB、Deep BSDE 与验证定理）

受控 Itô SDE $dX_t = b(t, X_t, u_t)\,dt + \sigma(t, X_t, u_t)\,dW_t$ 与期望代价 $J(u) = \mathbb{E}[\Phi(X_T) + \int_{t_0}^T L(t, X_t, u_t)\,dt]$ 对应二阶抛物 Stochastic HJB 方程：

$$
\partial_t V(t, x) + \min_{u \in \mathcal{U}}\left\{L(t, x, u) + \nabla_x V^\top b(t, x, u) + \frac{1}{2}\operatorname{Tr}\!\bigl(\sigma\sigma^\top \nabla_x^2 V\bigr)\right\} = 0, \qquad V(T, x) = \Phi(x)
$$

- 高维非线性 Feynman–Kac / Deep BSDE 转化（$n_x \ge 10$）：令 $Y_t = V(t, X_t)$、$Z_t = \sigma(t, X_t)^\top \nabla_x V(t, X_t)$，化为正倒向随机微分方程（FBSDE）：
  $$
  Y_t = \Phi(X_T) + \int_t^T \psi(s, X_s, Y_s, Z_s)\,ds - \int_t^T Z_s^\top dW_s
  $$
  以终端鞅匹配误差 $\mathbb{E}|Y_T - \Phi(X_T)|^2$ 驱动训练，并用独立蒙特卡洛路径或 Cole–Hopf 解析锚点校验初值 $Y_0 \approx V(0, x_0)$。
- 验证定理（充分性）：若光滑函数 $V$ 满足 Stochastic HJB 与适当增长条件，则对任意可行策略 $u$ 有：
  $$
  J(u; t, x) - V(t, x) = \mathbb{E}\!\left[\int_t^T \Bigl(H(s, X_s^u, u_s, \nabla_x V, \nabla_x^2 V) - H^*(s, X_s^u, \nabla_x V, \nabla_x^2 V)\Bigr)\,ds \;\middle|\; X_t^u = x\right] \ge 0
  $$
  在控制仿射且 $L(t, x, u) = \ell(t, x) + \frac{1}{2}\|u\|^2$、$b = f_0 + \sigma u$ 的特殊结构下，退化为逐点非负平方和恒等式：
  $$
  J(u; t, x) - J(u^*; t, x) = \mathbb{E}\!\left[\frac{1}{2}\int_t^T \|u_s - u_s^*\|^2\,ds \;\middle|\; X_t = x\right] \ge 0, \qquad u^* = -\sigma^\top \nabla_x V
  $$
  这是所有物理信息控制学习构造非负最优性损失的核心理论依据。

### 3.7 随机最大值原理（SMP / FBSDE）

在统一极小化约定下，定义随机 Hamiltonian：

$$
H(t, x, u, p, q) = L(t, x, u) + p^\top b(t, x, u) + \operatorname{Tr}\!\bigl(q^\top \sigma(t, x, u)\bigr)
$$

当控制域 $\mathcal{U}$ 为凸集时，一阶随机最大值原理（极小化形式）由耦合 FBSDE 刻画：

$$
\begin{aligned}
dX_t^* &= b(t, X_t^*, u_t^*)\,dt + \sigma(t, X_t^*, u_t^*)\,dW_t, \qquad X_{t_0}^* = x_0 \\[1mm]
dp_t^* &= -\nabla_x H(t, X_t^*, u_t^*, p_t^*, q_t^*)\,dt + q_t^*\,dW_t, \qquad p_T^* = \nabla_x \Phi(X_T^*) \\[1mm]
u_t^* &= \arg\min_{u \in \mathcal{U}} H(t, X_t^*, u, p_t^*, q_t^*)
\end{aligned}
$$

当控制域非凸且扩散项 $\sigma$ 显式依赖 $u$ 时，必须升级为 Peng 氏二阶伴随方程（含二阶伴随矩阵 $(P_t, Q_t)$）。

### 3.8 PDE 边界与分布控制（无限维状态场与伴随 KKT）

对定义在空间域 $\Omega$ 上的无限维状态场 $y(\xi, t)$：

$$
\partial_t y = \mathcal{L}[y] + B_{\text{dist}} u_{\text{dist}}(\xi, t) \;\;\text{in }\Omega \times (0, T), \qquad
\mathcal{B}[y] = u_{\text{bd}}(\xi, t) \;\;\text{on }\partial\Omega \times (0, T)
$$

典型标准二次型目标为：

$$
J(u) = \frac{1}{2}\int_\Omega Q_f\bigl(y(\xi, T) - y_{\text{tar}}(\xi)\bigr)^2 d\xi + \frac{1}{2}\int_0^T \int_\Omega Q_y (y - y_{\text{ref}})^2 d\xi\,dt + \frac{1}{2}\int_0^T R_u \|u(t)\|^2 dt
$$

通过分部积分与形式伴随算子 $\mathcal{L}^*$ 导出逆向伴随 PDE、终端条件与一阶 KKT 梯度最优性条件：

$$
-\partial_t p = \mathcal{L}^*[p] + \frac{\delta \ell}{\delta y}, \qquad p(\xi, T) = \frac{\delta \Phi}{\delta y} = Q_f\bigl(y(\xi, T) - y_{\text{tar}}(\xi)\bigr)
$$

抛物型 PDE（热传导、反应扩散、粘性 Burgers）严禁盲用显式差分触发 CFL 爆破，基准求解优先采用隐式 Crank–Nicolson 离散伴随梯度法。

### 3.9 数值求解路径对比

| 路径 | 核心特征 | 典型适用场景与模板 |
| :--- | :--- | :--- |
| 解析 / Riccati | 闭式或高精度矩阵方程 | LQR / LQ 零和博弈（`tpl_lqr_riccati.py`） |
| 间接法（PMP BVP） | 必要条件 + 同伦延拓，伴随初值敏感 | 光滑低维非线性控制（`tpl_bvp_pmp.py`） |
| 直接法（配点 NLP） | 离散化后用 SQP/内点求解，初值鲁棒 | 控制/状态硬饱和、非光滑切换（`tpl_direct_collocation.py`） |
| PDE 伴随梯度 | 隐式 Crank–Nicolson + 精确离散伴随 | 1D/2D 分布与边界控制（`tpl_pde_boundary_control.py`） |
| 动态规划 / PINN / BSDE / PIOL | 值函数全域反馈、高维采样、跨场景算子 | HJB/HJI、高维 SDE、参数/函数族泛化（`tpl_pinn_hjb_hji.py` / `tpl_deep_bsde_shjb.py` / `tpl_neural_operator_piol.py`） |
| 强化学习（RL） | 无模型仿真交互或自博弈 | 高维非线性博弈、黑箱仿真（`tpl_rl_control_game.py`） |

直接法与间接法可串联：先用直接配点法获得鲁棒初值，再喂入 PMP 间接法获取高精度最优性证书。

---

## 4. 脉冲最优控制

### 4.1 问题结构

允许状态在决策停时序列 $\{\tau_k\}_{k=1}^M$ 发生瞬时跃迁：

$$
x(\tau_k^+) = x(\tau_k^-) + g\bigl(x(\tau_k^-), \upsilon_k\bigr)
$$

总代价包含连续运行代价与冲量代价 $c(\upsilon_k)$（如化学推进速度增量 $\|\Delta v_k\|_2$ 或含固定启动成本 $c_0 + c_1 \|\upsilon_k\|$），冲量次数、触发时刻 $\tau_k$ 与冲量幅值 $\upsilon_k$ 同为优化决策变量。

### 4.2 脉冲极值原理（ICMP）

在当前值（current-value）框架下使用脉冲极值原理的前提条件：

1. 冲量成本函数 $c(\upsilon)$ 关于冲量幅值连续可微；
2. 零冲量属于容许控制集；
3. 若存在非零固定启动成本（在 $\upsilon = 0$ 处跳跃间断），经典光滑 ICMP 不直接适用，须先做等价连续化变换或转入动态规划 QVI 框架。

充分性风险提示：凹代价、固定启动成本、状态-控制耦合均会破坏凸性/凹性充分条件，可能存在多个满足必要条件的局部极值解（不同冲量次数与跳跃树结构），必须做多初值或分支候选全局比较。

### 4.3 动态规划：HJB 障碍问题与拟变分不等式（QVI）

脉冲控制与双边脉冲博弈的动态规划方程升级为带非局部障碍算子的拟变分不等式（HJBI–QVI）：

$$
\max\!\Bigl\{\min\!\Bigl\{\rho V(x) - \nabla_x V(x)^\top b(x) - L(x),\; V(x) - \mathcal{M}^{\inf}_{\chi} V(x)\Bigr\},\; V(x) - \mathcal{M}^{\sup}_{c} V(x)\Bigr\} = 0
$$

其中两个非局部干预算子分别刻画极小化方与极大化方的瞬时脉冲动作：

$$
\mathcal{M}^{\inf}_{\chi} V(x) = \inf_{\eta \in \mathcal{V}}\bigl[V(x + \eta) + \chi(\eta)\bigr], \qquad
\mathcal{M}^{\sup}_{c} V(x) = \sup_{\xi \in \mathcal{U}}\bigl[V(x + \xi) - c(\xi)\bigr]
$$

单方脉冲情形退化为单障碍 QVI：$\min\{-\partial_t V - H^*,\; V - \mathcal{M}^{\inf} V\} = 0$。非局部跳变算子导致传统局部有限差分或标准 PINN 难以直接收敛，须显式在每个配点计算非局部障碍值并执行互补条件检验。

### 4.4 上下值函数与博弈有值性

$$
V^-(x) = \inf_{\beta}\sup_{\nu} J(x; \beta[\nu], \nu), \qquad V^+(x) = \sup_{\alpha}\inf_{u} J(x; u, \alpha[u])
$$

当 $V^- = V^+$ 时称脉冲博弈有值（$V = V^- = V^+$）。当两方脉冲集合满足非同时干预条件且 HJBI–QVI 满足比较原理时，上下值函数重合。

### 4.5 混合动作空间的嵌套 Bellman 算子

当离散决策为“是否立即施加脉冲”且连续动作为冲量幅值时，RL 语义（最大化回报）下的混合 Bellman 算子显式编码序贯二选一结构：

$$
(\mathcal{T} v)(s) = \max\!\Bigl\{\mathcal{M}[Q_{\pi, g}](s, a),\; R(s, 0) + \gamma \sum_{s'} P(s' \mid s, 0)\, v(s')\Bigr\}
$$

外层比较“立即触发脉冲后按 $\pi$ 继续”与“本步不触发脉冲并按 $\pi$ 继续”，直接用于学习触发时机（何时行动）与幅值（行动多少）。

### 4.6 脉冲控制适用性检查清单

1. 状态跳变是否可用显式跳映射 $x^+ = x^- + g(x^-, \upsilon)$ 表达，还是需要测度/广义函数框架。
2. 冲量成本在 $\upsilon = 0$ 处是否连续可微；含固定启动成本时是否已改用 QVI 或等价变换。
3. 是否存在多脉冲次数/多局部极小风险，是否执行了多候选比较。
4. 是否已纳入推力器最小冲量位（死区）与相邻脉冲最小时间间隔约束。

---

## 5. 微分博弈

### 5.1 $N$ 人一般结构

$$
\dot{x} = f\bigl(t, x, u_1(t), \dots, u_N(t)\bigr), \qquad x(t_0) = x_0
$$

每位玩家 $i \in \{1, \dots, N\}$ 极小化自身代价 $J_i(u_1, \dots, u_N) = \Phi_i(x(T)) + \int_{t_0}^T L_i(t, x, u_1, \dots, u_N)\,dt$。

### 5.2 信息结构

信息结构是微分博弈的第一性分类，建模前必须显式声明：

- 开环（Open-Loop）：策略 $u_i(t)$ 仅依赖时间 $t$ 与初值 $x_0$，易通过耦合 TPBVP 求解，但一般不具备强时间一致性。
- 闭环（Closed-Loop）：策略可依赖当前与历史状态路径。
- 反馈（Feedback / Markovian）：策略为无记忆状态函数 $u_i(t, x)$，在每个子博弈起点 $(t, x)$ 均满足均衡，天然满足强时间一致性。

一般非线性博弈中，开环 Nash 均衡与反馈 Nash 均衡不重合，严禁混用。

### 5.3 开环 Nash 均衡（OLNE）

在全局极小化约定下，策略组 $(u_1^*, \dots, u_N^*)$ 为开环 Nash 均衡当且仅当对每位玩家 $i$ 与任意容许偏离 $u_i \in \mathcal{U}_i$：

$$
J_i\bigl(x_0; u_i^*, u_{-i}^*\bigr) \le J_i\bigl(x_0; u_i, u_{-i}^*\bigr)
$$

即任何单一玩家单边偏离均不能降低自身代价。

### 5.4 反馈 Nash 均衡（FNE）

对含脉冲跳变 $x(\tau_k^+) - x(\tau_k^-) = g(x(\tau_k^-), \upsilon_k)$ 的有限时域两人非零和博弈，定义剩余代价函数 $J_i(t, x; \gamma_{[t, T]}, \delta_{[t, T]})$。反馈策略对 $(\gamma^*, \delta^*)$ 构成 FNE 当且仅当对任意子博弈起点 $(t, x)$：

$$
J_1(t, x; \gamma^*_{[t, T]}, \delta^*_{[t, T]}) \le J_1(t, x; \gamma_{[t, T]}, \delta^*_{[t, T]}), \qquad
J_2(t, x; \gamma^*_{[t, T]}, \delta^*_{[t, T]}) \le J_2(t, x; \gamma^*_{[t, T]}, \delta_{[t, T]})
$$

离散时间多玩家形式中，策略集 $\{\gamma_t^{i,*}\}_{i=1}^N$ 在每一步满足 $W_t^{i,*}(x_t, \gamma_t^{i,*}, \gamma_t^{-i,*}) \le W_t^{i,*}(x_t, \gamma_t^i, \gamma_t^{-i,*})$（其中 $W_t^{i,*} = g_t^i + V_{t+1}^{i,*}$），自然保证强时间一致性。

### 5.5 双人零和博弈、鞍点与 $H_\infty$ 共轭点

当 $J_1 = -J_2 \equiv J$（$u$ 极小化、$d$ 极大化），鞍点 $(u^*, d^*)$ 满足：

$$
J(u^*, d) \le J(u^*, d^*) \le J(u, d^*), \qquad \forall u \in \mathcal{U},\;\forall d \in \mathcal{D}
$$

线性二次零和博弈（标准二次型 $L = \frac{1}{2}(x^\top Q x + u^\top R u - \gamma_H^2 \|d\|^2)$，$\Phi = \frac{1}{2}x^\top S_f x$，$\dot{x} = A x + B_1 u + B_2 d$）：

- 价值函数 $V(t, x) = \frac{1}{2} x^\top P(t) x$，协态 $\lambda = \nabla_x V = P(t) x$；
- 广义微分/代数 Riccati 方程（GDRE / GARE）：
  $$
  -\dot{P} = A^\top P + P A + Q - P\bigl(B_1 R^{-1} B_1^\top - \gamma_H^{-2} B_2 B_2^\top\bigr)P, \qquad P(T) = S_f
  $$
- 鞍点反馈律：
  $$
  u^*(t, x) = -R^{-1} B_1^\top P(t) x, \qquad d^*(t, x) = \gamma_H^{-2} B_2^\top P(t) x
  $$

临界衰减阈值与共轭点监测：当干扰衰减水平 $\gamma_H$ 低于临界值 $\gamma_H^*$ 时，GDRE 在有限时间内发生爆破（出现共轭点），博弈无有限值，求解器必须检测并显式报告 `conjugate_point_detected=True`。

### 5.6 HJI 方程与可达-规避（Reach–Avoid）分析

标准零和 HJI 偏微分方程：

$$
\partial_t V(t, x) + \min_{u \in \mathcal{U}} \max_{d \in \mathcal{D}}\bigl\{L(t, x, u, d) + \nabla_x V^\top f(t, x, u, d)\bigr\} = 0, \qquad V(T, x) = \Phi(x)
$$

带目标集 $\mathcal{R} = \{x : l(x) \le 0\}$ 与规避/失效集 $\mathcal{A} = \{x : g(x) > 0\}$ 的可达-规避变分不等式 HJI：

$$
\max\!\Bigl\{\min\!\Bigl\{\partial_t V_{\text{HJ}} + H(x, \nabla_x V_{\text{HJ}}),\; l(x) - V_{\text{HJ}}\Bigr\},\; g(x) - V_{\text{HJ}}\Bigr\} = 0
$$

其中 $H(x, \lambda) = \min_u \max_d \lambda^\top f(x, u, d)$。值函数的负水平集 $\{x : V_{\text{HJ}}(t, x) \le 0\}$ 给出后向可达管（BRT），即对手最优对抗下仍能保证到达目标并全程避开失效集的安全集合。

### 5.7 非零和与混合脉冲博弈验证

非零和脉冲博弈由耦合 QVI 系统刻画；一人连续、一人脉冲的混合博弈由连续方 HJB 与脉冲方 QVI 双向耦合刻画，并在满足单调与正启动成本假设时可证脉冲方均衡干预次数存在有限上界。

### 5.8 零和博弈均衡审计指标（必查）

对任何数值或学习得到的零和博弈策略对 $(u^*, d^*)$，必须经独立单边 Best-Response 优化计算非负可利用性间隙（Nash Exploitability）：

$$
\Delta_u = J(u^*, d^*) - \min_{u \in \mathcal{U}} J(u, d^*) \ge 0, \qquad
\Delta_d = \max_{d \in \mathcal{D}} J(u^*, d) - J(u^*, d^*) \ge 0
$$

$$
\tilde{\varepsilon}_{\text{Nash}} = \frac{\Delta_u + \Delta_d}{|J(u^*, d^*)| + 10^{-6}}
$$

硬校验阈值：$\tilde{\varepsilon}_{\text{Nash}} < 5\%$。超标即归因 `E5_GAME_EQUILIBRIUM`，严禁以“策略近似收敛”掩盖失衡。

### 5.9 微分博弈求解方法谱系

- 开环：耦合非线性 TPBVP（伪谱配点、多重打靶、逐次凸化）。
- 反馈：GARE/GDRE（线性二次）、HJI 水平集 / GPU PINN（低中维非线性，注意扭结处人工粘性衰减）。
- 高维对抗：Gymnasium RK4 交替最佳响应自博弈（`tpl_rl_control_game.py`）、Fictitious Play、PSRO / 粗相关均衡（CCE）。

---

## 6. 平均场博弈与平均场控制（MFG / MFC）

### 6.1 基本设定与 MFG / MFC 区分

大量同质智能体在 $\Omega \subseteq \mathbb{R}^d$ 中通过群体概率密度 $m(\cdot, t)$ 交互：

- 平均场博弈（MFG）：代表性个体将 $m$ 视为外生给定并极小化自身代价，均衡要求个体最优策略诱导的分布恰好等于 $m$（不动点问题）。MFG 均衡构成对应 $N$ 玩家博弈的 $\epsilon$-Nash 均衡，值函数逼近误差为 $O(N^{-1/2})$。
- 平均场控制（MFC / McKean–Vlasov 控制）：中心规划者直接控制整个群体分布 $m$ 演化以优化社会总体代价，本质为带分布状态的最优控制问题，一般与 MFG Nash 均衡存在“无政府代价”差异。

### 6.2 耦合 HJB–FPK 系统

对漂移 $f(x) + b u$、扩散强度 $\nu$ 与标准二次运行代价 $L = \frac{1}{2} q \|x\|^2 + \frac{1}{2} r \|u\|^2 + F(x, m)$，逆向 HJB 与前向 Fokker–Planck–Kolmogorov（FPK）双向耦合方程组为：

$$
\begin{cases}
\partial_t V + \dfrac{1}{2} q \|x\|^2 + F(x, m) + f(x) \cdot \nabla_x V - \dfrac{b^2}{2r}\|\nabla_x V\|^2 + \dfrac{\nu^2}{2}\Delta V = 0, & V(x, T) = G\bigl(x, m(\cdot, T)\bigr) \\[3mm]
\partial_t m + \nabla_x \cdot \bigl(m\, b_{\text{eff}}(x, \nabla_x V)\bigr) - \dfrac{\nu^2}{2}\Delta m = 0, & m(x, 0) = m_0(x)
\end{cases}
$$

其中最优反馈控制与有效漂移为：

$$
u^*(t, x) = -\frac{b}{r}\nabla_x V(t, x), \qquad b_{\text{eff}}(x, \nabla_x V) = f(x) - \frac{b^2}{r}\nabla_x V
$$

扩散符号铁律：逆向 HJB 必为 $+\frac{\nu^2}{2}\Delta V$，前向 FPK 必为 $-\frac{\nu^2}{2}\Delta m$，符号写反必触发 `E2_SYMBOLIC` 或质量守恒崩溃。

### 6.3 Lasry–Lions 单调性与唯一性

当拥挤/交互耦合项 $F(x, m)$ 满足 Lasry–Lions 单调性条件：

$$
\int_\Omega \bigl(F(x, m_1) - F(x, m_2)\bigr)\bigl(m_1(x) - m_2(x)\bigr)\,dx \ge 0
$$

且 $m_0 \ge 0$、$\int_\Omega m_0\,dx = 1$ 时，耦合 HJB–FPK 系统解唯一，且全时域保持概率质量守恒与非负性。

### 6.4 MFG 数值硬审计（必查）

任何 MFG 数值产物必须同时核验并汇报以下指标：

1. 概率质量守恒漂移：$\max_{t} \left|\int_\Omega m(x, t)\,dx - 1\right| < 10^{-2}$；
2. 密度严格非负：$\max(0, -\min_{x, t} m(x, t)) \le 10^{-6}$（零容忍负密度）；
3. 平均场可利用性间隙（Exploitability）：$\tilde{\varepsilon}_{\text{MFG}} = \frac{J(u_{\text{eq}}, m_{\text{eq}}) - \min_u J(u, m_{\text{eq}})}{|J(u_{\text{eq}}, m_{\text{eq}})| + 10^{-6}} < 5\%$；
4. HJB 与 FPK 独立网格相对 $L_2$ 残差及阻尼 Fictitious Play 迭代收敛性。

### 6.5 扩展解概念

除经典同质 MFG Nash 均衡外，还包括社会最优（MFC）、粗相关均衡（CCE）、异质图子平均场博弈（Graphon MFG）与含公共噪声（Common Noise）的随机 MFG。

---

## 7. 强化学习（RL）

### 7.1 MDP 与极小化/极大化对齐

标准马尔可夫决策过程定义为五元组 $\langle \mathcal{S}, \mathcal{A}, P, R, \gamma \rangle$（有限时域附加时域 $H$ 与初始分布 $\rho_0$）。RL 标准回报最大化目标为：

$$
J_{\max}(\pi) = \mathbb{E}_\pi\!\left[\sum_{t=0}^{\infty} \gamma^t r_{t+1}\right]
$$

与第 0.1 节控制代价极小化的精确对应关系为 $J(\pi) = -J_{\max}(\pi)$（或 $r_t = -L(s_t, a_t)\Delta t$）。论文与报告中两者并存时，必须显式声明回报与原控制代价之间的符号及单调等价性。

### 7.2 回报、值函数与优势函数

折扣回报 $G_t = \sum_{k=t}^{\infty} \gamma^{k-t} r_{k+1}$，状态值、动作值与优势函数定义为：

$$
V^\pi(s) = \mathbb{E}_\pi[G_0 \mid S_0 = s], \qquad
Q^\pi(s, a) = \mathbb{E}_\pi[r_1 + \gamma V^\pi(S_1) \mid S_0 = s, A_0 = a], \qquad
A^\pi(s, a) = Q^\pi(s, a) - V^\pi(s)
$$

有限时域按阶段索引 $h \in \{1, \dots, H\}$ 定义 $V_h^\pi(s)$、$Q_h^\pi(s, a)$ 及最优值 $V_h^* = \max_\pi V_h^\pi$、$Q_h^* = \max_\pi Q_h^\pi$。

### 7.3 Bellman 最优性与压缩性

有限时域后向归纳 Bellman 方程：

$$
Q_H^*(s, a) = r_H(s, a), \qquad
Q_h^*(s, a) = r_h(s, a) + \gamma \mathbb{E}_{s' \sim P_h(\cdot \mid s, a)}\!\Bigl[\max_{a'} Q_{h+1}^*(s', a')\Bigr]
$$

最优 Bellman 算子 $\mathcal{B}^*$ 满足 $\gamma$-压缩性 $\|\mathcal{B}^* v - \mathcal{B}^* w\|_\infty \le \gamma \|v - w\|_\infty$，值迭代与策略迭代均收敛到唯一不动点 $Q^*$。鲁棒 MDP 极小极大算子 $(\mathcal{T} v)_s = c_s + \gamma \min_a \max_{p \in \mathcal{P}_{s, a}} p^\top v$ 同样保持 $\gamma$-压缩性。

### 7.4 时序差分（TD）、Q-Learning 与 SARSA

TD 误差 $\delta_t = r_{t+1} + \gamma \max_{a'} Q(s_{t+1}, a') - Q(s_t, a_t)$。Q-Learning（离策略）更新：

$$
Q(s, a) \leftarrow Q(s, a) + \alpha\Bigl[r + \gamma \max_{a'} Q(s', a') - Q(s, a)\Bigr]
$$

SARSA 为同策略版本，使用实际执行动作 $a'$ 替换 $\max_{a'}$。高维连续状态空间必须结合函数逼近、目标网络与经验回放。

### 7.5 策略梯度与确定性策略梯度（DPG / DDPG）

随机策略梯度定理：

$$
\nabla_\theta J_{\max}(\theta) = \mathbb{E}_{\tau \sim \pi_\theta}\!\left[\sum_t \nabla_\theta \log \pi_\theta(a_t \mid s_t)\, \hat{A}_t\right]
$$

确定性策略梯度（DDPG / TD3）：

$$
\nabla_\theta J_{\max}(\theta) = \mathbb{E}_{s \sim \rho^\beta}\!\left[\nabla_\theta \pi_\theta(s)\, \nabla_a Q^{\pi_\theta}(s, a)\Big|_{a = \pi_\theta(s)}\right]
$$

Critic 以 Bellman TD 均方误差训练，并配合目标网络软更新 $\bar{\theta} \leftarrow \tau \theta + (1 - \tau)\bar{\theta}$。

### 7.6 Actor–Critic 与 PPO

PPO 截断代理损失（极小化形式）与广义优势估计（GAE）：

$$
\mathcal{L}^{\text{CLIP}}(\theta) = -\hat{\mathbb{E}}_t\!\Bigl[\min\!\bigl(r_t(\theta)\hat{A}_t,\; \operatorname{clip}(r_t(\theta), 1-\epsilon, 1+\epsilon)\hat{A}_t\bigr)\Bigr], \qquad
r_t(\theta) = \frac{\pi_\theta(a_t \mid s_t)}{\pi_{\theta_{\text{old}}}(a_t \mid s_t)}
$$

$$
\hat{A}_t^{\text{GAE}(\gamma, \lambda)} = \sum_{l=0}^{\infty} (\gamma\lambda)^l \delta_{t+l}
$$

单时间尺度与双时间尺度更新比例须在实验配置中明确交代。

### 7.7 SAC（最大熵强化学习）

最大熵目标：

$$
J_{\max}(\pi) = \mathbb{E}_{\tau \sim \pi}\!\left[\sum_{t=0}^{T} \gamma^t \Bigl(r(s_t, a_t) + \alpha \mathcal{H}\bigl(\pi(\cdot \mid s_t)\bigr)\Bigr)\right]
$$

双 Q 网络抑制过估计偏差，软 Bellman 残差为：

$$
\mathcal{J}_Q(\theta) = \mathbb{E}_{(s, a) \sim \mathcal{D}}\!\left[\frac{1}{2}\bigl(Q_\theta(s, a) - \hat{Q}(s, a)\bigr)^2\right], \qquad
\hat{Q}(s, a) = r + \gamma\Bigl[\min_{j=1, 2} Q_{\bar{\theta}_j}(s', a') - \alpha \log \pi_\phi(a' \mid s')\Bigr]
$$

Actor 通过重参数化技巧 $a = f_\phi(\epsilon; s),\;\epsilon \sim \mathcal{N}(0, I)$ 实施低方差端到端反传，温度 $\alpha$ 自适应调节以维持目标熵。

### 7.8 动作空间族、触发结构与部分可观测

- 离散动作：DQN 家族；连续动作：PPO / SAC / TD3。
- 参数化混合动作（PAMDP）：$\mathcal{A} = \{(k, x_k) \mid k \in \mathcal{K},\; x_k \in \mathcal{X}_k\}$（例如脉冲模式选择 + 连续冲量幅值与时间间隔），离散与连续分支须独立计算比率因子与梯度，防止双分支耦合震荡。
- 触发时机建模：可将“是否行动”并入混合动作空间（混合 Bellman 算子），或独立建模为停时 / 运行时保障（RTA）优化问题。
- POMDP：真实隐状态不可观测时，若采用历史观测堆栈近似信念状态，必须显式声明马尔可夫性为近似成立。

### 7.9 多智能体、探索与统计汇报要求

多智能体对应马尔可夫博弈（零和极小极大、Nash、粗相关均衡 CCE、Stackelberg）。须严格区分最后迭代（last-iterate）与平均迭代（averaged-iterate）收敛性质。多臂老虎机与在线学习累积遗憾定义为 $\text{Reg}_K = \sum_{k=1}^K [V_1^*(s_1^k) - V_1^{\pi^k}(s_1^k)]$。任何 RL 实证结论必须给出多种子统计（均值、标准差/置信区间）与强基线对比，严禁单次种子下结论。

---

## 8. 物理信息神经网络与神经算子（PINN / PIOL）

### 8.1 PINN 基本构造与四分量损失

给定参数化网络 $u_\theta(x, t)$、微分算子 $\mathcal{N}$ 与边界算子 $\mathcal{B}$，物理信息总损失为：

$$
\mathcal{L}(\theta) = \mathcal{L}_{\text{int}} + \mathcal{L}_{\text{bnd}} + \mathcal{L}_{\text{ic}} + \mathcal{L}_{\text{tc}}
$$

分别对应内部配点 PDE 残差、空间边界条件残差、初值残差与终端残差，所有空间与时间偏导由自动微分（AD）精确计算。配点采样支持均匀采样、重要性采样、残差自适应加密（RAD）与体积加权。

### 8.2 损失失衡与六类标准缓解手段

高频或刚性 PDE 下内部残差梯度往往远大于边界/终值梯度，导致训练 loss 很低但物理边界严重失配。标准缓解动作：

1. 梯度归一化重加权：$\hat{\lambda}_i = \max\{\|\nabla_\theta \mathcal{L}_r\| / \|\nabla_\theta \mathcal{L}_i\|,\;\lambda_i^{\min}\}$，指数滑动更新 $\lambda_i \leftarrow (1 - \alpha)\lambda_i + \alpha \hat{\lambda}_i$；
2. 梯度方差 / 逆 Dirichlet 加权；
3. 体积加权配点残差；
4. 逆向因果时间加权（HJB/HJI 必选：先收敛靠近 $t \to T$ 的时间片，再向 $t \to 0$ 逐片释放权重）；
5. 硬约束结构编码（如零 Dirichlet 边界 $\hat{y}(x; \theta) = x(1 - x) N_\theta(x)$）；
6. 变分弱形式损失（VPINN / Deep Ritz）。

### 8.3 HJB / HJI PINN 与硬终端 Ansatz 模板

逆向 HJB / HJI 物理残差损失：

$$
\mathcal{L}_{\text{HJB}}(\theta) = \hat{\mathbb{E}}_{(x, t)}\!\left[\Bigl|\partial_t V_\theta(t, x) + H^*\bigl(t, x, \nabla_x V_\theta, \nabla_x^2 V_\theta\bigr)\Bigr|^2\right]
$$

有限时域终端已知问题默认强制采用硬终端 Ansatz：

$$
V_\theta(t, x) = \Phi(x) + (T - t)\, N_\theta(t, x)
$$

结构性保证 $V_\theta(T, x) \equiv \Phi(x)$，彻底阻断软惩罚下“$V_\theta \equiv 0$、$\nabla_x V_\theta \equiv 0$”的平凡零解塌缩通道。处理 HJI 非光滑特征线扭结时，可引入随 epoch 递减至 0 的人工粘性项 $\varepsilon(\text{epoch})\,\Delta V_\theta$。

### 8.4 物理信息神经算子（PIOL：PI-DeepONet / PI-FNO）

不同于针对单一参数或单一初值从头训练的实例级 PINN，物理信息神经算子直接学习从参数或输入函数空间 $\mathcal{A}$ 到解函数空间 $\mathcal{U}$ 的算子映射 $\mathcal{G}_\theta : a(\cdot) \mapsto u(\cdot)$：

$$
\min_\theta\; \mathbb{E}_{a \sim \mu_{\mathcal{A}}}\!\Bigl[\bigl\|\mathcal{R}\bigl(\mathcal{G}_\theta(a), a\bigr)\bigr\|_{L^2}^2\Bigr]
$$

- **PI-DeepONet**（Branch–Trunk）：适合参数族 $\gamma \mapsto V_\gamma(t, x)$ 或非规则域控制算子学习，同样内嵌硬终端 Ansatz；
- **PI-FNO**（频域 `SpectralConv`）：适合规则网格初值/边界函数族映射，支持粗网格训练到细网格零样本跨分辨率迁移（需满足 `FNO_MODES <= N_COARSE // 2 - 2` 并关注边界吉布斯震荡）；
- 算子校验必须覆盖独立未见分布内场景（$K \ge 20$）均值相对 $L_2$ 误差、分布外/跨分辨率误差以及相对单实例求解器的真实推理加速比。

### 8.5 PINN / PIOL 常见失效与修复对照

| 症状 | 判据 | 确定性修复动作 |
| :--- | :--- | :--- |
| 平凡零解塌缩 | $\max|V_\theta| < 10^{-4}$ 或 $\max\|\nabla V_\theta\| < 10^{-4}$ | 启用硬终端 Ansatz；检查 $L, \Phi$ 量级并做残差归一化 |
| 因果违背 | $t \to T$ 误差小而 $t \to 0$ 误差大 | 启用逆向因果时间加权（`USE_CAUSAL_WEIGHT=True`）与渐进时域课程 |
| 扭结处震荡 | HJI 特征线交叉处残差尖峰 | 引入递减人工粘性 $\varepsilon(\text{epoch})\Delta V$ 或转水平集 / RL 自博弈 |
| 边界/初值失配 | $\mathcal{L}_r / \mathcal{L}_{\text{bc}}$ 梯度量级失衡 | 硬约束编码或梯度归一化动态重加权 |
| 闭环发散 | 控制律恒零或恒饱和 | 先检值函数塌缩，再由 SymPy 核对 $u^*(\nabla_x V)$ 符号与权重系数 |
| MFG 耦合震荡 | HJB 与 FPK 迭代来回拉锯 | 启用阻尼 Fictitious Play 与 Softplus 积分归一化密度层 |

高维或强非光滑情形下若 PINN 受采样密度瓶颈限制，按范式降级路径切换至 RL 自博弈（`tpl_rl_control_game.py`）或 Deep BSDE（`tpl_deep_bsde_shjb.py`）。

---

## 9. 航天器动力学模型与坐标系

任何航天器轨道、交会、编队或姿态任务在建模前，必须显式声明三件事：所用坐标系及轴序、参考轨道假设、制导模型与验证模型的保真度等级。

### 9.1 坐标系体系与转换

1. **地心惯性系（ECI / J2000）**：原点在地心，$O_x$ 指春分点，$O_z$ 指地球北极，$O_y$ 构成右手系。所有绝对位置速度与经典开普勒根数在 ECI 中描述。
2. **局部垂直局部水平系（LVLH / Hill）**：原点在目标航天器质心，本规范统一采用右手系轴序：
   - $O_x$（径向 R）：由地心指向目标质心向外；
   - $O_y$（切向 T）：沿目标轨道面内速度前向（与 $z, x$ 构成右手系）；
   - $O_z$（法向 N）：沿目标轨道角动量方向。
   RTN 系（Radial–Tangential–Normal）与上述 LVLH 轴序同构。若外部论文采用其他轴序（如 $x$ 切向、$z$ 指向地心），必须在建模段显式声明映射矩阵。
3. **目标体固系（Body Frame）**：原点在航天器质心，三轴与主惯量轴重合。
4. **ECI $\to$ LVLH 转换规范**：
   - 基矢：$\hat{x}_l = \frac{\mathbf{r}_t}{\|\mathbf{r}_t\|}$，$\hat{z}_l = \frac{\mathbf{r}_t \times \mathbf{v}_t}{\|\mathbf{r}_t \times \mathbf{v}_t\|}$，$\hat{y}_l = \hat{z}_l \times \hat{x}_l$，方向余弦矩阵 $C_{\text{ECI}\to\text{LVLH}} = [\hat{x}_l,\;\hat{y}_l,\;\hat{z}_l]^\top$。
   - **绝对转相对铁律**：必须先在 ECI 中作差 $\Delta \mathbf{r}_{\text{ECI}} = \mathbf{r}_s - \mathbf{r}_t$、$\Delta \mathbf{v}_{\text{ECI}} = \mathbf{v}_s - \mathbf{v}_t$，再结合目标轨道角速度矢量 $\boldsymbol{\omega}_t = \frac{\mathbf{r}_t \times \mathbf{v}_t}{\|\mathbf{r}_t\|^2}$ 投影到旋转系：
     $$
     \mathbf{r}_{\text{rel}} = C_{\text{ECI}\to\text{LVLH}} \Delta \mathbf{r}_{\text{ECI}}, \qquad
     \mathbf{v}_{\text{rel}} = C_{\text{ECI}\to\text{LVLH}}\bigl(\Delta \mathbf{v}_{\text{ECI}} - \boldsymbol{\omega}_t \times \Delta \mathbf{r}_{\text{ECI}}\bigr)
     $$
     严禁先各自投影再相减。

### 9.2 开普勒轨道根数、高斯摄动方程（GVE）与 Lambert 问题

1. **经典轨道根数（COE）**：$\boldsymbol{\varpi} = (a, e, i, \Omega, \omega, \nu)^\top$（或以平近点角 $M$ 替代真近点角 $\nu$）。半通径 $p = a(1 - e^2)$，瞬时地心距 $r = \frac{p}{1 + e\cos\nu}$，平均角速度 $n = \sqrt{\mu / a^3}$，比角动量 $h = \sqrt{\mu p} = n a^2 \sqrt{1 - e^2}$，纬度幅角 $u = \omega + \nu$，开普勒方程 $M = E - e\sin E$。
2. **高斯摄动方程（冲量一阶近似 GVE）**：设 RTN 冲量 $\Delta \mathbf{v} = (\Delta v_R, \Delta v_T, \Delta v_N)^\top$，以角动量 $h = n a^2 \sqrt{1 - e^2}$ 统一表达（量纲严格自洽）：
   $$
   \begin{aligned}
   \Delta a &= \frac{2 a^2}{h}\left[e\sin\nu\,\Delta v_R + \frac{p}{r}\Delta v_T\right] = \frac{2}{n\sqrt{1 - e^2}}\bigl[e\sin\nu\,\Delta v_R + (1 + e\cos\nu)\Delta v_T\bigr] \\[1mm]
   \Delta e &= \frac{1}{h}\Bigl[p\sin\nu\,\Delta v_R + \bigl((p + r)\cos\nu + r e\bigr)\Delta v_T\Bigr] \\[1mm]
   \Delta i &= \frac{r\cos u}{h}\,\Delta v_N \\[1mm]
   \Delta \Omega &= \frac{r\sin u}{h\sin i}\,\Delta v_N \\[1mm]
   \Delta \omega &= \frac{1}{h e}\bigl[-p\cos\nu\,\Delta v_R + (p + r)\sin\nu\,\Delta v_T\bigr] - \frac{r\sin u\cos i}{h\sin i}\,\Delta v_N \\[1mm]
   \Delta M &= \frac{\sqrt{1 - e^2}}{h e}\bigl[(p\cos\nu - 2 e r)\Delta v_R - (p + r)\sin\nu\,\Delta v_T\bigr]
   \end{aligned}
   $$
   近圆或零倾角轨道（$e \to 0$ 或 $i \to 0$）存在奇异性，此时须切换改进春分点根数（MEE）或相对轨道根数（ROE）。
3. **Lambert 问题**：给定两端位置 $\mathbf{r}_1, \mathbf{r}_2$ 与飞行时间 $\Delta t$ 求二体圆锥转移弧，端点速度差给出双冲量 $\Delta\mathbf{v}_1, \Delta\mathbf{v}_2$。多圈转移存在多分支局部极小，须枚举圈数并校验转移弧近地点半径 $r_p$ 高于地球安全高度。

### 9.3 相对轨道动力学

1. **HCW（Hill–Clohessy–Wiltshire）线性化方程**（目标位于圆轨道且相对距离远小于轨道半径）：
   $$
   \ddot{x} - 2n\dot{y} - 3n^2 x = u_x, \qquad
   \ddot{y} + 2n\dot{x} = u_y, \qquad
   \ddot{z} + n^2 z = u_z
   $$
   其中 $u_x, u_y, u_z$ 为 LVLH 控制加速度。适用前提（须随结果声明）：目标被动圆轨道、相对距离通常 $< 10\text{ km}$ 且忽略摄动。
2. **无控制 HCW 精确通解**（显式呈现 $-\frac{3}{2}n c_1 t$ 长期切向漂移与 2:1 相对运动椭圆）：
   $$
   \begin{aligned}
   x(t) &= c_1 + c_3 \cos(nt) + c_4 \sin(nt) \\
   y(t) &= -\frac{3}{2} n c_1 t + c_2 - 2 c_3 \sin(nt) + 2 c_4 \cos(nt) \\
   z(t) &= c_5 \cos(nt) + c_6 \sin(nt)
   \end{aligned}
   $$
   该通解与对应状态转移矩阵 $\Phi_{\text{HCW}}(t)$ 是脉冲交会解析可达域与 Lambert/双脉冲初值构造的基础。
3. **准无奇异相对轨道根数（ROE）**：
   $$
   \mathbf{X}_{\text{roe}} = \begin{bmatrix}\delta a \\ \delta\lambda \\ \delta e_x \\ \delta e_y \\ \delta i_x \\ \delta i_y\end{bmatrix}
   = \begin{bmatrix}\Delta a / a_c \\ \Delta u + \Delta\Omega\cos i_c \\ e_d\cos\omega_d - e_c\cos\omega_c \\ e_d\sin\omega_d - e_c\sin\omega_c \\ i_d - i_c \\ (\Omega_d - \Omega_c)\sin i_c\end{bmatrix}
   $$
   无摄动平均 ROE 为常数，适合长期编队构型保持；编队控制需同时核查平均 ROE 与振荡 ROE 偏差。
4. **椭圆参考轨道非线性精确相对动力学**（中近距与高精度段首选）：
   $$
   \begin{aligned}
   \ddot{x} - 2\omega\dot{y} - \dot{\omega}y - \omega^2 x &= -\frac{\mu(R + x)}{\bigl[(R + x)^2 + y^2 + z^2\bigr]^{3/2}} + \frac{\mu}{R^2} + u_x \\
   \ddot{y} + 2\omega\dot{x} + \dot{\omega}x - \omega^2 y &= -\frac{\mu y}{\bigl[(R + x)^2 + y^2 + z^2\bigr]^{3/2}} + u_y \\
   \ddot{z} &= -\frac{\mu z}{\bigl[(R + x)^2 + y^2 + z^2\bigr]^{3/2}} + u_z
   \end{aligned}
   $$

### 9.4 绝对轨道动力学与主要摄动

高保真验证模型：

$$
\ddot{\mathbf{r}} = -\frac{\mu}{\|\mathbf{r}\|^3}\mathbf{r} + \mathbf{a}_{J_2/\text{grav}} + \mathbf{a}_{\text{drag}} + \mathbf{a}_{\text{3rd}} + \frac{1}{m}\mathbf{f}
$$

- 地球标准常数：$\mu = 3.986004418 \times 10^{14}\,\mathrm{m^3/s^2}$，$R_E = 6.378137 \times 10^{6}\,\mathrm{m}$，$J_2 = 1.08262668 \times 10^{-3}$。
- 大气阻力：$\mathbf{a}_{\text{drag}} = -\frac{1}{2m} C_D A \rho \|\mathbf{v}_{\text{rel}}\| \mathbf{v}_{\text{rel}}$。
- $J_2$ 摄动导致 $\Omega, \omega, M$ 长期线性漂移，规划阶段可按需简化，但在高保真验证阶段必须纳入。

### 9.5 姿态动力学与惯量不确定性

1. **单位四元数运动学**（标量在前 $\boldsymbol{q} = (q_0, \mathbf{q}_v^\top)^\top$，满足 $q_0^2 + \|\mathbf{q}_v\|^2 = 1$，避免欧拉角万向锁）：
   $$
   \dot{\boldsymbol{q}} = \frac{1}{2}\Omega(\boldsymbol{\omega})\boldsymbol{q}, \qquad
   \Omega(\boldsymbol{\omega}) = \begin{bmatrix}0 & -\omega_1 & -\omega_2 & -\omega_3 \\ \omega_1 & 0 & \omega_3 & -\omega_2 \\ \omega_2 & -\omega_3 & 0 & \omega_1 \\ \omega_3 & \omega_2 & -\omega_1 & 0\end{bmatrix}
   $$
   等价分量形式：$\dot{q}_0 = -\frac{1}{2}\mathbf{q}_v^\top \boldsymbol{\omega}$，$\dot{\mathbf{q}}_v = \frac{1}{2}\bigl(q_0 I_3 + [\mathbf{q}_v]_\times\bigr)\boldsymbol{\omega}$。
2. **刚体 Euler 方程与反作用飞轮**：
   $$
   J_c \dot{\boldsymbol{\omega}} = -\boldsymbol{\omega} \times (J_c \boldsymbol{\omega}) + \boldsymbol{\tau} + \boldsymbol{\tau}_d
   $$
   含反作用飞轮装配矩阵 $A = [I_{s_1}\mathbf{a}_1, \dots, I_{s_N}\mathbf{a}_N]$ 时：
   $$
   J_B \dot{\boldsymbol{\omega}} = \boldsymbol{\tau}_C - [\boldsymbol{\omega}]_\times J_B \boldsymbol{\omega} - [\boldsymbol{\omega}]_\times A\boldsymbol{\omega}_s - A\dot{\boldsymbol{\omega}}_s
   $$
3. **姿态误差与惯量不确定性**：误差四元数 $\tilde{\boldsymbol{q}} = \boldsymbol{q}_{\text{ref}}^* \otimes \boldsymbol{q}$，角速度误差 $\tilde{\boldsymbol{\omega}} = \boldsymbol{\omega} - C(\tilde{\boldsymbol{q}})\boldsymbol{\omega}_{\text{ref}}$。捕获非合作目标后的组合体惯量不确定 $J_c = J_{c0} + \Delta J_c$ 必须作为集总扰动或鲁棒控制不确定项显式建模。

### 9.6 推进执行机构与模型保真度阶梯

- 化学高推力：瞬时冲量近似，但须同时检验最大幅值饱和与最小冲量位（MIB）非凸死区约束；
- 电推进低推力：连续推力加速度 $\mathbf{a}_T = \frac{T_{\max}}{m}\mathbf{u}$（$\|\mathbf{u}\|_2 \le 1$ 或 $\|\mathbf{u}\|_\infty \le 1$）；
- 末段安全约束：接近走廊/对接锥、保持区与推力羽流污染几何禁区（plume impingement）。
- **保真度阶梯铁律**：制导/规划模型允许合理简化，但闭环验证模型必须具有更高物理保真度（纳入非线性重力、$J_2$、大气阻力与执行机构死区/饱和）；只用规划模型自证结果不可信。

| 任务阶段 | 典型距离 | 推荐规划模型 | 强制验证升级 |
| :--- | :--- | :--- | :--- |
| 远距相位 / 平移 | $> 10$ km | HCW 线性化 / Lambert | 二体非线性 + $J_2$ |
| 中距接近 | $1\text{–}10$ km | 椭圆非线性相对动力学 | 高阶重力 + $J_2$ + 阻力 |
| 近距进近 / 对接 | $< 1$ km | 非线性 6-DOF 轨姿耦合 | 6-DOF + 羽流/接近锥/MIB 死区 |
| 编队保持 | 小间距长期 | ROE（平均 + 振荡）+ STM | 全非线性摄动闭环仿真 |
| 轨道转移 | 绝对轨道 | COE / MEE + Lambert / 伪谱 | 高保真轨道积分 + 近地点高度核验 |

### 9.7 航天器建模高频失效清单（A1–A10）

| 编号 | 失效现象 | 根因 | 修复动作 |
| :--- | :--- | :--- | :--- |
| A1 | 相对位置持续发散 | 远距场景滥用 HCW 线性化 | 换非线性模型并声明距离有效范围 |
| A2 | 交会终端精度严重偏离 | 制导与验证保真度相同，忽略摄动 | 验证环境补齐 $J_2$ / 阻力 / 第三体摄动 |
| A3 | 非合作目标捕获后姿态失稳 | 未建模目标未知角动量与惯量不确定 | 纳入 $\Delta J_c$ 集总扰动或博弈对抗模型 |
| A4 | 脉冲指令违反最小冲量位 | 遗漏推力器 MIB 死区约束 | 写入显式死区不等式并逐脉冲检查 |
| A5 | 轨道三轴耦合符号混乱 | LVLH / RTN 轴序未统一 | 建模首段锁定 $(R, T, N)$ 轴序并单测转换矩阵 |
| A6 | 相对速度计算出现大偏差 | 先分别投影再相减，漏旋转系角速度项 | 先在 ECI 作差再减去 $\boldsymbol{\omega}_t \times \Delta\mathbf{r}$ 后投影 |
| A7 | 近距推力羽流照射目标 | 缺失羽流污染禁区 | 加入几何禁区约束并检验全轨安全裕度 |
| A8 | 编队构型长期漂移 | 仅控平均 ROE 忽略振荡项 | 同步约束平均与振荡 ROE 转换 |
| A9 | Lambert 转移轨道穿地 | 未校验转移弧近地点高度 | 增加 $r_p > R_E + h_{\text{safe}}$ 硬检查 |
| A10 | 积分误差掩盖控制性能 | 固定大步长或低阶欧拉积分 | 切至 `DOP853` 并做步长收敛检验 |

---

## 10. 应用任务谱系与方法选择矩阵

### 10.1 航天器与轨道动力学任务谱系

1. 交会与对接（远距相位、中近距接近、对接走廊、悬停）；
2. 轨道转移（共面/非共面、GTO–GEO、地月与深空多脉冲/低推力）；
3. 姿态控制（多禁区大角度机动、柔性体、时变惯量、执行器故障容错）；
4. 编队飞行与星座构型维持；
5. 组合体操作、在轨服务与非合作目标捕获；
6. 轨道追逃博弈与空间安全防碰撞；
7. 行星着陆与小天体探测下降/上升段制导。

### 10.2 广义动力系统工程任务域

- 自动驾驶（交叉口协同、跟车、高速汇入博弈、混合交通流）；
- 无人机集群（编队、覆盖、围捕与避障）；
- 偏微分方程控制（热传导、Burgers、反应扩散、阻尼波动方程边界/分布控制）；
- 金融与能源（Merton 投资组合、库存与交易成本、能源市场竞价）；
- 信息物理安全（脉冲网络攻防、防御资源调度）与生物医学（脉冲给药最优时机）；
- 机器人与欠驱动机械系统（单摆甩起、多连杆机械臂、刚体姿态）。

### 10.3 任务特征到求解方法选择矩阵

| 任务特征 | 首选范式 | 备选 / 降级路径 |
| :--- | :--- | :--- |
| 线性二次型（控制或零和博弈） | Riccati ARE / DRE / GARE | 直接配点法校验 |
| 低维光滑非线性、需最优性证书 | 直接配点初值 + PMP BVP 间接法 | 纯直接配点 NLP |
| 含控制/状态硬饱和或非光滑切换 | 梯形/伪谱直接配点法 | 人工粘性 HJB PINN |
| 分布参数 PDE 边界/分布控制 | 隐式 Crank–Nicolson 伴随梯度 | 耦合 PDE-PINN / PI-FNO |
| 低维随机最优控制（$n_x \le 4$） | 二阶 Stochastic HJB PINN | 蒙特卡洛策略评估校验 |
| 高维随机最优控制（$n_x \ge 10$） | Deep BSDE（FBSDE 采样） | 降维近似 / RL |
| 脉冲与混合系统控制 | HJB–QVI / 伪谱逐次凸化 | PAMDP 混合动作 RL |
| 双人对抗 / 安全可达规避 | HJI 水平集或 PINN + Nash 审计 | RK4 Self-Play RL |
| 大规模同质群体交互 | 耦合 HJB–FPK + 阻尼 Fictitious Play | MFC / 有限主体一致性检验 |
| 参数族或输入函数族多场景泛化 | 物理信息神经算子（PI-DeepONet / PI-FNO） | 单实例 PINN 基准对照 |
| 高维黑箱仿真（无解析动力学） | PPO / SAC（多种子置信区间） | 模型基 RL + 残差控制 |

---

## 11. 统一映射关系

### 11.1 连续时间控制论与离散时间强化学习对照

| 连续时间（控制与博弈论） | 离散时间（强化学习） |
| :--- | :--- |
| 值函数 $V(t, x)$（极小化代价） | $-V_h(s)$（极大化回报取反） |
| HJB / HJI 方程 | Bellman 最优性 / 极小极大方程 |
| Hamiltonian $H(t, x, u, \lambda)$ | Bellman 算子 $\mathcal{B} Q$ |
| 协态 $\lambda(t) = \nabla_x V$ | 优势函数 $A^\pi$ / TD 误差 $\delta$ 的连续极限 |
| 最优反馈律 $u^*(t, x)$ | 最优策略 $\pi^*(\cdot \mid s)$ |
| 验证定理残差为零 | Bellman 残差为零 |
| Pontryagin 极小值原理（PMP） | 策略梯度定理 |

跨框架迁移提示：离散时间步长 $\Delta t$ 会引入截断误差，离散 Bellman 残差小并不自动等价于连续 HJB 残差小；跨框架对比时应同时汇报连续闭环代价与离散指标。

### 11.2 三条核心理论桥梁

1. **PMP 协态 $\leftrightarrow$ 策略梯度**：协态刻画代价对状态轨迹的方向导数，策略梯度是离散轨迹上的对数似然加权梯度；伴随物理信息网络（Pontryagin 算子）正是通过这一桥梁注入动力学梯度结构。
2. **HJB 验证定理 $\leftrightarrow$ PINN 物理损失**：验证定理将“最优性”转化为非负残差积分的极小化，构成了 HJB/HJI PINN 与 PIOL 物理损失的统一数学原型。
3. **微分博弈 $\leftrightarrow$ 马尔可夫博弈**：反馈信息结构下的连续时间微分博弈是离散马尔可夫博弈的 $\Delta t \to 0$ 连续极限，零和博弈对应极小极大自博弈强化学习。

### 11.3 场景到数学框架判定树

1. 是否存在第二个理性决策主体、对抗干扰或大规模群体？
   - 否 $\to$ 最优控制（第 3 节）或 PDE 伴随控制（第 3.8 节）；
   - 是，主体数量有限 $\to$ 微分博弈（第 5 节）；
   - 是，主体规模趋于无穷且同质 $\to$ 平均场博弈 / 平均场控制（第 6 节）。
2. 系统是否允许瞬时状态跳变（冲量、模式切换）？
   - 否 $\to$ 连续 ODE / SDE / PDE 框架；
   - 是 $\to$ 混合系统与 HJB–QVI 障碍框架（第 2.2、4 节）。
3. 是否要求最坏情况安全保障而非仅平均优化？
   - 是 $\to$ 零和博弈 + 可达-规避 HJI / BRT 分析（第 5.6 节）。
4. 动力学解析模型是否已知，且是否需要跨参数/函数族泛化？
   - 模型已知、单场景 $\to$ Riccati / BVP / 配点 / 伴随梯度 / PINN / Deep BSDE；
   - 模型已知、多场景参数或函数族 $\to$ PI-DeepONet / PI-FNO（第 8.4 节）；
   - 模型未知、仅有仿真器 $\to$ RL（第 7 节）。

---

## 12. 数值求解与确定性校验规范

### 12.1 通用标准三件套产物

每次沙盒求解必须输出标准三件套（位于 `runs/<run_id>/artifacts/`）：

1. `solution_artifact.npz`：轨迹、场数组、协态、独立测试集值函数评估点与标量元数据；
2. `policy_eval.py`：零重依赖的独立闭环策略接口 `eval_policy(x, t) -> (u, d)`，供校验器独立复算；
3. `metrics.json`：求解器标识、收敛状态、壁钟耗时、核心目标值与残差摘要。

### 12.2 分领域硬校验维度（`DeterministicVerifier`）

- **确定性最优控制**：SymPy 符号与维数核验；独立 `DOP853` 闭环前向积分误差（`< 1e-2`）；控制/状态约束零越界（`<= 1e-5`）；自治系统 Hamiltonian 守恒漂移（`< 1e-2`）；终端约束误差与代价复算一致；解析基准相对误差（`< 5%`）。
- **双人零和微分博弈**：包含上述全部项，外加 Isaacs 鞍点校验、LQ 共轭点爆破监测与独立单边 Best-Response 归一化 Nash 间隙 $\tilde{\varepsilon}_{\text{Nash}} < 5\%$。
- **脉冲与混合控制**：逐冲量核对跳变一致性 $x^+ = x^- + g(x^-, \upsilon)$、最小冲量位死区、最小时间间隔约束与 QVI 障碍互补条件。
- **PDE 边界/分布控制**：状态方程离散相对 $L_2$ 残差、边界匹配误差、伴随 KKT 梯度残差与控制界检查。
- **随机最优控制 / Deep BSDE**：强检 Itô 二阶扩散项 $\frac{1}{2}\operatorname{Tr}(\sigma\sigma^\top \nabla_x^2 V)$ 完整性、独立大样本蒙特卡洛终端鞅相对 MSE（`< 5e-2`）与解析/Cole–Hopf 基准误差（`< 5%`）。
- **平均场博弈（MFG）**：独立网格概率质量守恒漂移（`< 1%`）、严格非负（零容忍负密度）、耦合 HJB/FPK 残差与平均场 Exploitability 间隙（`< 5%`）。
- **PINN / 神经算子（PIOL）**：独立测试集 PDE 残差、平凡零解塌缩检测、硬边界精确性；神经算子额外核验独立未见分布内相对 $L_2$ 误差（`< 5%`）、分布外/跨分辨率误差（`< 8%`）与推理加速比。

### 12.3 校验失败闭环协议

校验返回 `FAIL` 时严禁输出“求解成功”的结论性数字，必须执行：

1. 依据 `VerificationReport.error_category`（`E0`–`E6`）定位故障层级；
2. 对照第 13 节与本地排障经验卡实施针对性补丁修复（严禁放宽阈值或篡改指标绕过门禁）；
3. 修复后重跑全部校验维度；
4. 最多 3 轮自修复，仍不通过时触发范式降级或如实交付失败归因与已尝试动作。

---

## 13. 常见失效模式与修复动作

DynOpt-Master 采用 `E0–E6` 七大顶层错误归因类别，下表将 20 类高频科研失效模式（`M01–M20`）精确映射到对应顶层类别与确定性修复动作：

| 细类 | 顶层归因 | 失效模式 | 根因 | 确定性修复动作 |
| :--- | :--- | :--- | :--- | :--- |
| M01 | `E4_SCIML_COLLAPSE` | HJB 残差极小但值函数全零 | 软终端惩罚下零解构成局部极小 | 启用硬终端 Ansatz $V=\Phi+(T-t)N_\theta$ 与残差归一化 |
| M02 | `E4_SCIML_COLLAPSE` | HJI 值函数在扭结处震荡 | 粘性解非光滑，光滑网络过拟合 | 递减人工粘性 $\varepsilon(\text{epoch})\Delta V$；换水平集或自博弈 |
| M03 | `E4_SCIML_COLLAPSE` | HJB 末期准、早期误差大 | 逆向传播因果违背 | 启用因果时间加权与逆向渐进课程 |
| M04 | `E2_SYMBOLIC` | 随机 HJB 缺二阶项或系数错 | 遗漏 Itô $\frac{1}{2}$ 扩散项 | 显式补齐 $+\frac{1}{2}\operatorname{Tr}(\sigma\sigma^\top\nabla_x^2 V)$ 并经 SymPy 复核 |
| M05 | `E2_SYMBOLIC` | MFG 质量发散或反扩散爆破 | FPK 扩散项符号写反 | 确认逆向 HJB 为 $+\frac{\nu^2}{2}\Delta V$、前向 FPK 为 $-\frac{\nu^2}{2}\Delta m$ |
| M06 | `E5_GAME_EQUILIBRIUM` | MFG 密度为负或总质量漂移 | 无约束密度预测或非守恒离散 | 采用守恒迎风格式 / Softplus 归一化层与阻尼 Fictitious Play |
| M07 | `E2_SYMBOLIC` | 反馈控制律量级差 2 倍或反号 | 代价权重与伴随/控制律系数不匹配 | 由 SymPy 依显式代价自动推导 $u^* = \arg\min_u H$ 并核对 $\lambda = \nabla_x V$ |
| M08 | `E4_SCIML_COLLAPSE` | 闭环发散或 $u^* \equiv 0$ | 值函数塌缩或梯度缩放错误 | 先排查 M01 零解塌缩，再核对代价量级与控制投影 |
| M09 | `E3_NUMERICAL_BC` | 边界或初值条件严重失配 | 多任务损失梯度失衡 | 采用硬边界结构编码或梯度归一化动态重加权 |
| M10 | `E3_NUMERICAL_BC` | 脉冲最优解落入劣质局部极小 | 凹代价、固定成本或状态-控制耦合破坏凸性 | 执行多脉冲次数/多初值全局枚举或改用 QVI 动态规划 |
| M11 | `E1_FORMULATION` | 光滑 ICMP 必要条件失效 | 含启动固定成本导致 $\upsilon=0$ 处间断 | 执行固定成本等价变换或切换 HJB–QVI |
| M12 | `E3_NUMERICAL_BC` | 脉冲解违反最小冲量位 | 遗漏推力器 MIB 死区约束 | 补齐显式死区不等式并逐脉冲核验 |
| M13 | `E3_NUMERICAL_BC` | 间接打靶 / BVP 奇异不收敛 | 伴随初值高度敏感或非线性过强 | 增大 `HOMOTOPY_STEPS` 同伦延拓，或降级直接配点法 |
| M14 | `E3_NUMERICAL_BC` | LQ 零和 Riccati 有限时爆破 | 干扰衰减水平 $\gamma_H$ 低于临界共轭点 | 提高 $\gamma_H$ 并显式报告临界共轭点与无有限值结论 |
| M15 | `E1_FORMULATION` | 脉冲博弈无可行解 | 容许脉冲时刻集合过窄或终端不可达 | 核查 HCW/非线性可达域并合理放宽触发时间窗 |
| M16 | `E6_INTERPRETATION_HALLUCINATION` | RL 单次运行结论不可复现 | 随机种子单一、缺乏基线与置信区间 | 至少多种子统计并给出置信区间与确定性基线对照 |
| M17 | `E4_SCIML_COLLAPSE` | RL 值函数发散或 Q 溢出 | 探索不足、奖励尺度过大或无目标网络 | 归一化状态/奖励、引入双 Q 目标网络、梯度裁剪与 Huber 损失 |
| M18 | `E4_SCIML_COLLAPSE` | PAMDP 混合动作双分支震荡 | 离散与连续比率因子耦合更新不当 | 分离离散/连续分支比率计算与策略更新，共享状态编码 |
| M19 | `E1_FORMULATION` | POMDP 策略次优且震荡 | 观测缺失却强套马尔可夫假设 | 扩充历史观测窗口或信念滤波，并显式声明近似边界 |
| M20 | `E5_GAME_EQUILIBRIUM` | 博弈学习策略被单边击穿 | 缺乏 Best-Response 攻防审计 | 增加 Self-Play 轮次并严格核验 $\tilde{\varepsilon}_{\text{Nash}} < 5\%$ |

---

## 14. 输出与汇报规范

### 14.1 公式书写

- 行内符号与短表达式使用 `$...$`；核心动力学、Hamiltonian、伴随方程、HJB/HJI/FPK/QVI、最优控制律使用 `$$...$$` 独立成段。
- 正文数学推导严禁用 `x**2` 等程序代码语法替代标准 LaTeX 公式。
- 耦合方程组统一使用 `\begin{cases}` 或 `\begin{aligned}` 对齐，且所有矩阵与向量维数严格自洽。

### 14.2 标准交付清单

每次完整科研求解交付应包含：

1. 问题规格摘要（状态、控制、干扰、代价、约束、时域、坐标系/保真度假设）；
2. 建模与求解范式选择理由；
3. 经 SymPy 校验的核心理论方程；
4. 数值求解器配置、网格/采样规模与容差；
5. 确定性硬校验逐项结果与真实指标；
6. 已知物理与数值局限性（维数、非光滑性、保真度简化边界）。

### 14.3 数值诚信与偏离声明

- 所有报告指标必须溯源至确定性产物，禁止编造数字或模糊估计；
- 校验未通过时如实汇报失败维度与误差数值；
- 引用外部文献公开基准值对照时，必须明确区分“外部文献参考值”与“本次实测值”；
- 若为复现外部论文而偏离本文档默认约定（例如采用非标准二次型权重、极大化收益表述、或不同 LVLH 轴序），必须在建模段显式声明换算关系。

### 14.4 可复现性要求

交付须附带求解器名称与版本、随机种子、网格或配点规模、容差设置、核心运行环境参数以及可复现的 `run_id` / 脚本路径。
