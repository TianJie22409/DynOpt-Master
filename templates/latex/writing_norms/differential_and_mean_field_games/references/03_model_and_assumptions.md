# 模型、耦合系统与单调性假设细则（differential_and_mean_field_games）

本节是第三类论文最具辨识度的核心章节，必须严格遵循“代表个体问题 → 耦合极限系统与最优反馈律 → 双扩散项反号物理铁律 → 集中编号假设”四步展开。

## 一、第一步：代表个体最优控制问题

先清晰写出单个代表个体在给定群体分布流 $m(\cdot, t)$ 下的随机或确定性最优控制问题，明确定义以下要素：
1. 状态空间 $\Omega \subset \mathbb{R}^d$（含边界条件类型：周期边界、Neumann 零通量反射边界或全空间 $\mathbb{R}^d$）与时域 $[0, T]$（或无穷时域折扣因子 $\rho > 0$）。
2. 受控状态动力学：$dX_t = b(X_t, u_t, m(t))\,dt + \nu\,dW_t$，给出控制集 $U$ 与容许策略类 $\mathcal{U}$。
3. 代价泛函结构：显式拆分三项——运行控制代价 $L(x, u)$、群体拥挤/交互耦合代价 $F(x, m(\cdot, t))$、终端代价 $G(x, m(\cdot, T))$：
   $$J(x, t; u, m) = \mathbb{E}\left[\int_t^T \big(L(X_s, u_s) + F(X_s, m(s))\big)\,ds + G(X_T, m(T)) \;\Big|\; X_t = x\right].$$
4. 值函数定义 $V(x, t) = \inf_{u \in \mathcal{U}} J(x, t; u, m)$ 与均衡概念的精确数学定义（如 Nash 均衡要求：由 $V$ 诱导的最优反馈律 $u^*$ 驱动个体演化所生成的边际密度流恰好等于事先给定的 $m$，形成不动点闭合）。

## 二、第二步：耦合后向 HJB 与前向 FPK 极限系统及最优反馈律

紧接代表个体问题，直接并排写出极限耦合系统与最优反馈律。库内标杆《Coupled HJB FPK Systems and Monotonicity in Mean-Field Games》采用标准对称展示法：
- 后向 Hamilton-Jacobi-Bellman (HJB) 方程（终值条件 $V(x, T) = G(x, m(x, T))$）：
  $$-\partial_t V(x, t) - \frac{\nu^2}{2}\Delta V(x, t) + H(x, \nabla_x V(x, t)) = F(x, m(x, t)),$$
  或按时间正向移项写作 $\partial_t V + \frac{\nu^2}{2}\Delta V - H(x, \nabla_x V) + F(x, m) = 0$。
- 前向 Fokker-Planck-Kolmogorov (FPK) 方程（初值条件 $m(x, 0) = m_0(x)$）：
  $$\partial_t m(x, t) - \frac{\nu^2}{2}\Delta m(x, t) - \operatorname{div}\!\big(m(x, t)\,\nabla_p H(x, \nabla_x V(x, t))\big) = 0.$$
- 最优反馈律并列显式给出（如二次控制代价下）：
  $$u^*(x, t) = -\frac{b}{2r}\nabla_x V(x, t).$$

若是有限玩家微分博弈，须明确写出全部玩家耦合的 HJB 方程组或零和 HJBI 方程，并标清每位玩家的信息结构（开环控制 $u_i(t)$ vs 马尔可夫反馈律 $u_i(t, x)$）。

## 三、第三步：双扩散项符号相反硬铁律（必须显式写入正文或 Remark）

无论采用 $-\partial_t V - \frac{\nu^2}{2}\Delta V$ 还是 $\partial_t V + \frac{\nu^2}{2}\Delta V$ 写法，在将时间导数置于同一侧（如 $\partial_t V$ 与 $\partial_t m$ 同号）时，HJB 方程带 $+\frac{\nu^2}{2}\Delta V$（时间反演抛物扩散），FPK 方程带 $-\frac{\nu^2}{2}\Delta m$（时间正向抛物扩散），二者符号必然相反。

必须在模型章写明这一结构性质并附物理与数值警示句（库内标配表达）：
> Note the opposite signs of the diffusion terms in the coupled system: $+\frac{\nu^2}{2}\Delta V$ in the backward HJB equation and $-\frac{\nu^2}{2}\Delta m$ in the forward FPK equation. Flipping either sign causes numerical instability (backward-in-time anti-diffusion) and violates physical Fokker-Planck probability conservation.

同时说明零通量 Neumann 边界条件 $\nabla_x V \cdot \mathbf{n} = 0$ 与 $\left(\frac{\nu^2}{2}\nabla_x m + m\nabla_p H\right)\cdot \mathbf{n} = 0$ 是保证总质量 $\int_\Omega m(x, t)\,dx \equiv 1$ 守恒的必要条件。

## 四、第四步：集中编号假设环境（独立 `assumption` 环境）

将全部正则性、增长性与单调性前提一次性放入编号的 `assumption` 环境中，命名清晰，后文定理只引用标号，绝不在定理内部重复抄写：
- `Assumption 1 (Regularity and Initial Distribution)`: 域 $\Omega$ 光滑有界（或周期环面 $\mathbb{T}^d$），哈密顿量 $H(x,p)$ 连续可微且关于 $p$ 严格凸，初始分布 $m_0 \in C^\infty(\Omega)$ 满足 $m_0(x) \ge 0$ 且 $\int_\Omega m_0(x)\,dx = 1$。
- `Assumption 2 (Lasry-Lions Monotonicity)`: 耦合代价 $F$ 与终端代价 $G$ 满足 Lasry-Lions 单调性条件，即对任意两个容许密度 $m_1, m_2$ 均有
  $$\int_\Omega \big(F(x, m_1) - F(x, m_2)\big)(m_1(x) - m_2(x))\,dx \ge 0, \qquad \int_\Omega \big(G(x, m_1) - G(x, m_2)\big)(m_1(x) - m_2(x))\,dx \ge 0.$$
- 紧跟一句物理直觉解释：该条件刻画“拥挤厌恶”（crowd aversion），也是排除多均衡分岔、保证 Nash 均衡唯一性的核心机理。
