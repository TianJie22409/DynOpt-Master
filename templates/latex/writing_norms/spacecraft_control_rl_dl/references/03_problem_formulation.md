# 问题建模与主体模型细则（spacecraft_control_rl_dl）

## 五、问题建模与主体模型

库内次序高度一致，严格按以下 9 项逐项展开，不可跳步或颠倒：

1. 坐标系与参考系：明确定义惯性系（ECI/J2000）与局部轨道系（LVLH / Hill / RSW），逐轴给出物理方向（如 $x$ 沿径向向外、$y$ 沿轨道切向飞行方向、$z$ 沿轨道法向角动量方向）与参考轨道角速度 $n = \sqrt{\mu / a^3}$。
2. 显式建模假设：集中列出物理假设并交代工程合法性（如目标位于圆/近圆轨道、相对距离远小于地心距、高推力化学推进采用瞬时脉冲近似；证据：《A hybrid model for robust impulsive control applied to spacecraft rendezvous》§1 P.2 用 “the planning phase ... adopts the impulsive maneuver approximation ... thus justifying our impulsive approach” 说明假设合理性）。
3. 动力学方程：逐分量写出 ODE/混合系统方程，明确注明是否线性化、是否包含 $J_2$ 摄动或大气阻力、以及数值积分器类型（RK4 / DOP853 / 辛积分 / JAX 并行积分）并引用来源文献。
   - 证据：《A Hybrid Dynamical System Approach to the Impulsive Control of Spacecraft Rendezvous》§II P.1 直接给 HCW 三式并定义 $r=(r_x,r_y,r_z)$、$v$、$n$ 的物理意义；[1.pdf](data/papers/1.pdf) 用 $J_2$ 摄动动力学并说明积分器与坐标系。
4. 状态向量与分块：写清 $x(t)$ 或轨道根数/改进春分点根数（COE/MEE）各分量定义与维数，说明为何选用该状态表示（如避免奇异或便于归一化）。
5. 控制形式与脉冲表示：先写连续推力或状态跳变方程 $v(t_k^+) = v(t_k^-) + \Delta v_k$，再明确控制输入是固定时刻离散脉冲、变时间间隔脉冲 $[ \Delta v_k, \Delta t_k ]$，还是低推力连续控制向量。
6. 代价泛函与物理约束：按统一编号公式依次给出：
   - 目标泛函：总速度增量 $J = \sum_{k=1}^{M} \|\Delta v_k\|_2$ 或燃料消耗 $\Delta m$；
   - 控制/脉冲幅值约束：$|\Delta v_{k,j}| \le I_{\max}$ 或 $\|\Delta v_k\|_2 \le \Delta v_{\max}$；
   - 时间与间隔约束：$\Delta t_{\min} \le t_k - t_{k-1} \le \Delta t_{\max}$，总时域 $t_M \le t_f$；
   - 终端交会/拦截约束与可选安全/避碰路径约束（如视线走廊、保持区、推力器死区）。
   - 证据：Ren 2025 §2.2 式 (5)(6)(7) 分别写终端条件、相邻脉冲时间间隔约束 $\Delta t_{\min}\le t_i-t_{i-1}\le\Delta t$、三轴幅值上限 $|\Delta v_j|\le I_{\max}$（P.5）；Xu 2024 §2.1 式 (1)(2)(3) 写总 $\Delta v$ 目标、幅值上限与终端根数约束（P.2）。
7. MDP / PAMDP 五元组定义：逐项写清 $\langle \mathcal{S}, \mathcal{A}, \mathcal{P}, \mathcal{R}, \gamma \rangle$：
   - 状态观测 $s_t$（含归一化/无量纲化规则与剩余时间 $t_f - t$ 等关键特征）；
   - 动作空间 $a_t$（纯连续、纯离散、或参数化混合动作 $(k, x_k)$）及原始网络输出到物理动作的缩放公式；
   - 状态转移 $\mathcal{P}$ 与 episode 终止条件（成功捕获、超时、越界或碰撞）；
   - 奖励函数 $r_t$ 的每一分项（密集引导项、燃料消耗项、终端稀疏奖励、约束违约罚项）与权重记号；
   - 折扣因子 $\gamma \in (0, 1]$ 的取值说明。
   - 证据：Xu 2024 §3.2 明写 episode 取 $N$ 个等间隔时间步、状态含当前时刻 $t$ 与自身和目标根数、动作是脉冲矢量、回报含单步燃料与根数偏差（P.4）；Ren 2025 §3.3 给动作的分量定义与缩放（p.8）。
8. 代价与回报的符号对齐声明（强制条款）：必须显式写清“原最优控制代价 $J$（极小化）”与“RL 累积回报 $\sum \gamma^t r_t$（极大化）”之间的精确符号与单调对应关系，缺此句审稿人必追问符号与最优性等价性。
   - 证据：Ren 2025 §3.3.2 把总燃料 $\Delta f_{\text{total}}$ 与总回报直接挂钩并写明“$\Delta f_{\text{total}}$ 越小、总回报越大”（p.9）；Xu 2024 §5.1 把目标函数 Eq. (26) 与 RL 回报的构成对应起来（P.6）。
9. 约束处置机制显式声明（强制条款）：每一类约束必须交代落在以下三类机制中的哪一种，绝不含糊：
   - 硬映射内嵌（如 $\tanh$ / sigmoid 缩放至 $[I_{\min}, I_{\max}]$ 或 $[\Delta t_{\min}, \Delta t_{\max}]$，零违约）；
   - 环境动力学/终止条件截断（如剩余时间不足自动收口到终端 Lambert 交接）；
   - 奖励软惩罚项（须说明违约率统计指标）。
   - 证据：Ren 2025 p.8 明写通过缩放使约束被 “strictly adheres to the constraint requirements, avoiding the need for complex computations associated with constraint considerations”。

算例量级必须可复算判断：必须给出完整物理量纲（km、m/s、h、kg）或无量纲化基准单位（特征长度 $L^*$、特征时间 $T^*$、特征速度 $V^*$）的显式换算。证据：Xu 2024 §5.1 给 $t_f=12$ h、$\Delta t=0.5$ h、$\Delta v_{\max}=0.1$ km/s（P.6），读者可据此直接核验脉冲次数与可行性；[AW-EL-PINNs] 的 Example 5 用 Heydari 无量纲交会算例，给 $x_0=[0,0.0784,0.1034,0.0381,0.1823,0.0160]^\top$、$T=1$ 与逐分量动力学，读者可复算。

配额：6 到 10 个编号公式、1 到 2 个定义、1 到 2 个 Remark、0 定理、0 长推导。
