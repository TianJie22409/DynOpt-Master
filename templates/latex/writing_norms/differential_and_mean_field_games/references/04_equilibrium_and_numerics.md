# 均衡分析与数值/学习方法细则（differential_and_mean_field_games）

## 一、均衡分析章：三合一主定理与自检接口

在模型与单调性假设之后，先给出均衡主定理（建议采用“唯一性 + 质量守恒 + 密度非负”三合一结构，或存在性引理接三合一主定理）：

1. 每条定理前必须有 1 句铺垫句，说明该定理在整个逻辑链条中的作用（例如由 Lasry-Lions 能量对偶恒等式导出均衡唯一性）。
2. 三合一主定理标准陈述涵盖三条可验证结论：
   - (i) 唯一性（Uniqueness）：在 Assumption 1–2 下，耦合 HJB-FPK 系统至多存在唯一（经典或弱）Nash 均衡对 $(V, m)$；
   - (ii) 质量守恒（Mass Conservation）：对任意 $t \in [0, T]$，$\int_\Omega m(x, t)\,dx = \int_\Omega m_0(x)\,dx = 1$；
   - (iii) 密度非负性（Density Nonnegativity）：若 $m_0(x) \ge 0$，则对任意 $(x, t) \in \Omega \times [0, T]$ 有 $m(x, t) \ge 0$。
3. 必须紧接一段方法衔接句，点明这两条物理不变性正是后文数值求解器的硬自检标尺（对标库内原文："To quantitatively audit numerical solvers for the coupled HJB-FPK system, mass conservation and density nonnegativity serve as mandatory invariants alongside PDE residual accuracy."）。
4. 若涉及脉冲/停时耦合微分博弈，在此节或紧随其后给出验证定理（Verification Theorem），明确构造反馈均衡控制并说明验证条件。

## 二、网格型数值格式章（有限差分 / 半拉格朗日 / 隐式伴随格式）

网格型 MFG 数值论文必须严格遵循“先给离散格式 → 再按固定次序证四性质 → 专写结构保持 Remark → 区分两类收敛前提”四段体例：

1. 离散格式显式写出：定义空间网格步长 $h$、时间步长 $\Delta t$、网格函数 $(U_i^n, M_i^n)$、单调一致数值哈密顿量 $\tilde{H}$ 与离散输运/扩散算子，并明确写出离散 HJB 与离散 FPK 的对偶构造关系（FPK 离散矩阵为 HJB 线性化算子的转置/伴随）。
2. 四项理论性质严格按以下固定顺序逐条分析并引用标准理论文献：
   - Step 1 Stability（稳定性，如 $L^\infty$ 界或极大值原理）；
   - Step 2 Consistency（局部截断一致性）；
   - Step 3 Monotonicity（单调性，保证离散比较原理成立）；
   - Step 4 Convergence（收敛性，通过 Barles-Souganidis 框架逼近粘性解）。
   - 库内标准表述模板（对标《A stochastic differential game approach toward animal migration》§1 P.4）：
     > The four properties—stability, consistency, monotonicity, and convergence (Oberman, 2006; Forsyth & Vetzal, 2012)—are analyzed in sequence, demonstrating that the discrete scheme approximates solutions to the coupled HJB/HJBQVI system in the viscosity sense (Crandall et al., 1992).
3. 专设一条结构保持 `Remark`（不可省！对标《Numerical Methods for Mean Field Games and Mean Field Type Control》§3.2 Remark 3.5）：必须逐条点明四件结构性质：
   - 离散 HJB 与离散 FPK 算子互为伴随（discrete adjointness）；
   - 单调性保证离散网格密度函数 $M_i^n \ge 0$ 恒非负；
   - 由转移算子 $T$ 的构造方式直接保证离散总质量 $h\sum_i M_i^n = h\sum_i M_i^0 = 1$ 精确守恒；
   - 隐式离散格式无 CFL 时间步长限制（no restriction on the time step since the scheme is implicit）。
4. 收敛性结论必须区分两类前提（严禁混为一谈）：
   - 当连续耦合系统存在唯一经典解且满足加强的单调性条件时，离散解强收敛到唯一经典解（并可给出误差阶）；
   - 在一般低正则性或无经典解前提下，沿子列收敛到耦合系统的弱解（或粘性解-分布解对）。
5. 非线性耦合系统迭代求解器说明：写明外层耦合迭代策略（如阻尼不动点、Fictitious Play、增广拉格朗日 ADMM 或带连续延拓的 Newton 法）及停止容差 $\epsilon_{\text{tol}}$。

## 三、学习型与高维神经 MFG 方法章（子型 C 专用条款）

当使用深度学习或强化学习求解高维集群 MFG 时，补充以下要素：
1. 给出架构图与网络参数化（例如用 ResNet + skip connection 参数化值函数或势能场，显式写出控制律如何由自动微分 $\nabla_x V_\theta$ 生成，保证物理一致性）。
2. 若含样本复杂度或策略梯度理论（对标《Finite-Sample Convergence Bounds for TRPO in Mean Field Games》）：
   - 先精确定义 exploitability $\mathcal{E}(\pi, \mu)$ 与 $\epsilon$-MFNE；
   - 将主结果拆为两步：精确模型下的 exploitability 线性/次线性衰减界 + 有限样本估计下的总环境交互复杂度（如至多 $\tilde O(1/\epsilon^6)$ 次交互达到 $\epsilon$-MFNE）；
   - 交代所依赖的强单调/正则化与探索覆盖假设，长证明放入附录并按所证定理命名。
