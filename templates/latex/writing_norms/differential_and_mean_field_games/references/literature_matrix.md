# 库内证据来源与横向对照表（differential_and_mean_field_games）

本文件汇总第三类规范所依托的本地文献库真实样本与代表教材，仅在写作过程中需要查对标先例与精确句式出处时按需加载。

## 一、核心样本横向对照表

| 样本简称 / 标题 | 子型定位 | 核心规范先例与可复用范式 |
| :--- | :--- | :--- |
| 《Coupled HJB FPK Systems and Monotonicity in Mean-Field Games》 | 耦合 PDE 分析与守恒审计 | 摘要直接点出质量守恒、密度非负、Lasry-Lions 单调性唯一；模型章将后向 HJB、前向 FPK 与最优反馈律 $u^*(x,t)=-\frac{b}{2r}\nabla_x V(x,t)$ 并列；标配双扩散反号警示句；独立 `assumption` 写 Regularity & Lasry-Lions Monotonicity；三合一主定理作为数值自检标尺 |
| 《Numerical Methods for Mean Field Games and Mean Field Type Control》 | 结构保持有限差分/半拉格朗日 | §3.2 Remark 3.5 及收敛段：离散算子互为伴随、网格密度非负、总质量 $h\sum_i M_i^n$ 按构造守恒、隐式格式无时间步限制；收敛性严格区分“唯一经典解+加强单调性”与“一般弱解”两类前提 |
| 《A stochastic differential game approach toward animal migration》 | 随机微分博弈 + 数值四性质 | §1 P.4 标配四性质顺序句：“stability, consistency, monotonicity, and convergence (Oberman 2006; Forsyth and Vetzal 2012) ... in the viscosity sense (Crandall et al. 1992)”；正文显式设模型局限讨论（“Limitations of the model are also discussed in this paper”） |
| 《A Mean-Field Game Control for Large-Scale Swarm Formation Flight in Dense Environments》 | 大规模集群神经 MFG 控制 | §4 开篇先写验证目标与基线分工（verify effectiveness and robustness → compare against baseline methods）；给出完整代价/几何权重（$c_1=0.5, c_2=5, l_1=5, l_2=10, l_3=5$）、三隐层 100 单元网络、ResNet 与 skip connection 权重 |
| 《Finite-Sample Convergence Bounds for Trust Region Policy Optimization in Mean Field Games》 | 学习型 MFG 样本复杂度 | 贡献两条严格对应定量界：exploitability 上界 + 有限样本变体至多 $\tilde O(1/\epsilon^6)$ 次环境交互达 $\epsilon$-MFNE；§3 配克制的数值实验验证效率与有效性 |
| 《An Introduction to Mean Field Game Theory》 / 《Lecture Notes on Mean Field Games》 | 理论基础讲义 | 标准记号体系、代表个体最优控制到耦合 PDE 的启发式推导、Lasry-Lions 单调性证明模板与弱解框架 |
| 《Probabilistic Theory of Mean Field Games with Applications I/II》 | 概率论与主方程专著 | McKean-Vlasov FBSDE、共同噪声（common noise）、有限 $N$ 粒子混沌传播（propagation of chaos）与 Master Equation 扩张参考 |

## 二、常见复用句式速查

1. 扩散项反号警示句：`"Note that the diffusion terms enter with opposite signs in the backward HJB equation and the forward FPK equation; flipping either sign induces numerical instability and violates physical Fokker-Planck mass conservation."`
2. 数值自检标尺句：`"To quantitatively audit numerical solvers for the coupled system, total mass conservation and density nonnegativity are monitored across all time steps alongside mesh-refinement convergence orders."`
3. 隐式结构保持 Remark 句：`"The discrete monotonicity guarantees nonnegativity of the grid density M, the adjoint discrete transport preserves total mass by construction, and the implicit formulation imposes no CFL restriction on the time step."`
