# 库内证据来源与横向对照表（numerical_optimal_control_trajectory）

本文件汇总第四类规范依托的本地文献库真实样本与可复用写法范例，仅在需要查对标先例时按需加载。

## 一、核心样本横向对照表

| 样本简称 / 标题 | 核心定位 | 可复用写作范式与精确证据 |
| :--- | :--- | :--- |
| 《Fast Algorithm for Fuel-Optimal Impulsive Control of Linear Systems with Time-Varying Cost》（Koenig & D'Amico） | 半无限凸规划 + 实时脉冲控制 | §I P.3 三步算法与动机写清（可达集外法向先验→迭代细化→QP 求解）；标配 anytime 实时性质句（“each iteration provides a feasible solution with bounded sub-optimality, making the algorithm well-suited to real-time applications”）；将半无限凸规划与 primer vector 理论及可达集几何对应；四步分步验证（“The proposed algorithm is validated in four steps”） |
| [8.pdf](data/papers/8.pdf)（MPSP / QS-MPSP 谱系） | 引言谱系定位表先例 | P.2 Table 1 将本文算法放进既有方法谱系并按核心属性逐列对照，一表立住差异化定位 |
| [2.pdf](data/papers/2.pdf)（AOG-VIT 轨迹优化） | 初值敏感性表先例 | Table 1 `"Effect of the initial guess X_0 on the converged AOG-VIT solution"`：列出初始化 $\Delta t$ 比例、SQP 迭代次数（62 vs 59）、$\Delta V^\star$、$T^\star$，直接回应初值敏感性质疑 |
| DiLQR | 并行 iLQR + 误差棒消融先例 | §5.3 ablation 逐一去掉并行化与前向算法，画 `"Computation Time (s) vs. horizon"` 曲线，图注写明 `"Error bars measure standard error across 5 samples"` |
| BI-LEVEL PINN（附录 G.2） | 公平计时与省略基线声明先例 | 写清 5 random seeds 报 mean±std；神经求解器在单张 2080 Ti 上跑、参考 FEM 在 8 线程 CPU（i5-11300H）上跑并报网格规模；透明说明 `"We omit PI-DeepONet for time comparison because it uses a pre-trained operator network"` |
| 开关布尔网络与有限时域布尔网络最优控制篇 | 理论复杂度与实测平台并列先例 | §VI 给出精确复杂度 $O(zKMN^2)$ 并注 $K \le N$ 且通常 $K \ll N$，用 Table I 与既有工作并列对比；明确实验平台 Python 3.7、Core i7-3770、16 GB RAM、Windows 10 及规模 $N=512, M=16$ |
| 《Physics-Informed Extreme Theory of Functional Connections Applied to Optimal Orbit Transfer》 | 极速配点轨道转移 | 结合约束嵌入与极速最小二乘求解，强调毫秒级速度与高精度并存 |
| 《Geometrically Constrained Trajectory Optimization for Multicopters》 / 《The Trajectory Bundle Method》 / GATO / DiffOG / Topology-Driven Parallel TO | 机器人与并行轨迹优化族 | 强调几何可行走廊、轨迹束/拓扑并行、GPU 批量实时频率与非凸避障鲁棒性 |

## 二、常见复用句式速查

1. 四步验证开篇句：`"The proposed algorithm is validated in four steps: (i) implementation verification against an analytical benchmark, (ii) challenging nonlinear/constrained scenarios, (iii) head-to-head comparison with state-of-the-art solvers under matched tolerances, and (iv) scalability and real-time runtime assessment."`
2. 公平计时与省略基线句：`"All timing benchmarks are repeated across 5 independent runs to report mean and standard deviation on explicitly specified hardware and reference tolerances. Method X is omitted from wall-clock comparison because it relies on an offline pre-trained surrogate whose amortization is not directly comparable."`
