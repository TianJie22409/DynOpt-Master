# 摘要与关键词细则（numerical_optimal_control_trajectory）

## 一、三件套硬锚摘要结构（180 到 250 词，单段 4 到 6 句）

第四类论文的摘要高度务实，审稿人前 30 秒只看三件事，缺一不可：
1. 问题背景与既有求解器瓶颈（1 句）：点出轨迹优化或最优控制问题面临的维度、非凸性、初值敏感性或在线计算瓶颈。
2. 算法类型与核心机制（1 到 2 句）：明确算法所属类型（如半无限凸规划、序列凸化、并行差分动态规划、极速配点或拓扑并行优化）及其核心加速或松弛机制。
3. 数学保证类型（1 句）：精确点明算法具备哪类保证——全局最优性（global optimality）、有界次优性（bounded sub-optimality）、每次迭代可行性（anytime feasibility）或线性/多项式时间复杂度（linear-time scaling with horizon）。
4. 速度或精度量级锚点（1 句）：给出 1 到 2 个已由实验核验的量化结果（例如求解毫秒级耗时、相对标准 NLP/FEM 参考解的加速倍数、或在多组初值扰动下的最优性误差量级）。

## 二、硬性红线

1. 零超参细节：摘要中不得出现学习率、惩罚系数具体取值、网格步数列表或线程数细节。
2. 零数学公式与未定义符号：禁止在摘要里写 `$O(N)$`、`$X_0$`、`$\Delta V^\star$` 等公式或符号，用自然学术英语表述（如 "linear time complexity in the horizon length"、"sub-millisecond online runtime"、"at least an order-of-magnitude speedup"）。
3. 零文献引用：严禁在摘要中出现 `\cite{...}`。
4. 禁止空喊“更快”：必须给出有参照对象的量化速度或精度锚点（如 "achieving a 15-fold speedup over sequential quadratic programming while maintaining sub-0.1% optimality gap"）。

## 三、关键词建议

给出 5 到 7 个精准检索词，覆盖“控制/轨迹对象 + 数值算法族 + 关键保证/特性”，例如：`Trajectory optimization; Impulsive optimal control; Semi-infinite convex programming; Bounded sub-optimality; Real-time optimization; Initial guess sensitivity`。
