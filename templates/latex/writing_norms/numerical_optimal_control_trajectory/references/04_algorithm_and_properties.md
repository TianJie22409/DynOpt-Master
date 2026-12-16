# 算法设计与理论性质细则（numerical_optimal_control_trajectory）

## 一、算法章（Section 3）：分步编号 + 动机说明 + 理论对应

1. 步骤编号铁律（Step 1 / Step 2 / Step 3 或 `Algorithm 1`）：
   - 每一步必须同时回答两件事：“这一步算什么（精确子问题公式/输入输出）”和“为什么要这样算（几何或数值动机）”，严禁只贴一段黑箱伪代码。
   - 库内标杆范例（Koenig & D'Amico《Fast Algorithm for Fuel-Optimal Impulsive Control of Linear Systems with Time-Varying Cost》§I P.3）：把核心三步写得极其透彻——
     - Step 1：基于可达集（reachable set）外法向量的先验估计生成初始候选脉冲时刻集合；
     - Step 2：通过迭代细化候选时刻与外法向量，直至最优化条件满足预设容差；
     - Step 3：在收敛后的候选时刻集合上求解一个低维二次规划/凸规划，得到全局最优脉冲序列。
2. 完整 `Algorithm 1` 伪代码：包含清晰输入（问题参数、容差 $\epsilon$、最大迭代数 $K_{\max}$）、初始化、主循环更新、停机判据与输出，并与正文 Step 1/2/3 编号一一对应。
3. 与既有经典理论的对应关系（重要加分项）：
   - 若算法本质上等价于或推广了经典最优控制理论，必须专辟一段或一条 Remark 写清对应关系与几何直觉。
   - 证据：Koenig & D'Amico 专门将所提半无限凸规划（semi-infinite convex program）的对偶变量与 Lawden 经典的 primer vector 理论建立精确对应，并给出时间不变情形下的可达集支撑超平面几何解释。

## 二、性质章（Section 4）：性质必须落到“工程可用与实时性”上

第四类论文的性质章不是为了堆砌抽象定理，而是直接回应审稿人对“收敛吗、最优吗、能在线跑吗、大规模会爆吗”四大核心拷问，至少覆盖以下要素：

1. 全局最优性或有界次优性（Global Optimality / Bounded Sub-optimality）：
   - 给出目标值与全局最优值 $J^\star$ 之间的上界误差估计 $J(u^{(k)}) - J^\star \le \delta_k$，并证明 $\delta_k \to 0$ 或给出显式紧界。
2. Anytime 迭代可行性与实时适配声明（强推荐标配句）：
   - 若算法在中间迭代即可产出满足约束的可行解，必须显式强调其对在线实时控制的决定性意义。
   - 库内原句范例（Koenig & D'Amico）：`"Each iteration provides a feasible solution with bounded sub-optimality, making the algorithm well-suited to real-time applications where computation time is strictly limited."`
3. 有限步收敛或收敛阶（Convergence & Iteration Bound）：
   - 给出收敛速率（线性/超线性/二次收敛）或达到 $\epsilon$-最优所需迭代次数上界 $K(\epsilon)$。
4. 理论时间复杂度 $O(\cdot)$（必须显式写出并交代稀疏/阶数条件）：
   - 按单次迭代算子分解计算复杂度（如矩阵分解、QP 求解、并行前向/后向扫），给出闭式大 O 表达式并标出各参数相对大小关系。
   - 库内证据（开关布尔网络最优控制篇 §VI）：给出精确理论复杂度 $O(zKMN^2)$，并紧跟关键注释说明 $K \le N$ 且实际工程中通常 $K \ll N$，同时在 Table I 中与既有方法的复杂度阶逐行对比。
5. 若含并行计算（如 DiLQR / GATO / 拓扑并行）：显式给出串行复杂度 $O(H)$ 与并行深度 $O(\log H)$（或 $O(H/P + \log P)$）的理论加速比模型。
