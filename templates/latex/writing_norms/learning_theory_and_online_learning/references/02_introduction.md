# 引言、带率贡献条目与既有界对比表细则（learning_theory_and_online_learning）

## 一、Section 1 结构排布（Introduction + 1.1 Contributions + 1.2 Related Work）

学习理论论文的引言高度紧凑，通常在首页至第 2 页内即亮出全部核心定理的精确率与与既有最好结果的正面对比表：

1. 背景与核心理论问题（1 到 2 段）：直接切入设定（交互协议、反馈类型：全信息/Bandit 反馈/分离预言机/通信拓扑），说明决定该问题统计难度的核心几何或谱参数（如 $T, K, d, \rho$、路径变差 $P_T$ 或方差代理）。
2. `1.1 Contributions`（强制带精确率并与既有界逐条对照）：
   - 严禁出现不带率的空泛贡献！每条贡献必须写出精确阶、对应定理号以及相对既有最好界的改进或紧性。
   - 库内标杆范例 1（《Nearly Optimal Regret for Decentralized Online Convex Optimization》）：
     > Theorem 4 establishes a lower bound of $\Omega(n\rho^{-1/2})$, which matches the $O(n\rho^{-1/2}(\log n)\log T)$ regret of our AD-FTAL up to polylogarithmic factors. To the best of our knowledge, this paper provides the first lower bounds that reveal the effect of the spectral gap on D-OCO.
   - 库内标杆范例 2（《Finite-Sample Convergence Bounds for TRPO in Mean Field Games》）：两条贡献分别精确给出 exploitability 收敛上界与 `"finite-sample variant requires at most \tilde{O}(1/\epsilon^6) environment interactions to reach an \epsilon-MFNE"`。
3. 强推 Table 1（既有界横纵对比表）：将本文算法与 5 到 8 篇核心前作并排列表，列项包含：Setting / Feedback、Assumptions（强凸/光滑/有界梯度/异方差）、Upper Bound、Lower Bound / Tightness、Per-round Complexity（如仅需线性最小化预言机 LMO 或投影），让审稿人 10 秒内确认本文的真实增量。
4. `1.2 Related Work`（可与引言融合或单列）：按分析技术与假设强弱归类，精准指出现有证明技术为何卡在某个次优因子（例如现有 OFW 分析未能有效利用单步 Frank-Wolfe 迭代收缩性质）。
5. 组织路线图段（硬必备）：明确指出 Preliminaries、Main upper bounds、Lower bounds、核心证明思路与 Appendix 目录所在位置。
