# 库内证据来源与横向对照表（learning_theory_and_online_learning）

本文件汇总第七类规范依托的本地文献库真实样本与可复用句式，仅在需要查对标先例时按需加载。

## 一、核心样本横向对照表

| 样本简称 / 标题 | 研究主题 | 核心规范先例与精确证据 |
| :--- | :--- | :--- |
| 《Nearly Optimal Regret for Decentralized Online Convex Optimization》 | 去中心化 OCO 上下界 | 贡献条目精写：Theorem 4 给出 $\Omega(n\rho^{-1/2})$ 下界，匹配 AD-FTAL 的 $O(n\rho^{-1/2}(\log n)\log T)$ 上界直至 polylog 因子，且点明首次揭示谱隙对 D-OCO 的下界影响；§4 正文证明取舍：`"We here present the proof of Lemmas 2 and 3, and the omitted proofs can be found in the appendix."` |
| 《Improved Dynamic Regret for Online Frank-Wolfe》 | 动态遗憾与 OFW 分析 | §4 正文只证核心引理并点明分析创新点：`"In this section, we only prove Lemma 3, Theorem 2, and Theorem 4. The omitted proofs are provided in the appendix. Compared with the existing analysis of OFW ..., the main novelty of our analysis is based on an appropriate way to incorporate the convergence property of one FW iteration."` |
| 《Online Convex Optimization with a Separation Oracle》 | 附录目录与按对象命名标杆 | 附录开头单设 `"Contents of Appendix"` 逐条列出 Appendix C 到 E 所证对象；节标题严格写作 `"Appendix E. OCO Analysis: Proof of Theorem 4.1"`，并在节首依次交代 E.1 归约引理 Lemma 4.1 到 E.3 完整证明 |
| 《Reconstructing weighted voting schemes from partial information about their power indices》 | 常规计算精确定位去处 | 原句范式：`"The proofs of Lemma 47 and Lemma 48 are a sequence of routine calculations and are given in Appendix I."` |
| 《The Real Price of Bandit Information in Multiclass Classification》 | 多分类 Bandit + 开放问题 | 专门设置 §1.3 `"Open problems and future work"` |
| 《Self-Concordant Perturbations for Linear Bandits》 | 自协调线性 Bandit + 未来方向 | 设 §7 `"Future Directions"` 精准收束理论扩张方向 |
| 《Active Observing in Continuous-time Control》 | 连续时间主动观测开放方向 | 一段精列三条理论方向：同期优化多次观测、联合优化动作轨迹与观测时刻、理论刻画最优观测策略结构 |
| 《Finite-Sample Convergence Bounds for TRPO in Mean Field Games》 | MFRL 有限样本界 + 短实验 | 贡献两条给 exploitability 上界与 $\tilde O(1/\epsilon^6)$ 交互复杂度；§3 用克制短节 `"Numerical experiments validating the efficiency and effectiveness of our approach in representative MFRL settings"` 做辅助验证 |
| 《DISTRIBUTIONS AS ACTIONS》（Assumption 3.1） / 《Value Approximation for Two-Player General-Sum Differential Games with State Constraints》 | 假设集中与公开问题透明交代 | Assumption 3.1 集中给紧性与连续性；后篇在 Notations 后立刻声明只研究 best-response 策略因为一般均衡存在性仍为公开问题 |
| 《Information Directed Sampling and Bandits with Heteroscedastic Noise》 | 异方差噪声 Bandit 界 | 全参数依赖定理陈述与信息论上下界分析参考 |

## 二、常见复用句式速查

1. 紧性配对句：`"Theorem 4 establishes a minimax lower bound of \Omega(...), matching our upper bound of O(...) up to polylogarithmic factors in T and n."`
2. 附录组织导读句：`"This appendix provides the complete proof of Theorem X. We begin in Appendix E.1 by proving the key reduction in Lemma Y, and combine it with the concentration estimate in Appendix E.2 to conclude Theorem X in Appendix E.3."`
