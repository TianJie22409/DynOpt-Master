# 上界主结果、配对下界与正文证明取舍细则（learning_theory_and_online_learning）

## 一、Section 3 Main Results（上界定理写法）

1. 定理陈述前必须有 1 句铺垫句，点明该定理针对哪种设定与算法、使用了哪几条集中假设编号（仅引编号如 `Under Assumptions 1–3`）。
2. 全参数依赖显式写全：定理中的渐近界或显式非渐近常数必须写清所有问题参数依赖（$T, K, d, n, \rho, \gamma, \epsilon, \delta$），严禁把维度 $d$ 或谱隙 $\rho$ 藏进大 $O$ 常数里而不做任何声明。
3. 每条主定理后紧跟一段 **Comparison with prior bounds**（与既有界的精准对比）：
   - 逐项比较在 $T$、维度 $d$、谱隙 $\rho$、动态路径变差 $P_T$ 或样本精度 $\epsilon$ 上各自提升了多少阶；
   - 交代是否放宽了前作所需的强假设（如去除了投影预言机、放宽了同方差噪声或去掉了已知 $T$ 的先验要求）。

## 二、Section 4 Lower Bounds / Impossibility（与上界成对出现）

1. 成对原则：提出新算法上界后，必须配对给出信息论下界或不可行性结果（如 Le Cam 两点法、Assouad 引理、Fano 不等式或 Yao 极小极大原理构造难例），或清晰对照既有最优下界以定位紧性。
2. 紧性标准措辞：明确指出上界与下界的匹配程度，例如：
   - `"matches the minimax lower bound up to polylogarithmic factors"`（紧至多对数因子）；
   - `"tight in both T and the spectral gap \rho, leaving an O(\sqrt{d}) gap as an open problem"`（坦诚指出尚未闭合的因子差距）。

## 三、正文证明取舍范式（留核心引理与创新点，其余明示转附录）

受篇幅与可读性限制，正文绝不堆砌十页机械代数推导，而必须只保留最体现证明创新点的核心引理与证明骨架，并用极其清晰透明的句式交代其余证明的去处：

- 库内标杆范例 1（《Improved Dynamic Regret for Online Frank-Wolfe》§4）：
  > In this section, we only prove Lemma 3, Theorem 2, and Theorem 4. The omitted proofs are provided in the appendix. Compared with the existing analysis of OFW, the main novelty of our analysis is based on an appropriate way to incorporate the convergence property of one FW iteration.
- 库内标杆范例 2（《Nearly Optimal Regret for Decentralized Online Convex Optimization》§4）：
  > We here present the proof of Lemmas 2 and 3, and the omitted proofs can be found in the appendix.

关键要点：正文必须把 **main novelty of the analysis**（为什么旧证明套不上去、新引理是怎么绕开瓶颈的）讲透，让理论审稿人读完正文就能确信证明成立。
