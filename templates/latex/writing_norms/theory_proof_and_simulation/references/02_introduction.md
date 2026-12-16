# 理论论文引言写作细则（theory_proof_and_simulation）

## 三、引言

固定五段式，段序不可改，重点在于“技术必要性论证”与“定理路线清晰”：

1. 第 1 段（领域背景段，10% 到 15%）：简练交代数学模型类别与工程/经济/生物应用动机（1 到 3 句即可，切忌铺陈过长背景故事）。
2. 第 2 段（已有结果综述段，30% 到 35%）：按**“系统类型（确定/随机）× 控制集合（单方脉冲/双方脉冲/连续与脉冲混合/切换/停时）× 结果类型（存在唯一性/验证定理/反馈均衡/LMI/ADP）”**多维归类评述，精准点出每类前人工作的假设边界。
   - 证据：《Stochastic differential games involving impulse controls》§1 P.1：“Shaiju and Dharmatti [11] studied a zero-sum deterministic differential game problem, where the minimizer uses continuous, switching and impulse controls, while the maximizer takes continuous and switching controls. However, stochastic differential game problems involving impulse controls seem missing, to the author's knowledge.”
3. 第 3 段（缺口陈述段，15%）：必须采用以下两种强写法之一，优先选 (b)：
   - (a) 严谨缺失型：精确界定前人边界后使用 “seem missing, to the author's knowledge” 并指出推广的实质障碍；
   - (b) 既有框架失效型（最强说服力）：直指经典算子或经典解概念在本文情形下**为何在数学上不再成立**。证据：《A Zero-Sum Deterministic Impulse Controls Game in Infinite Horizon with a New HJBI-QVI》§1 P.4 明确说明经典 HJBI-QVI 在两方脉冲控制下 “the value function cannot enjoy anymore the property being the unique viscosity solution to the classic HJBI-QVI”，因而定义新算子 $F^c_{\inf}(Dv(x)):=\inf_{\xi\in U,\ \|\xi\|=1}\{-Dv(x)\cdot\xi+c(\xi)\}$ 与新 QVI（式 (5)）。
4. 第 4 段（方法与路线图段，20%）：用一句话把核心证明链条串起来（如动态规划原理 DPP → 粘性上下解等价/存在性 → 比较定理与唯一性 → 验证定理 / 数值验证），紧接逐节路线图且明确写到**各主定理所在节号**。
   - 证据：同篇 §1 P.4 “for the existence result, we give an equivalence in the viscosity super-solution sense between the classic HJBI-QVI (4) and the new HJBI-QVI, then, for the uniqueness, we establish a comparison theorem.”
5. 第 5 段（贡献列表段，20%）：3 到 5 条编号贡献，可选以下两种句式（可按条目性质混用）：
   - (a) 数学定理型（对象 + 方法 + 所得性质 + 显式对比既有工作）：证据：《A Zero-Sum ...》P.4 “we are concerned with a two impulse controls differential game in a general setting framework, thing that extends earlier works existing in the literature involving one impulse control only (see e.g. [4,20,21,35,36])”；
   - (b) ADP / 算法理论型（“现状短板 — 对比 — 本文方案与效果”三句式）：证据：《Neuro-Optimal Event-Triggered Impulsive Control for Stochastic Systems via ADP》§I P.3 全部四条采用此格式（第 1 条指出传统 DP 维数灾难并对比 ADP 神经网络逼近；第 3、4 条分别指认确定性方法不能直接推广到随机系统、既有方法要求周期采样两处短板）。

速率、复杂度与引文规范：
- 贡献条目涉及收敛率或时间/样本复杂度时必须给出**精确阶与主导参数含义**：如 $\tilde{O}(1/\epsilon^6)$ 环境交互量（《Finite-Sample Convergence Bounds for TRPO in MFGs》）、$O(zKMN^2)$ 时间上界并注明 $K\le N$ 且通常 $K\ll N$（《Infinite-Horizon Optimal Control of Switched Boolean Control Networks With Average Cost》§VI）。
- 仅当经核验确无先例时才可使用 “to the best of our knowledge, it is the first time ...”，绝不滥用无依据的“首次”声明。
- 引文体量：数学与控制理论期刊通常 25 到 60 条，重点聚焦模型先驱、解概念定义以及**比较定理与验证定理的直接方法来源**（如 “inspired from El Farouq et al. (2010) and El Farouq (2017a)”，见《Deterministic differential games ...》§4 Lemma 4.1 后）；绝不引用未核读的定理出处。
