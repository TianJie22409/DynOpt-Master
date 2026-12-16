# 模型、记号与集中假设体系细则（theory_proof_and_simulation）

## 四、模型、记号与假设体系

严格按以下 6 项固定顺序铺陈，确保后文所有定理“零未定义符号”：

1. 记号与空间约定（Notations & Spaces）：
   - 明确状态空间 $\mathbb{R}^n$（或有界域 $\Omega$ / 非负象限 $\mathbb{R}_+^d$）、概率滤波空间 $(\Omega,\mathcal{F},\{\mathcal{F}_t\}_{t\ge 0},\mathbb{P})$ 与标准布朗运动 $W_t$、函数空间（$\mathrm{BUC}(\mathbb{R}^n)$、$C^{2,1}$、$\mathrm{USC}/\mathrm{LSC}$）、控制集合 $U, V$ 与脉冲集合 $K, \Xi$；
   - **严格区分开环控制（open-loop）、非预期策略（Elliott-Kalton non-anticipative strategies）与反馈策略（feedback strategies）**，写清可容许控制类 $\mathcal{U}_{\mathrm{ad}}, \mathcal{I}_{\mathrm{ad}}$ 的有限性/无 Zeno 条件（如 $\lim_{k\to\infty}\tau_k = +\infty$ a.s.）。
   - 会议版单设一小节 `Notations`，并在节末交代研究策略类的边界限制（证据：《Value Approximation for Two-Player General-Sum Differential Games with State Constraints》§II.A 末明写 “we will only investigate best-response policies of players ... This is because the existence of value and player policies for general-sum differential games with incomplete information is still an open question”）。
2. 受控系统与脉冲动力学方程：
   - 逐项写清漂移项 $b(x,u,d)$、扩散矩阵 $\sigma(x,u,d)$、运行收益/代价 $f$、脉冲跳变算子 $g(x,\xi)$、以及脉冲固定成本与可变成本 $c(\xi), \chi(\eta)$；
   - 脉冲控制统一写作右连左极（càdlàg）复合跳变形式 $\sum_{i\ge 1} \xi_i \mathbf{1}_{[\tau_i,\infty)}(t)$，明确同一时刻发生双向同时脉冲时的处理规则（如先后顺序或禁止同时触发）。
3. 代价泛函与值函数定义：
   - 零和博弈必须**同时给出下值 $V^-(x)$ 与上值 $V^+(x)$**（明确 $\inf\sup$ 与 $\sup\inf$ 的次序，切勿在未证值存在前直接写成单一 $V(x)$）；
   - 非零和博弈逐玩家给出 $J_i$ 与 $V_i$ 及耦合 QVI 系统，并明确 Nash 均衡定义（开环或反馈强时间一致均衡）。
4. 集中编号的假设清单 `(H1)-(Hk)`（强制条款）：
   - 所有技术假设集中放在模型章并用 `(H1)`, `(H2)`, ...（或 `Assumption 1`, `Assumption 2`）连续编号，逐条写清数学条件（如一致 Lipschitz 与线性增长、折扣因子 $\lambda$ 下界、脉冲成本严格正固定项 $c_0 > 0$ 与次可加性 $c(\xi_1+\xi_2) \le c(\xi_1)+c(\xi_2)$、无脉冲环路条件、一致椭圆/可稳性）；
   - **后文全部 Lemma / Theorem / Corollary 只引用标号**（如 `Under assumptions (H1) and (H2)`），严禁在每条定理里重复抄写假设正文导致前后微小不一致。
   - 证据：《A Zero-Sum ...》Theorem 3、Theorem 7 均写 “Under assumption H1”，Corollary 1 写 “Under assumptions H1 and H2”；《Stochastic differential games involving impulse controls》Theorem 4.2 写 “Assume (H1) and (H2).”
5. 先行算子定义（Operators Before Theorems）：
   - 所有将在定理或证明中出现的干预算子（如 $\mathcal{M}[v](x):=\inf_\xi\{v(x+\xi)+c(\xi)\}$、$\mathcal{N}[v](x):=\sup_\eta\{v(x+\eta)-\chi(\eta)\}$）、Hamiltonian $H^-, H^+$、以及正则化缩放算子 $H_\mu^-, H_\mu^+$ 必须在进入定理章之前单独编号定义成式。
   - 证据：《Deterministic differential games ...》§4 Lemma 4.1 前后显式定义 $H^{\chi,\mu}_{\inf}v$、$H^{c,\mu}_{\sup}v$ 与 $H^-_\mu(x,Dv(x))$、$H^+_\mu(x,Dv(x))$。
6. 解概念定义与动机（Definitions & Motivation）：
   - 依次写出经典解（classical solution）与粘性上下解（viscosity sub-solution / super-solution / solution）的完整定义；
   - 若引入更弱解概念（不连续粘性解、约束粘性解、修改算子 QVI），定义前后必须用 1 段清晰交代技术动机与引力引言呼应（证据：《Nonzero-Sum Stochastic Impulse Games ...》P.2 交代因均衡期望收益连续性难以先验证明，故采用不连续粘性解；因状态允许触及偿付区边界，故采用约束粘性解，并说明比较定理需对原模型做微小扰动）。
