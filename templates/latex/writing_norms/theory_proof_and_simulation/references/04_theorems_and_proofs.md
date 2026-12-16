# 定理体系与证明工程模板（theory_proof_and_simulation）

## 五、定理体系与证明工程模板

### 1. 排列秩序与铺垫句铁律
- 环境排列严格遵循：`Definition → Lemma → Proposition → Theorem → Corollary → Remark`；
- **每一条主定理或推论之前必须有一句承上启下的铺垫句**，点明该定理在整个证明链条中的承接位置：
  - 存在性铺垫：“Now we are ready to show the relation between our zero-sum deterministic impulse controls differential game and the classic HJBI-QVI (6); indeed, we prove the following theorem:”（《A Zero-Sum ...》§4.1 P.16）；
  - 验证定理铺垫：“We are now ready to present the verification theorem for our stochastic differential game problem involving impulses.”（《Stochastic differential games involving impulse controls》§4 P.10）；
  - 主结果收口铺垫：“Finally, combining Theorems 3 and 7, we obtain the main result of the paper.”（Corollary 1，P.29）。

### 2. 三类标准理论链条模板（按研究问题选用）

链条 A：QVI / HJBI-QVI 粘性解与博弈值存在唯一性型（零和/非零和、脉冲/混合控制）
1. 动态规划原理（DPP，Proposition 或引述经典命题并说明脉冲适配）；
2. 存在性（Theorem）：在 `(H1)` 下，下值 $V^-$ 与上值 $V^+$ 分别是对应 HJBI-QVI 的粘性解（证据：《A Zero-Sum ...》Theorem 3，P.16）；若引入新 QVI，先证经典 QVI 与新 QVI 在粘性超解/次解意义下的等价引理；
3. 辅助缩放引理（Lemma）：显式构造正则化缩放函数 $\mu v$（$\mu \in (0,1)$）满足的严格不等式缩放 QVI，为比较定理压缩证明行数；
   - 辅助引理两种写法：① 显然不等式可声明 “for which the proof is obvious” 但仍写出完整公式（如 Lemma 4.1）；② 缩放性质引理给出紧凑推导并在括号中标明缩放因子。
4. 比较定理（Theorem，核心难点）：陈述后必须用一句交代方法来源（如 “which is inspired from El Farouq et al. (2010) and El Farouq (2017a)”，《Deterministic differential games ...》§4）。标准证明四步骨架：
   - 步骤 1：反证假设 $\sup(u - v) > 0$，引入缩放 $\mu u$ 与加倍变量惩罚函数 $\Phi_{\alpha,\beta}(x,y) = \mu u(x) - v(y) - \frac{|x-y|^2}{2\alpha} - \beta(|x|^2+|y|^2)$；
   - 步骤 2：在极大值点 $(x_\alpha, y_\alpha)$ 处应用粘性定义（随机二阶情形应用 Crandall-Ishii 引理），并证明极大值点序列的有界性与 $|x_\alpha - y_\alpha|^2 / \alpha \to 0$；
   - 步骤 3：分“连续区不等式成立”与“干预算子取等”讨论，利用脉冲严格正成本 $c_0 > 0$ 与缩放因子 $\mu < 1$ 排除退化或导出矛盾不等式；
   - 步骤 4：按顺序取参数极限导出 $u(x) \le v(x)$（证据：《A Zero-Sum ...》P.28 “By sending $\beta$ to $0$ ... Hence, by letting $\mu\to 1$ and $\alpha\to 0$, we deduce for all $x\in\mathbb{R}^n$ the desired comparison $u(x)\le v(x)$.”）。
5. 唯一性（Theorem）：对称调用比较定理两次（先取 $v_1$ 作次解、$v_2$ 作超解得 $v_1 \le v_2$，再互换角色得 $v_2 \le v_1$，即 $v_1 = v_2$；证据：《A Zero-Sum ...》Theorem 7，P.29）；
6. 主结果（Corollary）：在 `(H1)-(H2)` 下，下值等于上值 $V := V^- = V^+$ 且为 HJBI-QVI 的唯一有界连续粘性解（Corollary 1，P.29）；
7. 验证定理（Theorem）：假设 `(H1)-(H2)`，若 $v \in \mathrm{BUC}(\mathbb{R}^n)$ 是 QVI 的经典解且其诱导的 QVI-control $(u^*(\cdot), \xi^*(\cdot))$ 可容许，则 $v$ 即博弈值且策略对最优（证据：《Stochastic differential games involving impulse controls》Theorem 4.2，P.10）。标准证明四步骨架：
   - 步骤 1：递推构造 QVI-control，定义首脉冲触发时刻与最优跳变量：
     $$\tau^*_1=\inf\{t>0:\ v(X_t)=N[v](X_t)\},\qquad \xi^*_1=\arg\inf\{v(X(\tau^*_1)+\xi)+l(\xi),\ \xi\in K\}$$
     并对 $n \ge 2$ 递推定义 $(\tau^*_n, \xi^*_n)$；
   - 步骤 2：在每个无跳变子区间 $[t\wedge\tau^*_{i-1},\, t\wedge\tau^*_i]$ 上对 $e^{-\lambda s}v(X_s)$ 应用 Itô 公式（确定性情形用链式法则）；
   - 步骤 3：逐区间求和，将连续积分项配成 $L^{u^*}$ 算子、将跳变项配成 $v(X+\xi)-v(X)+l(\xi)$，在任意可容许策略下利用 QVI 不等式得单向界，在 $(u^*,\xi^*)$ 下取等；
   - 步骤 4：利用横截性/有界性令 $t\to\infty$，得到 $v(x) = J_x(u^*(\cdot), \xi^*(\cdot))$。

链条 B：Lyapunov / LMI / 脉冲稳定性与镇定型
1. 脉冲/时滞/模糊/混合系统建模与驻留时间或脉冲间隔假设 `(H1)-(Hk)`；
2. 构造分段或时滞依赖 Lyapunov-Krasovskii 泛函（写清跳变时刻变化率 $\mu$ 与连续流衰减率 $\alpha$）；
3. 稳定性与镇定充分条件 Theorem（将非线性条件通过 Schur 补与变量代换化为可求解 LMI）；
4. 推论 Corollary：导出最大容许脉冲间隔上界 $\bar{T}$、不变吸引域或区域 ISS 界；
5. Remark：明确限定局部不变性或实用镇定边界，解释为何优于传统保守条件（证据：《Physics-Based Online Adaptive Koopman ...》P.10 解释为何区域 ISS 恰当）。

链条 C：ADP / 迭代求解 / 有限样本收敛与复杂度型
1. 若含迭代算法（策略迭代、不动点、事件触发 ADP、图论、射法加 DL），正文必齐三件套：① 规范伪代码 `Algorithm 1`；② 收敛性或逼近误差界 Theorem（证明可放附录 A 并正文一句交代，如《MOSEAC》P.4 “Convergence analysis is provided in Appendix A”）；③ 计算或样本复杂度上界 $O(\cdot)$ / $\tilde{O}(\cdot)$（并配后节实测耗时表）。
2. 组合算法型（如射法 + 深度学习）应给出“神经网络预测误差如何影响外层优化收敛域/最优性”的分层定量论证（证据：《Impulsive thrust strategy for orbital pursuit-evasion games ...》§3.1 与 §5.1）。

### 3. 证明位置、附录规范与 Remark 用法
1. 正文短证明与附录长证明分流：
   - 5 到 15 行的关键短证明随定理紧排，以 `Proof.` 起头，结尾用全文统一的 QED 符号（`□` / `■` / `⊓⊔` 三选一，不可混用）；跨页证明允许标注 `Proof (continued)`，但 QED 结符仅在末尾出现一次；
   - 超过半页的长证明或重复性技术计算移入附录，正文紧接定理用一句明确指路（证据：《Improved Dynamic Regret for Online Frank-Wolfe》§4 “In this section, we only prove Lemma 3, Theorem 2, and Theorem 4. The omitted proofs are provided in the appendix.”；《Reconstructing weighted voting schemes ...》“The proofs of Lemma 47 and Lemma 48 are a sequence of routine calculations and are given in Appendix I.”）；
   - 附录开头必须给出 `Contents of Appendix` 目录或总览说明段，且每个附录节标题显式写出所证定理编号（如 `Appendix A. Proof of Theorem 3.1`；证据：《Online Convex Optimization with a Separation Oracle》Appendix E）。
2. Remark 的三种合法用途（每条主定理后 0 到 3 条，言之有物）：
   - 解释技术难点与引入新解概念/新算子的深层动机；
   - 精准对比本文与最接近文献在假设松紧或推广维度上的本质差异；
   - 诚实限定所得性质的适用范围（如局部不变性、区域 ISS 而非全局渐近稳定；或 ADP 中如 Remark 1 解释 GITM 相对传统触发机制的优势）。
