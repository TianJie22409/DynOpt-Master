# 预备知识与方法设计细则（reinforcement_learning_methods）

## 一、Section 3 Preliminaries（标准 MDP/PAMDP 与既有路线对照）

1. 精确定义问题元组：标准 MDP $(\mathcal{S}, \mathcal{A}, P, r, \gamma)$ 或参数化动作空间 MDP（PAMDP）$(\mathcal{S}, \mathcal{A}, P, r, \gamma)$，其中混合动作空间显式写作
   $$\mathcal{A} = \big\{(k, x_k) \;\big|\; x_k \in \mathcal{X}_k \subset \mathbb{R}^{m_k},\; k \in [K]\big\}.$$
2. 先写核心 Bellman 关系，再展开自身构造（对标《Multi-Pass Q-Networks for Deep Reinforcement Learning with Parameterised Action Spaces》§2.1 标杆范例）：
   $$Q(s, k, x_k) = \mathbb{E}\!\left[r + \gamma \max_{k' \in [K]} \sup_{x_{k'} \in \mathcal{X}_{k'}} Q(s', k', x_{k'}) \;\Big|\; s, k, x_k\right].$$
3. 紧接交代既有两条核心技术路线及其结构缺陷：
   - 路线 1（连续松弛路线，如 PA-DDPG）：将离散动作松弛为连续向量并拼接参数，易产生无效组合与额外松弛维度；
   - 路线 2（交替优化路线，如 Q-PAMDP）：交替更新离散策略与连续参数策略，破坏单步联合最优性并引入训练振荡。
   由此自然引出本文构造为何能够避免上述两类问题。

## 二、Section 4 Method（结构式 → 架构图 → 损失 → Definition 编号 → 伪代码回指）

1. 结构式与网络设计：先写数学映射关系（例如确定性参数策略 $x_k = x_k(s; \theta)$ 与多通道/解耦动作值网络 $Q(s, k, x_k; \omega)$，避免无关动作参数污染 $Q_k$ 的前向计算），再配唯一一张清晰的**方法总框架图**（双栏 `figure*`），并在正文按数据流逐块解释。
2. 显式给出全部损失函数与梯度更新目标：包括 Critic TD 误差、Actor/参数网络策略梯度、熵/KL 正则或扩散去噪损失，写明 stop-gradient 与目标网络软更新 $\bar{\omega} \leftarrow \tau \omega + (1-\tau)\bar{\omega}$。
3. 关键自适应规则或超参机制用独立 `Definition` 环境编号，并在伪代码中精准回指（对标库内《MOSEAC》使用 `Definition 4` 与 `Definition 5` 给出两个自适应规则、伪代码直接写 `"Compute ... via Definition 4"` 的高清晰度体例）：
   - 绝不把复杂的自适应步长、探索调度或动作时长切换规则藏在冗长文字里。
4. 完整 `Algorithm 1` 伪代码（必给）：完整覆盖初始化、环境交互与探索、Replay Buffer 采样、回指 `Definition` 编号的规则更新、Critic/Actor 梯度步与目标网络更新；若篇幅受限（如 8 页顶会），正文给核心步骤精简伪代码，附录给全细节版。
5. 可选理论正确性或收敛性命题：如提出算子压缩性、策略单调改进或不动点一致性命题，正文给出简明陈述与 1 句直觉铺垫，完整证明移至按所证对象命名的附录（如 `Appendix A. Proof of Proposition 1`）。
