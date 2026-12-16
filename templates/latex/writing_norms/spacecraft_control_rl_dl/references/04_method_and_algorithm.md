# 依托方法与主体算法细则（spacecraft_control_rl_dl）

## 六、依托方法与相关算法的介绍

必须“先交代基线原貌，再交代本文改造”，杜绝直接把改完的公式拍在读者脸上。库内两种合法组织：

1. 独立小节讲背景算法：先用 2 到 4 个编号公式写清基础 RL/控制算法的原始形式（Bellman 最优性方程、TD target、Actor/Critic 损失或最大熵目标），再指出该算法直接用于本文航天问题时的具体失配点。
   - 证据：《Multi-Pass Q-Networks for Deep Reinforcement Learning with Parameterised Action Spaces》§2.1 先给 P-DQN 的参数化 Bellman 式
     $$Q(s,k,x_k)=\mathbb{E}\Big[r+\gamma\max_{k'}\sup_{x_{k'}\in X_{k'}}Q(s',k',x_{k'})\ \Big|\ s,k,x_k\Big]$$
     再说明后继文献如何改造（P.2）。
2. 并入方法章首小节：在总体架构图之后，按核心组件分小段逐一交代基础机制。
   - 证据：Wu 2026 §3.1 在总览后按组件分小段（JAX 环境、SAC、课程学习），每段一段机制说明（P.5 到 P.6）。

算法选型理由必须写，且必须指向物理或计算性质，禁止只写“效果好 / 常用”：
- 证据：[1.pdf](data/papers/1.pdf) §3.1 写法：“The off-policy nature of the SAC algorithm improves sample efficiency ..., while the maximum-entropy objective encourages stochastic exploration, which helps prevent the policy from prematurely collapsing into suboptimal trajectories”。
- 对标选型模板：为什么选 off-policy（降低高保真轨道积分样本成本）、为什么选最大熵/双 Critic（防止多圈局部极小塌缩与 Q 值高估）、为什么选参数化动作/两阶段 Lambert 交接（解决稀疏终端交会精度瓶颈）。

相关工作组织模板（若单设 Related Work 或方法类会议投稿）：按“方法族 + 一句机理判断 + 与本文本质差别”展开，给出族内谱系。证据：《Parametrized Deep Q-Networks Learning》§2.3 把混合动作 RL 分成“松弛为连续动作（PA-DDPG）”“离散与连续交替更新（Masson；Khamassi）”两支并各给一句判断（P.4）；《DISTRIBUTIONS AS ACTIONS》把动作空间按离散、连续、混合三类分节。

配额：0.5 到 1 页，2 到 4 个编号公式，5 到 15 条引文。

## 七、主体算法章节

正文公式固定按以下四块顺序展开，每块衔接清晰：

1. 值结构或最优性方程：写清值函数、延续值、脉冲干预分支值或混合动作 $Q$ 值的定义与递推关系式。
   - 证据：脉冲控制侧用“干预区 + 拟变分不等式”语言（库内《A tutorial on the deterministic Impulse Control Maximum Principle》、《Stochastic differential games involving impulse controls and double-obstacle quasi-variational inequalities》），RL 侧用 Bellman 关系与 target 构造式。
2. 相对基线的结构改造（核心创新块）：把本文相对基线在值结构、动作映射、状态表征、预训练或损失函数上的改动写成 2 到 3 条显式构造式，每一条公式后紧跟 1 到 2 句解释它解决了引言 Gap 中的哪一个具体失效模式。
3. 网络架构与约束实现：逐项交代网络个数与分工（Actor / Twin-Critic / Encoder / Auxiliary Head）、输入特征维度与预处理、隐藏层宽度与激活函数、输出层激活与物理界映射方式、以及大致参数量级。
   - 证据：Ren 2025 给 512-512-512 全连接加解码器、$\tanh$ 压到 $(-1,1)$ 再按物理量纲缩放（p.8，Fig. 5 网络结构在 p.11 附近）；Xu 2024 给策略网络与 critic 的角色分配（§5.1.1 P.6）。
4. 损失函数与参数更新规则：分别列出 Critic Target $y_t$、Critic Loss $\mathcal{L}_Q$、Actor Loss $\mathcal{L}_\pi$（及温度/辅助损失），显式标明目标网络软更新率 $\tau$、更新频率（UTD ratio / 延迟更新周期）、探索噪声或熵正则调度与梯度裁剪。
   - 证据：Ren 2025 式 (32)(33) 给两阶段估计器与 $R_t$ 的定义（p.9）；Xu 2024 式 (18)(19)(20) 给 critic 与 actor 的梯度式（P.4）。
   - LaTeX 排版细则：双栏长 Bellman 或多目标损失公式必须用 `align` / `split` 在 `+`、`-`、`=` 处断行，严禁 `\resizebox` 硬缩公式。

框架图（硬要求）：
- 必须有且仅有一张总方法架构图（双栏用 `figure*` + `width=0.96\textwidth`），放在方法章开头或 3.1 总览小节；
- 图内所有模块名、状态/动作/损失符号必须与正文公式 1:1 严格一致，离线训练闭环与在线推理链路用图例清晰区分；
- 正文必须显式引用（如 `Fig. 1 illustrates ...`）并按图的左右或上下流向**逐块解释**，严禁只放图不解读。
- 证据：Xu 2024 Fig. 3 “Overall approach architecture for reconfiguration problem”（P.4）；Ren 2025 Fig. 6 对比学习流程与 Fig. 7 完整决策流程（p.11）；Wu 2026 Fig. 1 “Schematic of the Massively Parallel Training Architecture”，并在 §3.1 按“JAX 环境 / SAC / 课程学习”三块解释（P.5 到 P.6）。

伪代码与实现细节（硬要求）：
- 必须给 `Algorithm 1`（用 `algorithm` + `algpseudocode` 或 `algorithm2e` 宏包），统一包含：`Require/Input`（网络参数、超参、环境配置）、`Initialize`（主网与目标网、经验池 $\mathcal{D}$）、外层 `for episode = 1 to E`、内层 `for step t = 1 to N`（动作采样与物理缩放、环境推进与终止/交接判定、样本入池、小批量采样与梯度更新、软更新 $\theta^- \leftarrow \tau\theta + (1-\tau)\theta^-$）、`Return`（训练好的策略 $\pi_{\theta^*}$）。
- 证据：《ADP-Based Optimal Control for Discrete-Time Systems With Safe Constraints and Disturbances》§IV.E 明写 “the pseudocode of the proposed scheme is given in Algorithm 1”（P.10）；《MOSEAC》在 §3 给 Algorithm 1 并接一句 “Convergence analysis is provided in Appendix A”（P.4）；《Pursuit and Evasion Strategy of a Differential Game Based on Deep Reinforcement Learning》§5.2.3 给 “Algorithm 1. Deep Q-learning Network.”（P.8）。
- 伪代码后必须紧跟一段**实现细节段**：框架与版本（PyTorch/JAX）、硬件（CPU/GPU 型号与显存）、优化器（Adam/AdamW）、学习率、buffer 大小、每步更新次数、目标网络软更新率、总训练轮数与随机种子数（证据：Xu 2024 §5.1.1 给 PyTorch 与硬件清单，P.6）。

理论定位二选一（严禁模糊两栖）：
1. 航天 RL 实作定位（主流惯例）：不强行拼凑装饰性定理，而是用“定义 + 1 到 3 条 Remark + 误差/约束落点声明（逐项交代哪一项由神经网络逼近、哪一项由解析算子或物理映射精确保证，如 Ren 2025 p.8）+ 可选附录解析偏导推导（如 Xu 2024 Appendix A）”。
2. 理论增重定位：若有真实可证的结构性质（如动作映射可行性、两阶段误差界或单调改进），写 1 条紧凑的 `Proposition` 并将完整证明放附录（如《MOSEAC》做法），绝不写未被后文引用的悬空“收敛定理”；若转向完整定理链条，切换至 `theory_proof_and_simulation` 规范。

Remark 的三种合法用途（1 到 3 条即可）：
1. 术语或设计优势说明（如《Neuro-Optimal Event-Triggered Impulsive Control for Stochastic Systems via ADP》Remark 1 解释 GITM 相对传统形式的优势）；
2. 量纲缩放、物理约束严格性或边界条件说明；
3. 与最接近既有算法在架构/假设上的精确差别声明。

配额：2 到 4 小节、1 张总框架图、1 个 Algorithm、1 到 3 条 Remark、可选 1 个 Proposition 加附录证明。
