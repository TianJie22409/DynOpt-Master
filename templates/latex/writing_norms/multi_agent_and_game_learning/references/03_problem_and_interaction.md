# 问题设定、联合动作空间与信息结构细则（multi_agent_and_game_learning）

本节是第八类论文决定可复现性与数学严谨度的基石，必须同时写透“联合与个体动作空间分别定义”与“训练/执行信息结构三件套透明声明”。

## 一、多智能体博弈元组定义

清晰给出 Multi-Agent MDP / Dec-POMDP / Markov Game 元组
$$\mathcal{G} = \big\langle \mathcal{N},\; \mathcal{S},\; \{\mathcal{O}_i\}_{i\in\mathcal{N}},\; \{A_i\}_{i\in\mathcal{N}},\; P,\; \{R_i\}_{i\in\mathcal{N}},\; \Omega,\; \gamma \big\rangle,$$
明确说明博弈类型：完全合作（$R_1 = \dots = R_N = R$）、零和对抗（如追逃双方 $R_{\text{pursuer}} + R_{\text{evader}} = 0$）还是一般和混合博弈，以及目标均衡或最优化概念（团队联合最优、Nash 均衡、相关均衡 CE/CCE 或 Stackelberg 均衡）。

## 二、联合动作空间与个体动作空间分别定义（硬条款）

严禁含糊写“$a$ 表示动作”！必须分别严格写出个体动作空间 $A_i$ 与联合动作空间 $A = \prod_{i=1}^N A_i$（并明确区分自身动作 $a_i$ 与其余智能体联合动作 $a_{-i}$）。

对于离散-连续混合动作空间多智能体问题，直接对标库内《Deep Multi-Agent Reinforcement Learning with Discrete-Continuous Hybrid Action Spaces》（§2.3 起）的三步标准写法：
1. 个体/混合动作集合定义：
   $$A_i = \big\{(k_i, x_{k_i}) \;\big|\; x_{k_i} \in X_{k_i} \text{ for all } k_i \in [K_i]\big\}, \qquad A = \prod_{i=1}^N A_i;$$
2. 确定性连续参数映射：
   $$x_{k_i} = \mu_{k_i}(o_i; \theta_i) \quad (\text{或 } \mu_k(s; \theta));$$
3. 联合动作值函数定义：
   $$Q_{\text{tot}}(s, \mathbf{k}, \mathbf{x}_{\mathbf{k}}; \omega) \quad \text{或个体 } Q_i(s, k_i, x_{k_i}, \mathbf{a}_{-i}; \omega_i).$$
若是异构智能体拥有不同动作空间类型（例如部分离散、部分连续），显式按角色分组定义并交代顺序决策链条。

## 三、交互信息结构三件套硬声明（绝不可当默认前提略过！）

审稿人最痛恨“只写一句 we adopt CTDE 却不交代到底谁能看到什么”。必须在模型章用清晰小段或一览表交代以下三件事，否则实验根本不可复现：

1. **训练时谁能看到什么 vs 执行时谁能看到什么**：
   - 执行阶段（Decentralized Execution）：智能体 $i$ 的策略 $\pi_i(a_i \mid \tau_i)$ 仅依赖自身局部观测历史 $\tau_i$（还是额外允许接收 $k$-跳邻域通信消息 $m_{j\to i}$？是否含通信带宽/延迟约束？）；
   - 训练阶段（Centralized Training）：集中式 Critic / 混合网络（Mixing Network）是否访问全局真值状态 $s$、全部智能体的联合动作 $\mathbf{a} = (a_1,\dots,a_N)$ 以及对手私有状态？
2. **参数共享 vs 独立参数（Parameter Sharing）**：
   - 同质智能体是否共享 Actor/Critic 参数并拼接 one-hot agent ID？异质角色（如追捕者 vs 逃逸者、领航者 vs 跟随者）是否使用独立网络参数？
3. **集中编号的均衡与信息假设**：
   - 将部分可观测性、同步/异步动作执行、通信拓扑连通性、对称性或对手观测权限等假设集中编号（`Assumption 1`, `Assumption 2`, ...），后文定理与局限段直接引用标号。
