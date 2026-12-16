# 库内证据来源与横向对照表（multi_agent_and_game_learning）

本文件汇总第八类规范依托的本地文献库真实样本与代表写作范式，仅在需要查对标先例时按需加载。

## 一、核心样本横向对照表

| 样本简称 / 标题 | 研究路线 | 核心规范先例与精确证据 |
| :--- | :--- | :--- |
| 《Deep Multi-Agent Reinforcement Learning with Discrete-Continuous Hybrid Action Spaces》 | 混合动作空间 MARL | §2.3 起先严谨定义混合动作空间 $A=\{(k,x_k)\mid x_k\in X_k\ \text{for all}\ k\in[K]\}$，紧接给出确定性连续参数映射 $x_k=\mu_k(s;\theta)$，再定义联合动作值 $Q(s,k,x_k;\omega)$ |
| 《A sequential multi-agent reinforcement learning framework for different action spaces》 | 异构动作空间顺序 MARL | 清晰区分异构个体动作空间与顺序多智能体决策更新流，适合多角色协同建模参考 |
| 《Pursuit and Evasion Strategy of a Differential Game Based on Deep Reinforcement Learning》 | 微分博弈 DRL 追逃 | §5.2.3 先交代网络模型结构与 $\varepsilon$-greedy 探索机制，紧接用 `Algorithm 1`（Deep Q-learning Network）完整呈现对抗训练循环与探索更新 |
| 《Decentralized Consensus Inference-Based Hierarchical Reinforcement Learning for Multiconstrained UAV Pursuit-Evasion Game》 | 去中心化共识层级 UAV 追逃 | 层级分工、去中心化共识推理与多约束追逃博弈架构图及角色伪代码标杆 |
| 《Mean Field Games Flock! The Reinforcement Learning Way》 | 平均场群体 RL 交互 | 多智能体向平均场群体扩展时的动作交互与大规模仿真范式（混类可衔接第三类） |
| 《Breaking the Curse of Multiagency》 | 理论型多智能体样本复杂度 | 按“贡献条目 + 样本复杂度上界”结构组织，证明理论型 MARL 可无缝叠加第七类体例 |
| 《CHPO》 / 《Learning When to Act》（跨类通用规范引用） | 多任务差异表注 & 独立算力节 | 多任务超参差异表注（CHPO Table 2）与独立算力声明（Learning When to Act Appendix D）同样作为第八类实验硬标尺 |

## 二、常见复用句式速查

1. CTDE 信息结构透明声明句：`"During centralized training, the mixing critic has access to the global state s and joint actions a = (a_1, ..., a_N); during decentralized execution, each agent i selects actions solely from its local observation history \tau_i with parameter sharing conditioned on a one-hot agent identifier."`
2. 对手设置声明句：`"Agents are trained via prioritized fictitious self-play against an opponent pool of size M = 10 historical checkpoints, and evaluated against both scripted pursuit-evasion baselines and held-out unseen policies across 5 random seeds."`
