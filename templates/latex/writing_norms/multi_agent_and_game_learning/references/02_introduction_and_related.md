# 引言与三条线相关工作细则（multi_agent_and_game_learning）

## 一、Section 1 Introduction（五段式结构与组织段）

1. 第 1 段（多智能体现实背景与交互挑战）：阐明现实多主体系统（多无人机协同、交通群控、对抗追逃、群体机器人）的天然分布式决策需求。
2. 第 2 段（独立学习与朴素集中法的双侧瓶颈）：指出独立学习（IQL / IPPO）面临环境非平稳性（non-stationarity）与信用分配难题，而朴素联合控制面临联合动作空间 $A = \prod_i A_i$ 随 $N$ 指数爆炸的维数灾难。
3. 第 3 段（既有 MARL/博弈学习的技术缺口）：精准定位本文针对的缺口——例如现有 CTDE 值分解局限于纯离散动作、混合动作下参数映射忽视智能体耦合、或追逃博弈面对自适应对手时泛化崩塌。
4. 第 4 段（本文架构思路与编号贡献，3 到 4 条）：每条明确对应交互结构创新、训练/探索机制与多主体基准验证（理论型 MARL 如《Breaking the Curse of Multiagency》则在贡献条目中给出精确样本复杂度上界）。
5. 第 5 段（全篇组织段，硬必备）：明确交代 Section 2 到 Section 7 各节内容。

## 二、Section 2 Related Work（固定三条主线归类）

第八类论文的 `Related work` 建议固定按以下三条主线组织，并在每条主线末尾点明本文所处位置与本质区别：

1. 主线 1：多智能体动作空间表示与顺序更新（Multi-Agent Action Spaces）
   - 对比纯离散 MARL、纯连续 MARL（MADDPG / MATD3 / MAPPO）、离散-连续混合动作空间 MARL（Hybrid MARL）以及异构不同动作空间下的顺序多智能体更新框架（Sequential MARL）。
2. 主线 2：集中训练与去中心化执行（CTDE）、值分解与通信共识
   - 对比值分解族（VDN / QMIX / QPLEX）、集中 Critic 族（COMA / MADDPG / MAPPO）、显式通信/图注意力与去中心化共识推理层级结构（Consensus Inference HRL）。
3. 主线 3：博弈学习、自博弈与追逃/平均场多主体控制（Game Learning & Pursuit-Evasion）
   - 对比虚拟博弈（Fictitious Play）、PSRO/对手池、极小极大/微分博弈 DRL 追逃（Pursuit-Evasion Differential Games）、平均场多智能体强化学习（MFG Flock RL）及打破多智能体维数灾难的理论博弈学习。
