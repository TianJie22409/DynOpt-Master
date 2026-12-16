# 引言与五维相关工作细则（reinforcement_learning_methods）

## 一、Section 1 Introduction（精炼聚焦 + 3 条带节号贡献）

1. 背景与痛点（2 段）：快速切入所解决的 RL 结构问题（如混合动作空间、动作分布表示、自适应决策时机、安全约束或离线分布偏移），直接剖析现有两大类路线的本质瓶颈。
2. 核心思路与 3 条带节号贡献（必给）：每条贡献后必须标注对应章节号，且保持客观克制、绝不夸大适用范围：
   - 贡献 1（结构构造，Section 3–4）：精确界定本文扩展了既有哪一类策略/值表示（例如对标 PADQN 原文：多数深度 RL 算法只能处理纯离散或纯连续动作空间，本文通过确定性参数映射扩展 DQN 以直接处理混合参数化动作空间）；
   - 贡献 2（算法与稳定性机制，Section 4）：点明网络解耦、自适应规则（`Definition` 编号）或理论收敛保障；
   - 贡献 3（系统实验与消融，Section 5）：说明基准套件范围、公平超参对照、多种子统计与消融发现。
3. 组织段（推荐必写）：用 1 小段清晰指路 Section 2 到 Section 7 及 Appendix 内容。

## 二、Section 2 Related Work（强制五维度结构归类）

第六类论文的 `Related work` 独立成节，严禁按时间流水账罗列，建议直接套用库内 PADQN §2.3 的**五维归类法**，并在每维末句显式交代与本文的差别：

1. 动作空间维度（Action space）：纯离散（DQN/Rainbow）、纯连续（DDPG/TD3/SAC/PPO）vs 混合参数化动作空间（PA-DDPG 连续松弛路线、Q-PAMDP 交替更新路线、P-DQN / MP-DQN / HyAR / DA-AC）。
2. 优化器与更新机制维度（Optimizer / Update scheme）：Off-policy actor-critic、on-policy 信任域（TRPO/PPO）、多步/分层更新与扩散采样去噪优化。
3. 目标函数与约束维度（Objective & Constraints）：最大熵正则、风险敏感/安全拉格朗日约束、可达避碰（Reach-Avoid）最小代价目标。
4. 策略类与值结构维度（Policy class & Value structure）：高斯/混合分布/隐式分布动作策略（Distributions as Actions）、双 Critic/多通道 Q 网络（Multi-Pass Q-Networks）与时间抽象选项（TempoRL / Learning When to Act）。
5. 模型利用维度（Model-free vs Model-based）：无模型在线交互 vs 动力学模型推演、扩散轨迹规划或离线数据集约束。

硬条款：贡献和相关工作必须与既有动作空间或策略路线逐条对照，绝不允许跳过同路线最接近的直接竞争对手。
