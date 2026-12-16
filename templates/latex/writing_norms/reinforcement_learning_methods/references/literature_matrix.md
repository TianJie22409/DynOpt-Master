# 库内证据来源与横向对照表（reinforcement_learning_methods）

本文件汇总第六类规范所依托的本地文献库真实样本与代表写作范例，仅在需要查对标先例时按需加载。

## 一、核心样本横向对照表

| 样本简称 / 标题 | 技术路线 | 核心规范先例与精确证据 |
| :--- | :--- | :--- |
| 《Multi-Pass Q-Networks for Deep Reinforcement Learning with Parameterised Action Spaces》（MP-DQN / PADQN 系列） | 参数化动作空间 PAMDP | §2.1 先给出标准 PAMDP Bellman 方程 $Q(s,k,x_k)=\mathbb{E}[r+\gamma\max_{k'}\sup_{x_{k'}\in X_{k'}}Q(s',k',x_{k'})\mid s,k,x_k]$，紧接对照 PA-DDPG（松弛为连续动作）与 Q-PAMDP（离散连续交替更新）两条路线；PADQN §2.3 按动作空间/优化器/目标/策略类/模型五维归类 Related Work；§5 结论克制，只复述核心动作空间突破 |
| 《DISTRIBUTIONS AS ACTIONS》（DA-AC） | 分布型动作与跨基准超参表 | Tables 4 到 13 按 DQN、PPO、MuJoCo/DMC、MinAtar 与 PAMDP 系统分列全字段超参（Table 13 并排给出 DA-AC、PATD3、HHQN、PDQN 四列对照） |
| 《CHPO》 | 三列分组超参表 + 多任务差异表注 | Table 2 采用 `"Sort / Hyper-parameters / Setting"` 三列全字段表；表注明写 `"The batch size is set to 320 for the Moving and Sliding tasks, and 64 for the HardMove and Parking tasks"` |
| 《MOSEAC》 | Definition 编号规则 + 伪代码回指 | 使用 `Definition 4` 与 `Definition 5` 严格定义两个自适应超参/策略规则，并在 `Algorithm` 伪代码中精确回指定义编号 |
| 《Learning When to Act》 | 自适应决策时机 + 算力与维度附录 | Appendix C 分列 DQN 与 SAC 超参并明写 `"identical across all lower-dimensional environments; Quadrotor3D uses a wider 256→128→122 network and 2M training steps"`；Appendix D 单列算力（i9-13900KF、RTX 4090 24 GB、64 GB RAM）与各算法总步数；Table 3 给 DMC 观测与动作维度表 |
| 《Solving Minimum-Cost Reach Avoid using Reinforcement Learning》 / 《Model-based Diffusion for Trajectory Optimization》 | NeurIPS Checklist 与 Limitations 先例 | 两篇均单列独立 `Limitations` 小节并在 NeurIPS Checklist 中显式回应 |
| 《TempoRL》 / 《HyAR》 / Diffusion Policy 系列 | 时间抽象 / 混合表征 / 扩散策略 | 动作空间结构图、逐模块消融与多随机种子统计对比参考 |

## 二、常见复用句式速查

1. 多任务超参差异表注：`"All hyperparameters are kept identical across tasks except that the batch size is set to 320 for Tasks A/B and 64 for Tasks C/D to accommodate memory/horizon differences."`
2. 独立算力声明句：`"All experiments were conducted on a single workstation equipped with an Intel Core i9-13900KF CPU, an NVIDIA RTX 4090 (24 GB) GPU, and 64 GB RAM using PyTorch."`
3. 曲线误差棒图注：`"Learning curves show the mean evaluation return across 5 random seeds; shaded regions denote one standard error (SE)."`
