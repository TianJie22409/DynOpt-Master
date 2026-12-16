# 局限、结论、附录与投稿声明细则（reinforcement_learning_methods）

## 一、Section 6 Limitations（会议强制单列；期刊可并入结论末段）

对照库内两篇 NeurIPS Checklist 标杆样本（《Solving Minimum-Cost Reach Avoid using Reinforcement Learning》与《Model-based Diffusion for Trajectory Optimization》），投稿 NeurIPS / ICLR / ICML 时**必须单设独立小节 `Limitations`**，并在 Checklist 中明确指向该节页码/节号；投稿期刊（JMLR / TNNLS）时可单列也可并入结论末段。

Limitations 必须具体、客观、直面算法真实短板，禁止写成“未来我们会做更多实验”这类敷衍套话：
1. 样本复杂度与墙钟开销权衡（例如多通道前向或扩散去噪采样带来的额外单步推理耗时）；
2. 动作空间或结构假设边界（例如离散动作数 $K$ 极大时的扩展瓶颈，或依赖已知安全约束函数/近似动力学模型）；
3. 仿真到现实（Sim-to-Real）与环境非平稳迁移的未验证边界；
4. 稀疏奖励极端情形下的探索失效条件。

## 二、Section 7 Conclusion（克制复述，拒绝过度营销）

对标库内 PADQN §5 的克制标杆写法（原文仅复述“多数 DRL 算法只能处理纯离散或纯连续空间，本文提出的 P-DQN 结合确定性连续参数映射扩展了 DQN 以处理混合动作空间”）：
1. 第 1 段：精准复述所针对的 RL 结构问题、提出的核心策略/值机制及主要优势；
2. 第 2 段：概括跨基准套件的实验、消融与效率结论（不引入新表或未出现过的数字）；
3. 第 3 段：给出 2 到 3 条具体、与前文 Limitations 呼应的 Future Work（例如扩展至超高维组合动作、结合离线数据集预训练、扩展至部分可观测或真实机器人硬件部署）。

## 三、标准化 Appendix 四块架构

第六类论文的附录是审稿人复现核验的关键依据，按以下四块清晰编号：
1. `Appendix A: Proof of Proposition / Theorem X`（若有理论命题，严格按所证对象命名，不得笼统只写 `Proofs`）；
2. `Appendix B: Environment Specifications and Dimensions`（所有基准环境的观测/动作维度与终止条件详表）；
3. `Appendix C: Full Hyperparameters and Task-Specific Overrides`（按算法与环境分列的完整超参表及多任务差异说明）；
4. `Appendix D: Computational Resources and Extended Results`（完整硬件清单、各算法总步数与耗时、全量学习曲线及额外消融）。

## 四、声明与 Checklist

补齐 Acknowledgements、Funding、Broader Impact / Ethics Statement（如会议要求）、Reproducibility Statement（代码链接/随机种子/超参完整性）与 Competing Interests。
