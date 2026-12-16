---
norm_id: spacecraft_control_rl_dl
class_index: "1"
core_focus: 系统与任务
title: 第一类：航天动力学与制导控制（工程实作型）
version: "2.1"
paper_type: empirical_algorithm_aerospace_rl
target_venues:
  - Acta Astronautica
  - Advances in Space Research
  - Aerospace Science and Technology
  - IEEE TAC / TAES / JGCD
  - NeurIPS / ICLR / ICML (方法版)
triggers:
  - 第一类
  - 航天器控制
  - 轨道交会
  - 脉冲控制
  - 低推力转移
  - 星座重构
  - 轨道追逃
  - 制导控制工程实作
  - 物理量纲仿真
summary: 第一类（主贡献落在系统与任务）：面向航天动力学与制导控制工程实作型论文的完整骨架、双基准实验、分节细则与确定性体检技能包。
---

# 航天器控制与 RL/DL 交叉方向论文写作规范（总体架构与引导）

适用范围：Acta Astronautica / Advances in Space Research / Aerospace Science and Technology 等航天期刊，IEEE TAC / TAES / JGCD 类控制期刊；方法类投稿若改投 NeurIPS / ICLR / ICML，按 `06_discussion_conclusion` 中的会议版补充规则执行。

> 渐进式调用纪律：本文件仅提供总体论文骨架、定性定量分配、写作顺序与章节索引。进入任一具体章节动笔前，必须先调用 `load_writing_norm_section(section="<ref_id>")` 加载该节详细模板与正反例；全部章节写完后，先调 `load_writing_norm_section(section="checklist_and_defects")` 并运行 `audit_writing_norm_compliance(project_dir)` 做确定性体检，再执行 TeX 编译与四重审计。

## 零、适用边界、路由判据与混合型论文衔接规则

在动笔前先做路由判定，绝不套错规范：

1. 直接使用本规范（`spacecraft_control_rl_dl`）的情形：
   - 核心贡献是面向航天器轨道转移、交会对接、星座重构、追逃博弈或姿轨耦合约控任务的 RL / DRL / PAMDP / PINN / 神经算子求解框架、并行仿真架构或两阶段混合制导算法；
   - 主体证据来自双层次数值仿真、与经典优化/RL 基线的统计对比、分布外/摄动/高保真验证与推理耗时优势。
2. 应改用其他七类规范的情形（先判后写，按主贡献定主类）：
   - 主贡献在定理与解概念（QVI / HJBI-QVI 粘性解、比较/验证定理、Lyapunov-LMI）：改用第二类 `theory_proof_and_simulation`；
   - 主贡献在均衡与耦合 HJB-FPK 系统（微分博弈 / MFG）：改用第三类 `differential_and_mean_field_games`；
   - 主贡献在求解算法与复杂度（凸化 SCP、直接法、实时轨迹优化）：改用第四类 `numerical_optimal_control_trajectory`；
   - 主贡献在 PINN / 算子网络结构与训练方案：改用第五类 `pinn_and_operator_learning`；
   - 主贡献在通用 RL 策略/值/动作空间结构：改用第六类 `reinforcement_learning_methods`；
   - 主贡献在遗憾率/样本复杂度上下界：改用第七类 `learning_theory_and_online_learning`；
   - 主贡献在多智能体交互结构（CTDE / 对手池 / 联合动作空间）：改用第八类 `multi_agent_and_game_learning`。
3. 混合型论文（如航天任务 + 理论收敛证明、航天追逃 + MARL 架构、航天轨迹 + 实时凸优化）：
   - 按主贡献锁定主规范，并用 `secondary_norm_id` 叠加次要规范对应章节细则（例如航天刊物下叠加第二类证明体例或第四类初值敏感性表）。
4. 八类共用底线（无论单类还是混类一律遵守）：摘要给锚点且不定义符号；引言含缺口句 + 贡献条目 + 组织/路线图；假设集中编号一次后文只引标号；方法有可复现细节；结果有误差定义或统计口径；图表必须被正文引用并解释；必须诚实写局限或失败模式；投稿声明齐全。

## 一、总体骨架

库内航天 RL 论文的骨架高度收敛，可当作固定模板，不要自创章节：

1. Abstract（摘要，单段 4 到 6 句，200 到 260 词）
2. Keywords（5 到 8 个关键词；Elsevier 另需 Highlights 3 到 5 条、每条不超过 85 字符）
3. 1 Introduction（五段式 + 贡献列表 + 组织段；可选 Table 1 谱系定位表）
4. 2 Problem formulation（坐标系与假设 → 动力学 → 状态与控制形式 → 代价泛函与约束 → MDP/PAMDP 三元组 → 代价回报符号对齐与约束处置声明）
5. 3 Method（3.1 框架总览与总框架图 → 3.2 背景算法与选型机理 → 3.3 主体算法结构改造、网络设计与损失更新 → 3.4 训练流程伪代码 Algorithm 1 与实现细节）
6. 4 Numerical simulations（4.1 仿真环境、参数表、超参表与基线公平性声明 → 4.2 学术/解析基准对比 → 4.3 工程尺度任务与分布外/摄动/高保真复评 → 4.4 消融分析、热启动衔接与计算耗时对比）
7. 5 Conclusion（三段式：问题与方法收束 → 与引言逐条对应的结论 → 具体 Future work）
8. Appendix（可选：偏导解析推导、Proposition 简证、会议版全量超参表与算力资源）、Declarations（CRediT / Competing Interest / Data Availability / Acknowledgments）、References

证据：Xu 2024 为 1 Introduction、2 问题与轨迹优化、3 RL 与 MDP 建模、4 MCTS 任务规划、5 Numerical simulations（5.1 单目标、5.2 重构）、6 Conclusion、Appendix A（[13.pdf](data/papers/13.pdf) 目录与 P.11 附录）。Ren 2025 为 1 Introduction、2 问题与约束、3 方法（3.1 过程分析、3.2 网络、3.3 训练）、4 结果（4.1 初始化、4.2、4.3 与 PPO/SAC/DDPG 对比）、5 Conclusion（p.4 到 p.18）。Wu 2026 为 1 Introduction、2 动力学与最优控制建模、3 训练框架（3.1 总览、JAX 环境、SAC、课程学习）、4 结果、5 Conclusion（[1.pdf](data/papers/1.pdf) p.2 到 p.22）。

综述与理论型论文例外：Tipaldi 等按应用领域分节（4 轨道转移、6 交会对接制导、10 结论）；Koenig 与 D'Amico 按“问题→可达集性质→半无限凸规划→三步算法→算例”展开。

## 分节 Reference 按需加载地图（写哪一节只调哪一份）

| 写作阶段 / LaTeX 章节 | 调用 `section` 参数 | 包含的核心细则 |
| :--- | :--- | :--- |
| 摘要、关键词、Highlights（最后落笔） | `01_abstract_keywords` | 4 动作逐句骨架、200-260 词、1-2 锚点数字、0 公式 0 引用、正反例 |
| `01_intro.tex` 引言 | `02_introduction` | 五段式占比、经典/学习法短板归类、Gap 句式、Table 1 谱系表、贡献与组织段 |
| `02_problem.tex` 问题建模 | `03_problem_formulation` | 9 步固定顺序、LVLH/动力学、MDP/PAMDP、代价回报符号对齐、约束处置与量纲 |
| `03_method.tex` 依托与主体算法 | `04_method_and_algorithm` | 背景算法与选型机理、四块主体公式、唯一总框架图规范、Algorithm 1 与实现信息、理论二选一 |
| `04_experiments.tex` 数值实验 | `05_experiments` | 双层次算例、4.1 设置与 12 字段超参表、公平性声明、三步解读法、5 项附加评估与耗时表 |
| `05_conclusion.tex` 讨论/结论/声明 | `06_discussion_conclusion` | 讨论与限制、三段式结论、具体 Future work、Elsevier/IEEE/顶会声明与排版 |
| 定稿终审与 LaTeX 门禁 | `checklist_and_defects` | 12 条配额检查表、10 条库内缺陷清单、PaperWriter 逐节 LaTeX 执行门禁 |
| 查库内 17 篇样本证据与对照表 | `literature_matrix` | 17 篇已入库真实论文样本清单与横向对照表（仅查对标先例时按需拉取） |

## 十二、定性与定量的分配总表

| 章节 | 定性角色 | 定量角色 | 硬性约束 |
| --- | --- | --- | --- |
| 摘要 | 主体叙述（4 动作） | 1 到 2 个锚点数字 | 200-260 词、无公式、无引用 |
| 引言 | 五段式背景/综述/Gap | 短板可给量级 | 不承诺百分比结果、必有组织段 |
| 问题建模 | 坐标系/假设/约束处置 | 全部符号化与物理量级 | 9 步顺序、代价回报符号对齐、无长推导 |
| 依托与主体方法 | 选型机理与结构创新 | 关键 Bellman/映射/损失式 | 误差落点须声明、1 框架图 + 1 伪代码 |
| 实验设置 | 算例分工与基线差异 | 全参数表加超参表 | 公平性声明与软硬件清单必写 |
| 实验结果 | 三步法读数加机理 | 全量指标加统计口径与样本量 | 每表每图后必有 1-2 段解读、必给耗时表 |
| 讨论与限制 | 跨算例机理与失效边界 | 条件化引用已有结果 | 必须落到具体物理/算法限制 |
| 结论 | 逐条回扣引言贡献 | 至多 1 个锚点数字 | 3 段式、不新增主张/符号、具体 future work |

## 十六、写作顺序与一致性通扫

1. 先定总体骨架与第 2 节建模公式编号，因为后文全部符号与实验参数依赖它。
2. 写第 3 节方法结构式、约束处置说明与误差落点声明，再画总框架图并写 `Algorithm 1` 与实现信息段。
3. 第 4.1 节实验设置在汇总数据之前先写死：锁死初值分布、网格、权重、预算、基线差异与公平性声明，防止后期回溯改口。
4. 结果与图表严格按“一表或一图配一到两段三步法解读”的顺序同步写，先定图内字号、线型图例与物理单位。
5. 讨论与限制段最后写，只基于已完成且通过核验的实验结果作边界归纳。
6. 结论写完后立刻回到引言，逐条核对引言贡献列表与结论第 2 段是否 1:1 严格对齐。
7. 摘要放到最后写，1 到 2 个头条锚点数字直接从实验表格真值提取，绝不预编。
8. 末轮符号一致性通扫：核对 $\gamma$ 与 $\beta$ 的关系、$\Delta t$ 与 $N$ 的关系、脉冲上限符号（$I_{\max}$ vs $\Delta v_{\max}$）、代价极小化与回报极大化的符号对齐、约束落点（硬映射/环境终止/软惩罚）在全文所有章节、图表、伪代码与附录中完全一致。

## 确定性规范体检脚本（`scripts/`）

- 规则配置：`scripts/rule_spec.json`（摘要 200-260 词/0 公式/0 引用/含数字锚点、引言组织段、总框架图、伪代码、超参表、公平性声明、耗时硬件表、Future work、零占位符残留）。
- 调用入口：在 `PaperWriter` 中直接调用工具 `audit_writing_norm_compliance(project_dir, norm_id="spacecraft_control_rl_dl")`，或在命令行运行 `python scripts/check_norm.py <project_dir>`。
