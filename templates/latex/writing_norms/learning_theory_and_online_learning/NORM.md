---
norm_id: learning_theory_and_online_learning
class_index: "7"
core_focus: 率与界
title: 第七类：学习理论与在线学习（率与界型）
version: "2.0"
paper_type: learning_theory_regret_complexity_bounds
target_venues:
  - COLT
  - ALT
  - NeurIPS / ICML / ICLR (Theory)
  - JMLR
  - Mathematics of Operations Research
  - IEEE TIT
triggers:
  - 第七类
  - 学习理论
  - 在线学习
  - 遗憾界
  - Regret
  - Bandits
  - 在线凸优化
  - OCO
  - PAC
  - 有限样本复杂度
  - 下界与紧性
  - 校准与主动学习
summary: 第七类（主贡献落在率与界）：面向 Bandits、在线凸优化、校准、主动学习、PAC 与有限样本复杂度论文的上下界配对、假设必要性说明、正文证明取舍、目录化附录工程与开放问题技能包。
---

# 第七类：学习理论与在线学习写作规范（总体架构与引导）

适用范围：主贡献在于建立渐近或非渐近学习率、遗憾界（Regret bounds）、样本复杂度上界、信息论下界（Lower bounds / Impossibility）与紧性刻画的理论论文，涵盖多臂/线性/组合/异方差/非平稳 Bandits、在线凸优化（OCO / D-OCO / OFW）、校准与全预测、主动学习与 PAC 理论、以及 RL/MFG 有限样本收敛界；模型假设与严格数学证明是绝对主体，实验仅作简短辅助或完全省略。

> 渐进式调用纪律：本文件仅提供第七类论文的定类判据、总体骨架、定性定量分配、写作顺序与分节索引。进入任一具体章节动笔前，必须先调用 `load_writing_norm_section(section="<ref_id>")` 加载该节详细模板与正反例；定稿前先调 `load_writing_norm_section(section="checklist_and_defects")` 并运行 `audit_writing_norm_compliance(project_dir)` 做确定性体检，再执行 TeX 编译与四重审计。

## 零、定类判据、子型细分与混类衔接

1. 直接选用本规范（`learning_theory_and_online_learning`）的判定依据：
   - 主贡献落在“率与界”上：核心成果是显式依赖问题参数（$T, K, d, \rho, \gamma, \epsilon$）的上界定理、配对下界/不可能性结果、以及二者之间的紧性（如 up to polylogarithmic factors）与既有界对比表；
   - 典型细分形态：
     - 子型 A（纯上下界紧性型，如 COLT / ALT / NeurIPS Theory）：无数值实验，正文聚焦核心算法、主上界、配对下界与最核心引理的证明骨架，其余全量技术引理按 `Contents of Appendix` 与所证对象组织进附录；
     - 子型 B（率界加短实验验证型，如有限样本 TRPO-MFG / 在线 Frank-Wolfe）：主干完全按理论率与界写作，末尾仅配短小的 `Numerical experiments` 验证理论阶与有效性，不堆砌冗长超参表。
2. 混类论文叠加规则（按主贡献定主类，次要体例通过 `secondary_norm_id` 补足）：
   - 主贡献在连续时间 PDE 粘性解、QVI/HJBI-QVI 存在唯一性与验证定理：改用第二类 `theory_proof_and_simulation`；
   - 主贡献在耦合 HJB-FPK 平均场博弈 PDE 与质量守恒审计：改用第三类 `differential_and_mean_field_games`；
   - 主贡献在多智能体交互结构且证明了打破多智能体维数灾难的上界（如《Breaking the Curse of Multiagency》）：按率与界写主干时用本规范，若配大规模 MARL 基准与 CTDE 实验则叠加第八类 `multi_agent_and_game_learning`。
3. 八类共用底线（强制遵守）：摘要给精确率或紧性锚点且不写“实验表明”；引言含缺口句 + 带精确率的贡献条目 + 组织/路线图；假设集中编号并逐条交代必要性；定理依赖参数写全并与既有界对照；附录必须给目录且严格按所证对象命名；声明齐全。

## 一、总体骨架

第七类论文的八段式骨架极其讲究“上界—下界配对”与“正文留骨架、附录做全证”的紧凑张力：

1. Abstract（1 到 2 句问题设定 + 1 到 2 句主界/率的形式 + 1 句紧性或对既有界的改进幅度；绝不写“实验表明”；0 展示公式 0 引用）
2. 1 Introduction（含 `1.1 Contributions`[每条带精确率与既有界对比] + `1.2 Related work`[可合并，强推与既有界的横纵对比表 Table 1] + 路线图组织段）
3. 2 Preliminaries（一次性集中给完模型、定义、假设、记号；每条假设后紧跟“为什么需要它 / 能否去掉 / 公开问题”）
4. 3 Main results（上界定理[环境依赖 $T,K,d,\rho,\gamma$ 写全] + 每条主定理紧跟“与既有界的比较” + 对比表 + 正文只证核心引理/关键创新点并明示其余证明在附录）
5. 4 Lower bound / Impossibility（与上界成对出现，下界结论明确给出“匹配上界直至 polylog 因子”等紧性措辞）
6. 5 Numerical experiments（可选、短小克制，仅验证效率与理论缩放趋势，不堆砌大篇幅超参表）
7. 6 Open problems and future work / Conclusion（可直接设开放问题小节，列出 2 到 4 条精确理论方向）
8. Appendix（第七类最重部分：开头必给 `Contents of Appendix` 组织目录，每节严格按“所证对象”命名如 `Appendix E. OCO Analysis: Proof of Theorem 4.1`，引理跨正文与附录连续编号）→ Acknowledgements / References

## 二、分节 Reference 按需加载地图（写哪一节只调哪一份）

| 写作阶段 / LaTeX 章节 | 调用 `section` 参数 | 包含的核心细则 |
| :--- | :--- | :--- |
| 摘要与关键词（最后落笔） | `01_abstract_keywords` | 问题+主界率+紧性三段摘要、150-230 词、严禁“实验表明”、0 展示公式 0 引用 |
| `01_intro.tex` 引言与贡献 | `02_introduction` | `1.1` 带精确率与既有界对比的贡献（D-OCO / TRPO-MFG）、Table 1 率对比表、路线图 |
| `02_prelim.tex` 预备知识与假设 | `03_preliminaries_assumptions` | 模型/定义/假设/记号一次给齐、假设必要性说明（DA-AC 3.1）、公开问题同步声明 |
| `03_results.tex` 上界与下界主结果 | `04_main_results_and_lower_bounds` | 全参数依赖定理、与既有界逐条比较、上下界配对紧性措辞、正文证明取舍句式（OFW / D-OCO） |
| `04_appendix.tex` 附录证明工程 | `05_appendix_proof_engineering` | `Contents of Appendix` 目录（Separation Oracle）、按所证对象命名分节、常规计算指路、连续引理编号 |
| `05_conclusion.tex` 短实验与开放问题 | `06_experiments_open_problems` | 克制短实验范式（TRPO-MFG §3）、Open problems / Future directions 写法（Multiclass / Linear Bandits / Active Observing） |
| 定稿终审与 LaTeX 门禁 | `checklist_and_defects` | 15 项自查表、9 条学习理论拒稿雷区、PaperWriter 逐节 LaTeX 门禁 |
| 查库内样本证据与对照表 | `literature_matrix` | 10 篇库内学习理论与在线学习样本证据矩阵（仅查对标先例时按需拉取） |

## 三、定性与定量的分配总表

| 章节 | 定性角色 | 定量角色 | 硬性约束 |
| :--- | :--- | :--- | :--- |
| 摘要 | 问题设定与紧性/突破定性 | 精确主界率或紧性阶 | 150-230 词、0 展示公式、0 引用、不写“实验表明” |
| 引言与贡献 | 技术缺口、与既有分析思路差异 | 每条贡献给精确率 + Table 1 既有界对比 | 贡献不给率即判不合格；必有组织段 |
| 预备知识 | 每条假设的必要性与不可去掉性说明 | 模型、集中编号假设、全量记号 | 假设与公开问题一次给齐，后文只引标号 |
| 主结果与下界 | 证明创新点与正文留证取舍说明 | 含全参数依赖的上界/下界定理与 polylog 紧性 | 上界必须配下界或明确交代紧性与已有下界 |
| 附录证明 | `Contents of Appendix` 与每节归约路径 | 连续编号引理与全细节证明链 | 每节标题必写所证对象；常规计算明示去处 |
| 短实验与开放问题 | 开放问题与理论障碍拆解 | 可选短验证曲线（不堆超参） | 不得用实验替代理论论证；列 2-4 条精确开放方向 |

## 四、推荐写作顺序与终稿一致性通扫

1. 先写死第 2 节模型、记号表与集中编号假设（逐条附必要性说明），确保符号 $T, K, d, n, \rho, \gamma, \epsilon, \delta$ 在全篇绝不重名或隐含省略。
2. 逐条打通第 3 节上界定理与第 4 节配对下界定理及全部技术引理，完整写完附录证明（同步编号 `Appendix A`..`Appendix I` 与 `Contents of Appendix`）。
3. 决定正文保留哪些最具创新性的核心引理证明（用 OFW / D-OCO 范式明确交代本节只证哪几条、其余在附录哪几节）。
4. 整理与既有文献结果的横纵对比表 Table 1，核实每一个已有结果的假设强弱与对数因子，避免错引或漏注隐藏依赖。
5. 撰写第 1 节引言与带精确率的贡献条目、第 5 节短实验（如需）、第 6 节 `Open problems and future work`；最后落笔摘要。
6. 末轮符号通扫：核对所有 $\tilde O(\cdot)$ 中被隐藏的对数因子已在记号节显式说明、正文引用附录引理/节号 100% 精确无断链、常数与高概率 $1-\delta$ 依赖上下一致、假设编号全文零错引。

## 五、确定性规范体检脚本（`scripts/`）

- 规则配置：`scripts/rule_spec.json`（摘要词数/无展示公式/0 引用/含渐近率或界锚点/禁用“实验表明”、引言路线图、集中编号假设、上界定理与下界/紧性陈述、证明与按对象命名的附录组织、Open problems / Future directions、零占位符）。
- 调用入口：在 `PaperWriter` 中调用 `audit_writing_norm_compliance(project_dir, norm_id="learning_theory_and_online_learning")`，或在命令行运行 `python scripts/check_norm.py <project_dir>`。
