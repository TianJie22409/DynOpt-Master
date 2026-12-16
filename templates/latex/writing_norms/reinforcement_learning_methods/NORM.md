---
norm_id: reinforcement_learning_methods
class_index: "6"
core_focus: 策略与值结构
title: 第六类：强化学习算法与方法（策略与值结构型）
version: "2.0"
paper_type: rl_algorithm_policy_value_structure
target_venues:
  - NeurIPS
  - ICLR
  - ICML
  - AAAI
  - JMLR
  - IEEE TNNLS / TPAMI
triggers:
  - 第六类
  - 强化学习算法
  - DRL
  - 策略结构
  - 值函数结构
  - PAMDP
  - 参数化动作空间
  - 混合动作空间
  - 离线强化学习
  - 约束强化学习
  - Diffusion Policy
  - 自适应动作时长
summary: 第六类（主贡献落在策略与值结构）：面向通用强化学习算法与方法论文的五维综述、PAMDP/MDP Bellman 构造、Definition 回指伪代码、全字段双分类超参表、独立算力声明与会议 Limitations 技能包。
---

# 第六类：强化学习算法与方法写作规范（总体架构与引导）

适用范围：主贡献在于提出新的策略表示、值函数结构、参数化/混合动作空间处理（PAMDP）、自适应动作时长/事件触发、约束或离线强化学习及扩散策略等通用 RL 算法与方法论文；验证以主流基准环境套件（MuJoCo / DMC / MinAtar / PAMDP 套件 / 控制仿真）上的多随机种子学习曲线、系统消融与算力透明披露为核心。

> 渐进式调用纪律：本文件仅提供第六类论文的定类判据、总体骨架、定性定量分配、写作顺序与分节索引。进入任一具体章节动笔前，必须先调用 `load_writing_norm_section(section="<ref_id>")` 加载该节详细模板与正反例；定稿前先调 `load_writing_norm_section(section="checklist_and_defects")` 并运行 `audit_writing_norm_compliance(project_dir)` 做确定性体检，再执行 TeX 编译与四重审计。

## 零、定类判据、子型细分与混类衔接

1. 直接选用本规范（`reinforcement_learning_methods`）的判定依据：
   - 主贡献落在“策略与值结构”上（动作空间参数化与解耦、分布型动作、策略约束与安全可达、时间抽象/何时行动、扩散策略生成等），目标期刊或顶会看重通用算法创新、与既有路线的精准对照、全字段超参表、多种子统计与算力透明性；
   - 典型细分形态：
     - 子型 A（混合/参数化动作空间与值结构型，如 P-DQN / MP-DQN / DA-AC / HyAR / CHPO）：核心为 PAMDP Bellman 构造、与连续松弛/交替更新两条路线的严格对照；
     - 子型 B（时间抽象、约束/可达避碰与生成式策略型，如 Learning When to Act / TempoRL / MOSEAC / Reach-Avoid RL / Model-based Diffusion）：核心为 `Definition` 编号自适应机制、伪代码回指与 NeurIPS 规范的 `Limitations` 独立小节。
2. 混类论文叠加规则（按主贡献定主类，次要体例通过 `secondary_norm_id` 补足）：
   - 主贡献面向特定航天器轨道交会/低推力转移物理任务闭环且强调双层次物理基准、摄动外推与开环真值对照：改用第一类 `spacecraft_control_rl_dl`；
   - 主贡献为遗憾率、PAC 或有限样本复杂度上下界证明（实验仅作辅助短节）：改用第七类 `learning_theory_and_online_learning`；
   - 主贡献为多智能体联合动作空间、CTDE 信息结构、对手池或追逃博弈交互：改用第八类 `multi_agent_and_game_learning`。
3. 八类共用底线（强制遵守）：摘要给基准与性能锚点且不给超参；引言含缺口句 + 带节号贡献 + 路线图；方法给完整伪代码与架构图；实验给全字段超参表、多任务差异、算力与多种子均值±标准差；图表必有解读；必写 `Limitations`；附录按对象组织证明与超参细表。

## 一、总体骨架

第六类论文的九段式结构高度标准化，直接适配 NeurIPS / ICLR / ICML 顶会与 JMLR / TNNLS 期刊：

1. Abstract（1 句问题 + 1 句基线缺陷 + 1 句策略/值/动作机制 + 1 到 2 个量化数字[环境数或性能提升]；0 公式 0 引用 0 超参）
2. Keywords（期刊版必填；会议版按模板可选）
3. 1 Introduction（问题与基线短板 → 技术缺口 → 3 条带节号贡献，克制定位不夸大 → 组织段）
4. 2 Related work（独立成节，按动作空间、优化器、目标函数、策略类、环境模型五个维度归类；逐条与既有路线对照）
5. 3 Preliminaries（MDP 或 PAMDP 严格定义、核心 Bellman 关系、既有技术路线对比与记号约定）
6. 4 Method（结构式推导 → 网络结构与总框架图 → 损失函数 → `Definition` 编号关键超参/自适应规则 → `Algorithm 1` 伪代码并回指定义编号 → 可选正确性/收敛性定理，长证明放附录）
7. 5 Experiments（基准环境与维度表 → 分算法/分环境全字段超参表与多任务差异表注 → 多种子学习曲线与误差棒统计 → 逐模块消融 → 独立算力声明）
8. 6 Limitations（会议版强制单列；期刊版可并入结论末段）
9. 7 Conclusion（克制复述核心突破，不夸大边界）→ Appendix（超参细表、独立算力、环境维度表、完整伪代码、按所证定理命名的证明）→ Declarations / Checklist → References

## 二、分节 Reference 按需加载地图（写哪一节只调哪一份）

| 写作阶段 / LaTeX 章节 | 调用 `section` 参数 | 包含的核心细则 |
| :--- | :--- | :--- |
| 摘要与关键词（最后落笔） | `01_abstract_keywords` | 四动作 RL 摘要模板、160-240 词、环境数/性能提升锚点、0 公式 0 引用 0 超参 |
| `01_intro_related.tex` 引言与相关工作 | `02_introduction_and_related` | 3 条带节号克制贡献、五维 Related work 归类（对标 PADQN §2.3）、路线图段 |
| `02_method.tex` 预备知识与方法 | `03_preliminaries_and_method` | PAMDP Bellman 方程、PA-DDPG vs Q-PAMDP 路线对照、Definition 编号规则（MOSEAC）、伪代码回指与总框架图 |
| `03_exp_setup.tex` 实验配置、超参表与算力 | `04_experiments_and_hyperparams` | 11+ 字段双分类超参表（DA-AC/CHPO）、多任务差异表注、独立算力节（Appendix D）、环境维度表（DMC Table 3） |
| `04_results.tex` 曲线、消融与统计显著性 | `05_curves_ablation_statistics` | 多种子均值±标准差、误差棒图注范式、图上仅画均值声明、组件消融与三步解读法 |
| `05_conclusion.tex` 局限、结论与附录 | `06_limitations_conclusion_appendix` | 会议强制 Limitations 与 Checklist 回应、克制结论（PADQN §5）、四块标准化 Appendix 与声明 |
| 定稿终审与 LaTeX 门禁 | `checklist_and_defects` | 15 项自查表、9 条 RL 算法论文拒稿雷区、PaperWriter 逐节 LaTeX 门禁 |
| 查库内样本证据与对照表 | `literature_matrix` | 10 篇库内 RL 算法与方法样本证据矩阵（仅查对标先例时按需拉取） |

## 三、定性与定量的分配总表

| 章节 | 定性角色 | 定量角色 | 硬性约束 |
| :--- | :--- | :--- | :--- |
| 摘要 | 问题、基线缺陷与策略/值机制 | 1 到 2 个环境数或性能提升锚点 | 160-240 词、0 公式、0 引用、0 超参 |
| 引言与相关工作 | 五维归类综述与既有路线逐条对比 | 贡献带节号 | 不夸大泛化边界；与既有动作空间路线逐条对照 |
| 预备知识与方法 | 机制直觉、路线对比与 `Definition` 规则 | MDP/PAMDP Bellman 式、损失式、`Algorithm 1` | 1 框架图 + 1 伪代码（回指 Definition 编号） |
| 实验设置与算力 | 任务说明、多任务差异解释 | 全字段分算法/分环境超参表、环境维度表、算力清单 | 缺任一核心超参字段或算力声明即判不合格 |
| 曲线与消融 | 学习动态与模块贡献机理 | 多种子均值±标准差/SE、最终得分表、消融曲线 | 图注必须写清误差棒含义与种子数 |
| 局限、结论与附录 | 坦诚边界与克制复述 | 附录放细表与完整证明 | 会议版必单列 `Limitations`；附录证明按对象命名 |

## 四、推荐写作顺序与终稿一致性通扫

1. 先锁定第 3 节 MDP/PAMDP 记号体系与核心 Bellman 方程，确保状态、离散动作 $k$、连续参数 $x_k$、策略网络与值网络参数 $(\theta, \omega)$ 符号无二义。
2. 撰写第 4 节结构创新公式、关键自适应规则 `Definition` 编号、总框架图及回指定义编号的 `Algorithm 1` 伪代码；如有收敛性命题，将完整证明写入按对象命名的附录。
3. 写死第 5 节实验配置、环境维度表、全字段双分类超参表（含多任务差异表注）及独立算力节，再按多种子均值±标准差生成学习曲线、主对比表与消融图。
4. 撰写第 2 节五维 `Related work`、第 6 节 `Limitations`、第 7 节克制 `Conclusion` 与第 1 节引言；最后从最终核验表中提炼数字落笔摘要。
5. 末轮符号通扫：核对伪代码中的步长/折扣因子/目标更新率与超参表字段名一一对应、多任务 batch size 或网络宽度差异全部写进表注、所有学习曲线图注均已标明种子数与误差棒定义（std 或 SE）。

## 五、确定性规范体检脚本（`scripts/`）

- 规则配置：`scripts/rule_spec.json`（摘要词数/0 公式/0 引用/环境或性能数字锚点、框架图、Algorithm 伪代码、全字段超参表、消融与多种子统计、计算资源/算力声明、Limitations/局限段、零占位符）。
- 调用入口：在 `PaperWriter` 中调用 `audit_writing_norm_compliance(project_dir, norm_id="reinforcement_learning_methods")`，或在命令行运行 `python scripts/check_norm.py <project_dir>`。
