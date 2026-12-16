---
norm_id: numerical_optimal_control_trajectory
class_index: "4"
core_focus: 算法与复杂度
title: 第四类：最优控制数值方法与轨迹优化（算法与复杂度型）
version: "2.0"
paper_type: numerical_algorithm_trajectory_optimization
target_venues:
  - IEEE TAC
  - IEEE TCST
  - JGCD
  - Automatica
  - SIAM SISC / SICON
  - IEEE TRO / RAL
  - ICRA / IROS / RSS
triggers:
  - 第四类
  - 最优控制数值方法
  - 轨迹优化
  - 凸化
  - SCP
  - 直接法
  - 间接法
  - 伪谱法
  - iLQR / DDP / DiLQR
  - 实时求解器
  - 初值敏感性
  - 算法复杂度
summary: 第四类（主贡献落在算法与复杂度）：面向最优控制数值求解框架与轨迹优化论文的谱系定位、分步算法、有界次优与复杂度保证、初值敏感性表、带误差棒消融及公平计时对比技能包。
---

# 第四类：最优控制数值方法与轨迹优化写作规范（总体架构与引导）

适用范围：以新型数值求解算法或轨迹优化框架为主贡献的论文（直接配点/伪谱法、序列凸规划 SCP、半无限凸规划、并行 DDP/iLQR、轨迹束与拓扑并行优化、XTFC 极速配点、布尔/离散控制高速求解器等），核心论点落在收敛性、全局最优性或有界次优性、每步可行性、时间复杂度 $O(\cdot)$ 与在线实时性上。

> 渐进式调用纪律：本文件仅提供第四类论文的定类判据、总体骨架、定性定量分配、写作顺序与分节索引。进入任一具体章节动笔前，必须先调用 `load_writing_norm_section(section="<ref_id>")` 加载该节详细模板与正反例；定稿前先调 `load_writing_norm_section(section="checklist_and_defects")` 并运行 `audit_writing_norm_compliance(project_dir)` 做确定性体检，再执行 TeX 编译与四重审计。

## 零、定类判据、子型细分与混类衔接

1. 直接选用本规范（`numerical_optimal_control_trajectory`）的判定依据：
   - 主贡献落在“算法与复杂度”上：提出新的求解算法、凸化/分解/并行机制或热启动加速架构，核心价值通过算法性质（全局最优/有界次优/可行性/复杂度阶 $O(\cdot)$）与四步数值基准（初值敏感性、消融误差棒、公平计时）来证实；
   - 典型细分形态：
     - 子型 A（凸规划与理论保证型）：如半无限凸规划、无损凸化、SCP，强调与经典理论（如 primer vector）的几何对应、每次迭代均有可行解与有界次优性；
     - 子型 B（并行与高速轨迹优化型）：如并行 iLQR/DiLQR、GPU 批量优化 GATO、拓扑并行、几何约束多旋翼轨迹优化，强调壁钟时间、Horizon 扩展性、逐模块消融误差棒与实时闭环频率；
     - 子型 C（离散/大规模结构化求解型）：如极速函数连接理论 XTFC、开关/有限时域布尔网络最优控制，强调精确渐近复杂度 $O(\cdot)$ 与实测大规模算例双份并列。
2. 混类论文叠加规则（按主贡献定主类，次要体例通过 `secondary_norm_id` 补足）：
   - 主贡献落在航天器具体轨道任务的深度 RL 工程策略闭环、无复杂度/优化算法创新：改用第一类 `spacecraft_control_rl_dl`；
   - 主贡献落在粘性解存在唯一性或比较/验证定理：改用第二类 `theory_proof_and_simulation`；
   - 算法包含扩散模型或神经热启动网络训练（如 DiffOG / BI-LEVEL PINN）：以本规范为主骨架，叠加第五类 `pinn_and_operator_learning` 或第六类 `reinforcement_learning_methods` 的训练与超参表条款。
3. 八类共用底线（强制遵守）：摘要给锚点且不定义符号；引言含缺口句 + 贡献条目 + 组织/路线图；假设集中编号一次后文只引标号；方法给可复现细节；结果给误差定义或统计口径；图表必须被正文引用并解释；必须诚实写局限；声明齐全。

## 一、总体骨架

第四类论文的七段式骨架以“算法步骤 → 数学性质 → 多维数值验证”为主干：

1. Abstract（三件套硬锚：算法类型 + 数学/可行性保证 + 速度或精度量级；0 公式 0 引用 0 超参）
2. Keywords（5 到 7 个精准检索词）
3. 1 Introduction（五大算法族比较[间接法/直接法/凸化/采样/学习型] + 强推 Table 1 三维谱系定位表[求解代价 × 初值敏感性 × 实时性] + 缺口 + 贡献条目 + 组织段）
4. 2 Problem formulation（目标泛函、动力学与路径/终端约束、可行集 $\mathcal{F}$、凸性与非凸源头声明、可微性/光滑化与无量纲化）
5. 3 Algorithm（分步编号 Step 1/2/3 或 `Algorithm 1`；每步必须写清“算什么、为什么这样算”；说明与既有经典理论的对应关系）
6. 4 Properties（全局最优性、收敛性、有界次优性、anytime 迭代可行性、理论时间复杂度 $O(\cdot)$、迭代次数上界与实时性机理）
7. 5 Numerical examples（四步分步验证架构 + 收敛阶/迭代次数表 + 初值敏感性独立三线表 + 逐模块带误差棒消融曲线 + 公平 wall-clock 计时与参考解精度对比 + 理论复杂度与实测并列）
8. 6 Conclusion（算法保证复述 + 单条精度/速度锚点 + 适用边界与具体 Future work）→ Appendix（复杂推导与额外平台参数）→ Declarations → References

## 二、分节 Reference 按需加载地图（写哪一节只调哪一份）

| 写作阶段 / LaTeX 章节 | 调用 `section` 参数 | 包含的核心细则 |
| :--- | :--- | :--- |
| 摘要与关键词（最后落笔） | `01_abstract_keywords` | 三件套硬锚（算法+保证+速度/精度量级）、180-250 词、0 公式 0 引用 0 超参 |
| `01_intro.tex` 引言与谱系表 | `02_introduction` | 五大算法族对比、Table 1 三维谱系定位表（对标 8.pdf）、缺口、贡献与组织段 |
| `02_problem.tex` 问题建模 | `03_problem_formulation` | 目标/约束/可行集、显式声明凸性与可微性、无量纲化与离散转录细节 |
| `03_algorithm.tex` 算法与性质 | `04_algorithm_and_properties` | 分步编号与动机、Koenig & D'Amico 三步法、anytime 可行与有界次优、理论对应、复杂度 $O(\cdot)$ |
| `04_experiments.tex` 数值算例 | `05_numerical_examples` | 四步分步验证、初值敏感性表（2.pdf）、带误差棒消融（DiLQR）、公平计时与省略理由（BI-LEVEL PINN）、复杂度双份并列 |
| `05_conclusion.tex` 讨论/结论/声明 | `06_discussion_conclusion` | 局限边界、保证复述加单锚点、具体 Future work、声明与排版 |
| 定稿终审与 LaTeX 门禁 | `checklist_and_defects` | 15 项自查表、9 条数值轨迹优化拒稿雷区、PaperWriter 逐节 LaTeX 门禁 |
| 查库内样本证据与对照表 | `literature_matrix` | 12 篇库内最优控制数值方法与轨迹优化样本证据矩阵（仅查对标先例时按需拉取） |

## 三、定性与定量的分配总表

| 章节 | 定性角色 | 定量角色 | 硬性约束 |
| :--- | :--- | :--- | :--- |
| 摘要 | 算法类型、保证性质与实时定位 | 1 到 2 个速度/精度量级锚点 | 180-250 词、0 公式、0 引用、0 超参 |
| 引言 | 算法族谱系比较与核心短板 | Table 1 三维谱系定位 | 必有组织段；明确标出本文在谱系中的位置 |
| 问题建模 | 物理约束含义、非凸与不可微来源 | 目标、约束、可行集、离散维度 | 必须显式交代凸性与可微性 |
| 算法与性质 | 每步动机、理论几何对应、实时机理 | 伪代码/Step 1-3、次优界、$O(\cdot)$ 阶 | 每步写清“算什么+为什么”；性质必须落到可用性 |
| 数值算例 | 四步验证分工、公平性与省略基线理由 | 初值敏感表、迭代/耗时表、误差棒消融、硬件清单 | 必须给初值敏感性；理论复杂度与实测耗时双份并列 |
| 结论与局限 | 保证复述与失效边界 | 至多 1 条精度或速度锚点 | Future work 指向非凸/更大规模/在线部署/求解器耦合 |

## 四、推荐写作顺序与终稿一致性通扫

1. 先锁定第 2 节原始问题（连续/离散）、可行集 $\mathcal{F}$、凸化或松弛前后的精确关系及无量纲缩放因子。
2. 撰写第 3 节算法步骤（Step 1/2/3 或 `Algorithm 1`），逐行检查每一内部子问题（QP / SOCP / 线性方程组 / Riccati 前向后向扫）的输入、输出与终止容差。
3. 撰写第 4 节性质证明或推导：全局最优性/有界次优性、每次迭代可行性、迭代次数上界与每步时间复杂度 $O(\cdot)$，明确标注稀疏性或阶数假设（如 $K \le N$ 且 $K \ll N$）。
4. 锁定第 5 节四步验证设计与公平计时基准：固定硬件清单、参考解精度容差、随机种子数（如 5 seeds）、基线取舍理由与初值扰动网格，再填表作图。
5. 补写第 1 节谱系定位表 Table 1 与贡献列表、第 6 节结论与 Future work，最后落笔摘要。
6. 末轮一致性通扫：核对离散点数 $N$、状态控制维数 $(n_x, n_u)$、终止容差 $\epsilon_{\text{opt}}/\epsilon_{\text{feas}}$、初值敏感性表单位（如 $\Delta V^\star$ 与 $T^\star$）及硬件线程/GPU 型号在正文、表注与附录中完全一致。

## 五、确定性规范体检脚本（`scripts/`）

- 规则配置：`scripts/rule_spec.json`（摘要词数/0 公式/0 引用/速度或精度数字锚点、引言路线图、算法步骤或伪代码、复杂度或收敛/次优性保证、初值敏感性或消融误差棒、硬件计时与公平参考解声明、Future work、零占位符）。
- 调用入口：在 `PaperWriter` 中调用 `audit_writing_norm_compliance(project_dir, norm_id="numerical_optimal_control_trajectory")`，或在命令行运行 `python scripts/check_norm.py <project_dir>`。
