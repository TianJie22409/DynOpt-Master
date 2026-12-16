---
norm_id: theory_proof_and_simulation
class_index: "2"
core_focus: 定理与解概念
title: 第二类：脉冲控制与冲量最优控制理论（定理推导加仿真验证型）
version: "2.1"
paper_type: theory_proof_and_simulation
target_venues:
  - Applied Mathematics & Optimization
  - SIAM SICON
  - IEEE TAC
  - Automatica
  - Systems & Control Letters
  - Journal of Control and Decision
  - NeurIPS / ICML / L4DC / CDC (理论版)
triggers:
  - 第二类
  - 粘性解
  - QVI / HJBI-QVI
  - 比较定理
  - 验证定理
  - 脉冲控制理论
  - 冲量最优控制
  - Lyapunov / LMI 稳定性
  - ADP 收敛性
summary: 第二类（主贡献落在定理与解概念）：面向脉冲控制与冲量最优控制理论推导加解析/仿真验证型论文的三子型骨架、证明工程模板与确定性体检技能包。
---

# 理论分析型论文写作规范（总体架构与引导）

适用范围：脉冲控制、微分博弈、粘性解与拟变分不等式（QVI/HJBI-QVI）、自适应动态规划（ADP）、脉冲系统稳定性与镇定、有限样本收敛界与复杂度分析等理论型论文；既覆盖纯理论加解析算例，也覆盖定理推导加数值仿真验证。航天 RL 实作型论文见同级技能包 `spacecraft_control_rl_dl`。

> 渐进式调用纪律：本文件仅提供三子型总体论文骨架、定性定量分配、写作顺序与章节索引。进入任一具体章节动笔前，必须先调用 `load_writing_norm_section(section="<ref_id>")` 加载该节详细模板、证明骨架与正反例；全部章节写完后，先调 `load_writing_norm_section(section="checklist_and_defects")` 并运行 `audit_writing_norm_compliance(project_dir)` 做确定性体检，再执行 TeX 编译与四重审计。

## 零、三子型判定、路由边界与实作规范衔接

动笔前先锁定所属子型与定理主链，避免骨架错位：

1. 直接使用本规范（`theory_proof_and_simulation`）的三类子型：
   - 子型 A（纯理论型）：核心成果为新算子/新解概念下的存在性、比较定理、唯一性与验证定理，无数值仿真或仅作极简备注（适配 AMO / SIAM SICON / JCD / Mathematics of Control, Signals, and Systems）；
   - 子型 B（理论加解析算例型）：完整定理链条后接一节“显式可解算例”（如 1D 缩放布朗运动、线性二次/线性收益脉冲停时博弈），构造候选值函数并逐条核实验证定理全部条件；
   - 子型 C（理论加数值仿真型）：完整定理/稳定性/收敛界推导后接独立大节 `Numerical examples` / `Simulation results`，通过参数表、结构读数图、参数扫描与既有理论条件量化对比表支撑理论紧致性与算法有效性（适配 IEEE TAC / Automatica / SCL / TNNLS / NeurIPS-ICML 理论版）。
2. 与其余七类规范的路由与衔接原则（先判后写，按主贡献定主类）：
   - 主贡献在航天系统与工程任务仿真：改用第一类 `spacecraft_control_rl_dl`；
   - 主贡献在多主体均衡与耦合 HJB-FPK 系统（微分博弈 / MFG）：改用第三类 `differential_and_mean_field_games`；
   - 主贡献在最优控制求解算法与复杂度：改用第四类 `numerical_optimal_control_trajectory`；
   - 主贡献在 PINN / 算子学习网络结构与训练方案：改用第五类 `pinn_and_operator_learning`；
   - 主贡献在通用 RL 策略/值结构：改用第六类 `reinforcement_learning_methods`；
   - 主贡献在学习理论遗憾率与上下界紧性（Bandits / OCO / PAC）：改用第七类 `learning_theory_and_online_learning`；
   - 主贡献在多智能体交互与博弈学习架构：改用第八类 `multi_agent_and_game_learning`；
   - 混合型论文（如 ADP 脉冲控制、带收敛证明的航天 RL 制导）：按主贡献锁定主规范，同时通过 `secondary_norm_id` 按需叠加次要规范章节（例如叠加第一类超参表/公平性声明/耗时表）。
3. 八类共用底线（一律遵守）：摘要给锚点且不定义符号；引言含缺口句 + 贡献条目 + 组织/路线图；假设集中编号一次后文只引标号；方法有可复现细节；结果有误差定义或统计口径；图表必须被正文引用并解释；必须诚实写局限或失败模式；投稿声明齐全。

## 一、总体骨架

理论型论文三种子型骨架共用主体，核心差异落在验证章：

1. 纯理论型：
   - Abstract → Keywords（含 `Keywords and phrases` 或 MSC 2020 分类号）
   - 1 Introduction（五段式 + 贡献列表 + 必须写到“定理在第几节”的路线图段）
   - 2 Model, assumptions, and QVI / HJBI-QVI（记号、动力学、上下值函数、集中编号假设 `(H1)-(Hk)`、先行算子与解概念定义）
   - 3 Viscosity characterization / Existence（DPP 与存在性定理）
   - 4 Comparison theorem and uniqueness（缩放引理、比较定理、唯一性定理与主结果 Corollary）
   - 5 Verification theorem（最优 QVI-control 构造与验证定理）
   - 6 Conclusion（纯定性收束 + 具体 future work）→ Appendix（长证明与目录）→ Acknowledgements / Funding / Declarations → References
   - 证据：《A Zero-Sum Deterministic Impulse Controls Game in Infinite Horizon with a New HJBI-QVI》节号与定理位置（§4.1 定理 3 给粘度解刻划，§5 给唯一性，Corollary 1 收主结果，末尾直接接 Acknowledgements、Funding、Declarations，P.16 到 P.30）。
2. 理论加解析算例型：
   - 在上述骨架的 Verification theorem 之后接一节 `Solvable example` / `Explicit analytical example`：先写显式动力学与收益参数（如 1D scaled Brownian motion + 线性运行收益 + 固定加比例脉冲成本），再做 QVI 自由边界启发式分析求出候选值函数与切换阈值，最后**逐条对照验证定理的每一条假设与边界正则性条件**完成闭合核验。
   - 证据：《Nonzero-Sum Stochastic Differential Games Between an Impulse Controller and a Stopper》§1 P.3 明写 “building on the verification theorem, we present an example of solvable impulse controller and stopper game”，先做 QVI 启发式分析再取两对候选解并用验证定理逐条核对。
3. 理论加数值仿真型：
   - 在定理体系（含可选算法伪代码与复杂度定理）之后接独立大节 `Numerical examples` / `Simulation results`，节内固定分三小块：A. 仿真平台与参数表 → B. 分工清晰的算例与结构特征图读数 → C. 参数敏感性扫描及与既有理论条件/方法的量化对比表。
   - 证据：《Feedback Nash Equilibria in Differential Games With Impulse Control》§V NUMERICAL EXAMPLES（P.12 起，含 Table II 参数表与 Fig. 1 到 Fig. 5）；《Stabilization of Positive Systems With Time Delay via the Takagi-Sugeno Fuzzy Impulsive Control》§V NUMERICAL EXAMPLES（P.7）；《Physics-Based Online Adaptive Koopman Model Predictive Attitude Control ...》§V SIMULATION RESULTS（P.10，含 A. Simulation Platform and Parameters）；《Neuro-Optimal Event-Triggered Impulsive Control for Stochastic Systems via ADP》§VI CONCLUSION。

路线图段硬要求：引言末段必须写清楚**每一条核心定理落在第几节**，形成逻辑推导链条。
- 证据：《Stochastic differential games involving impulse controls》§1 P.1 一整段：“In Section 2, we formulate the stochastic differential game problem and establish the associated QVI ... In Section 3, by the dynamic programming principle we prove that the lower and upper value functions satisfy the QVI in the viscosity solution sense. Then we establish the existence of the value by proving a uniqueness theorem for the QVI. Finally, we present a verification theorem which gives an optimal strategy of the game involving impulses in Section 4.”

## 分节 Reference 按需加载地图（写哪一节只调哪一份）

| 写作阶段 / LaTeX 章节 | 调用 `section` 参数 | 包含的核心细则 |
| :--- | :--- | :--- |
| 摘要、关键词与 MSC（最后落笔） | `01_abstract_keywords` | 6 句理论摘要骨架、180-250 词、0 公式、点明解概念与定理类型、MSC 2020 |
| `01_intro.tex` 引言 | `02_introduction` | 五段式、多维综述矩阵、技术失效型 Gap、写到定理节号的路线图段、双贡献模板与精确阶 |
| `02_model.tex` 模型与假设 | `03_model_and_assumptions` | 空间与策略严格区分、脉冲动力学、上下值函数、集中编号 `(H1)-(Hk)`、先行算子与解概念动机 |
| `03_theorems.tex` 定理与证明 | `04_theorems_and_proofs` | 铺垫句铁律、三条理论链（QVI/Lyapunov-LMI/ADP）、比较定理与验证定理四步证明骨架、附录规范 |
| `04_simulation.tex` 解析/仿真验证 | `05_verification_simulation` | 解析可解算例 + 三例式数值仿真、参数表、四类图结构读数句、参数扫描、理论条件对比表 Table I |
| `05_conclusion.tex` 局限/结论/体例 | `06_discussion_conclusion` | 三处讨论承接、5 类局限、三段结论、3 种 Future work 模板、体例与数学精准引文句式 |
| 定稿终审与理论 LaTeX 门禁 | `checklist_and_defects` | 11 条配额检查表、12 条库内缺陷清单、PaperWriter 理论论文 LaTeX 执行门禁 |
| 查库内 22 篇样本证据与对照表 | `literature_matrix` | 22 篇已入库理论与理论+仿真论文样本清单与横向对照表（仅查先例时按需拉取） |

## 十、定性与定量的分配总表

| 章节 | 定性角色 | 定量角色 | 硬性约束 |
| --- | --- | --- | --- |
| 摘要 | 解概念与定理类型叙述 | 至多一个率或量级 | 180-250 词、无公式、无数值表 |
| 引言 | 归类综述、技术缺口与贡献 | 收敛率与复杂度可给精确阶 | 必须含“写到定理所在节”的路线图段 |
| 模型与假设 | 策略区分与解概念动机 | 全部空间、方程、算子符号化 | 假设集中编号 `(H1)-(Hk)`、算子先行定义 |
| 定理章 | 铺垫句、来源说明与 Remark | 关键不等式、缩放式与估计式 | 每条定理前必有铺垫句、只引假设标号 |
| 证明 | 证明思路与步骤衔接 | 惩罚函数、估计链与参数极限 | 短证明随排、长证明入附录并正文交代、QED 统一 |
| 解析/数值验证 | 验证目标、算例分工与结构读数 | 参数表、理论条件对比表、误差与耗时 | 每图必有结构读数句、诚实写明覆盖边界 |
| 讨论与结论 | 局限边界与主定理逐条回扣 | 不摆新表新数字 | future work 2-4 条具体到模型扩张与技术难点 |

## 十三、写作顺序与自检

1. 先写第 2 节模型与假设清单，因为全部定理、证明与仿真参数均依赖它；假设编号 `(H1)-(Hk)` 一旦锁定，全文绝不改序。
2. 紧接写清定义与算子清单，核对后文定理里即将出现的每一个算子均已先行给出显式公式定义。
3. 按逻辑依赖顺序（存在性 → 缩放引理 → 比较定理 → 唯一性 → 主结果 Corollary → 验证定理，或 Lyapunov/LMI / ADP 链条）逐条写定理；每写一条先写铺垫句，再写短证明或明确交代附录证明去处。
4. 先定比较定理（参数化加倍变量不等式 + 极限）与验证定理（QVI-control 构造 + 逐区间 Itô/链式法则展开）的证明骨架，再填具体估计项，杜绝逻辑跳跃。
5. 定理链条全部写完后再回填引言贡献列表与路线图段，确保每条贡献精确对应一条真实已证定理，绝不出现无支撑的“首次”声明。
6. 验证节先写验证目标与算例分工，再落平台与参数表、理论条件对比表，最后按“一图一段结构读数”配图与参数扫描。
7. 结论与 future work 最后定稿，逐条回扣引言贡献；future work 2 到 4 条均落到具体模型扩张与技术障碍；摘要最后落笔。
8. 末轮一致性通扫：假设标号 `(H1)-(Hk)` 引用是否完全一致；定理/引理/推论编号是否连续且依赖无循环；QED 符号是否全文统一；附录每节标题是否标明所证定理；算子符号在模型章、定理章、验证章是否完全同义；$\sup/\inf$ 顺序在上下值函数 $V^\pm$、Hamiltonian $H^\pm$ 与 QVI 三处是否严格自洽。

## 确定性规范体检脚本（`scripts/`）

- 规则配置：`scripts/rule_spec.json`（摘要 180-250 词/0 公式/0 引用、引言含写到定理节号的路线图段、集中编号假设、定理/引理/推论与证明环境、解概念或理论算子、Future work、零占位符残留）。
- 调用入口：在 `PaperWriter` 中直接调用工具 `audit_writing_norm_compliance(project_dir, norm_id="theory_proof_and_simulation")`，或在命令行运行 `python scripts/check_norm.py <project_dir>`。
