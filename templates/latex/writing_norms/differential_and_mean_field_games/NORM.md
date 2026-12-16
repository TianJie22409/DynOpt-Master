---
norm_id: differential_and_mean_field_games
class_index: "3"
core_focus: 均衡与耦合系统
title: 第三类：微分博弈与平均场博弈（均衡与耦合系统型）
version: "2.0"
paper_type: equilibrium_coupled_pde_mfg
target_venues:
  - SIAM SICON
  - Applied Mathematics & Optimization
  - IEEE TAC
  - Automatica
  - Journal of Computational Physics / SIAM SISC
  - NeurIPS / ICML (MFG-RL 版)
triggers:
  - 第三类
  - 微分博弈
  - 平均场博弈
  - MFG
  - Mean Field Game
  - HJB-FPK
  - Lasry-Lions 单调性
  - 纳什均衡
  - 鞍点均衡
  - 集群平均场控制
summary: 第三类（主贡献落在均衡与耦合系统）：面向微分博弈与平均场博弈论文的耦合 HJB-FPK 建模、单调性唯一性、结构保持离散格式、守恒审计与学习型 MFG 样本复杂度规范技能包。
---

# 第三类：微分博弈与平均场博弈写作规范（总体架构与引导）

适用范围：多决策主体耦合微分博弈（零和鞍点、非零和反馈/开环 Nash 均衡）与平均场博弈（MFG / MF-type control / 学习型 MFRL），核心对象为耦合的前后向系统（后向 HJB/HJBI 与前向 Fokker-Planck-Kolmogorov 方程）、Lasry-Lions 单调性与唯一性、结构保持数值格式（稳定性/一致性/单调性/收敛性）及质量守恒与密度非负定量审计。

> 渐进式调用纪律：本文件仅提供第三类论文的定类判据、总体骨架、定性定量分配、写作顺序与分节索引。进入任一具体章节动笔前，必须先调用 `load_writing_norm_section(section="<ref_id>")` 加载该节详细模板与正反例；定稿前先调 `load_writing_norm_section(section="checklist_and_defects")` 并运行 `audit_writing_norm_compliance(project_dir)` 做确定性体检，再执行 TeX 编译与四重审计。

## 零、定类判据、子型细分与混类衔接

1. 直接选用本规范（`differential_and_mean_field_games`）的判定依据：
   - 主贡献落在“多主体均衡与耦合系统”上：问题核心是均衡概念（鞍点、Nash、反馈均衡、开环均衡、$\epsilon$-MFNE）以及值函数 $V(x,t)$ 与群体分布 $m(x,t)$ 的双向耦合结构；
   - 典型三类细分形态：
     - 子型 A（耦合 PDE 分析型）：建立前后向 HJB-FPK 系统、Lasry-Lions 单调性假设、存在唯一性定理及质量守恒/密度非负性质；
     - 子型 B（结构保持数值格式型）：设计半拉格朗日、迎风有限差分或隐式伴随格式，严格按 stability → consistency → monotonicity → convergence 论证并审计守恒量与收敛阶；
     - 子型 C（学习型/大规模集群 MFG 型）：将 MFG 与深度网络/ResNet 或 TRPO 等策略优化结合，给出 exploitability 界或有限样本复杂度 $\tilde O(1/\epsilon^6)$ 并开展大规模集群仿真验证。
2. 混类论文叠加规则（按主贡献定主类，次要体例通过 `secondary_norm_id` 补足）：
   - 含复杂脉冲/停时 QVI 粘性解比较定理与验证定理：叠加第二类 `theory_proof_and_simulation` 的证明工程与附录规范；
   - 以深度学习/PINN 求解耦合 HJB-FPK 网络结构为主：叠加第五类 `pinn_and_operator_learning` 的独立 `Training setup`、层宽网格误差表与多种子失败模式披露；
   - 以 TRPO/RL 有限样本收敛界与下界紧性为主：叠加第七类 `learning_theory_and_online_learning` 的上下界配对与附录组织；
   - 侧重有限个异质多智能体 CTDE/对手池交互而非连续密度 $m(x,t)$ 极限：改用第八类 `multi_agent_and_game_learning`。
3. 八类共用底线（强制遵守）：摘要给锚点且不定义符号；引言含缺口句 + 贡献条目 + 组织/路线图；假设集中编号一次后文只引标号；方法给可复现细节；结果给误差定义或统计口径；图表必须被正文引用并解释；必须诚实写模型局限；声明齐全。

## 一、总体骨架

第三类论文的标准八段式骨架清晰稳定，耦合结构与守恒审计必须居于核心位置：

1. Abstract（4 句骨架：代表个体与耦合/扩散机制 → 本文系统与条件 → 唯一性/单调性/收敛性/样本复杂度结论 → 数值审计对象或大规模验证锚点）
2. Keywords（5 到 7 个，可附 MSC 2020 分类号如 `91A16`, `49N80`, `35Q89`, `65M06`）
3. 1 Introduction（均衡概念与耦合系统分类综述 → 技术缺口 → 贡献条目[带解性质或 $\tilde O(\cdot)$ 复杂度阶] → 组织段）
4. 2 Model（代表个体最优控制问题 → 耦合后向 HJB 与前向 FPK 极限系统 → 最优反馈律 → 两个扩散项符号相反铁律与物理警示 → 集中编号正则性与 Lasry-Lions 单调性假设）
5. 3 Equilibrium analysis（存在性、唯一性、质量守恒与密度非负三合一主定理 / 验证定理；明确其作为数值求解器自检指标的作用）
6. 4 Numerical method（半拉格朗日或迎风有限差分/隐式格式或学习求解框架 → stability / consistency / monotonicity / convergence 四性质逐条分析 → 结构保持 Remark → 经典解 vs 弱解两类收敛前提 / 学习型样本复杂度界）
7. 5 Numerical examples（验证目标与基线分工 → 收敛阶 EOC 表 → 质量守恒误差与密度非负定量审计 → 与解析解对比及参数扫描 → 大规模集群或学习型超参与性能对比）
8. 6 Conclusion（模型局限坦诚讨论 + 主结果收束 + 具体 Future work：多类玩家、非单调耦合、非马尔可夫、含跳或切换系统）→ Appendix（长证明与离散算子推导）→ Declarations → References

## 二、分节 Reference 按需加载地图（写哪一节只调哪一份）

| 写作阶段 / LaTeX 章节 | 调用 `section` 参数 | 包含的核心细则 |
| :--- | :--- | :--- |
| 摘要、关键词与 MSC（最后落笔） | `01_abstract_keywords` | 4 句耦合系统摘要模板、180-250 词、0 公式 0 引用、质量守恒/非负/单调性锚点 |
| `01_intro.tex` 引言 | `02_introduction` | 均衡概念分类综述、耦合病态/数值失稳缺口、贡献条目（含 $\tilde O$ 界）与组织段 |
| `02_model.tex` 模型与耦合系统 | `03_model_and_assumptions` | 代表个体问题、前后向 HJB-FPK 耦合方程、最优反馈律、双扩散项反号警示、Lasry-Lions 单调性假设 |
| `03_analysis_numerics.tex` 均衡与数值格式 | `04_equilibrium_and_numerics` | 唯一+守恒+非负三合一主定理、稳定性四性质分析、结构保持 Remark、两类收敛与 TRPO 样本复杂度 |
| `04_experiments.tex` 数值算例与审计 | `05_numerical_examples` | 验证目标与基线、收敛阶、质量守恒与非负定量审计、解析解对拍、集群/学习型超参表与图读数 |
| `05_conclusion.tex` 局限/结论/声明 | `06_discussion_conclusion` | 模型局限专段、三段结论、四类具体 Future work（多类/非单调/非马尔可夫/跳切换）、声明与体例 |
| 定稿终审与 LaTeX 门禁 | `checklist_and_defects` | 15 项自查表、8 条 MFG/微分博弈高频拒稿雷区、PaperWriter 逐节 LaTeX 门禁 |
| 查库内样本证据与对照表 | `literature_matrix` | 8+ 篇库内微分博弈与 MFG 代表文献及教材证据矩阵（仅查对标先例时按需拉取） |

## 三、定性与定量的分配总表

| 章节 | 定性角色 | 定量角色 | 硬性约束 |
| :--- | :--- | :--- | :--- |
| 摘要 | 均衡概念、耦合机制与系统性质 | 唯一性/守恒审计或 $\tilde O(\cdot)$ 样本复杂度锚点 | 180-250 词、0 公式、0 引用、不定义符号 |
| 引言 | 按均衡类型与耦合解法综述 + 技术缺口 | 样本复杂度/收敛阶可给精确阶 | 必有缺口句、贡献条目与组织段 |
| 模型与假设 | 代表个体意图、信息结构、反号物理机理 | 耦合 HJB-FPK、反馈律、单调性积分不等式 | 必须显式点明双扩散项反号后果；假设集中编号 |
| 均衡与数值方法 | 性质证明思路与结构保持 Remark | 三合一主定理、离散算子伴随性、误差/复杂度界 | 按 stability/consistency/monotonicity/convergence 顺序写 |
| 数值算例 | 验证目标、算例分工与结构读数 | 收敛阶表、质量漂移 $|\int m-1|$、$\min m$、基线与参数扫描 | 守恒量必须定量审计；每图每表后必有文字解读 |
| 局限与结论 | 坦诚边界假设与主结论回扣 | 不新增未证数字或新表 | 单列模型局限；Future work 指向具体扩张障碍 |

## 四、推荐写作顺序与终稿一致性通扫

1. 先锁定第 2 节均衡定义（鞍点/Nash/开环/反馈/MFNE）、状态域 $\Omega$、初边值条件与前后向耦合系统，彻底检查 HJB 与 FPK 扩散项符号相反且边界条件互为伴随。
2. 写死集中编号假设（正则性、增长性、初值光滑非负归一、Lasry-Lions 单调性），全文后续定理只引编号不重复展开。
3. 撰写第 3 节均衡存在唯一性与守恒/非负定理，并显式声明其将作为第 5 节数值求解器的定量审计指标。
4. 撰写第 4 节离散格式或学习算法：数值法严格按稳定性→一致性→单调性→收敛性四段展开并配结构保持 Remark；学习型 MFG 给 exploitability 与有限样本复杂度界。
5. 撰写第 5 节数值算例：先写验证目标与基线，再出解析解对拍、收敛阶表、总质量守恒误差、最小密度 $\min m$、参数扫描及大规模集群/学习对比。
6. 撰写第 6 节模型局限与结论，回扣引言贡献条目；最后落笔摘要，确保零公式、零引用且与正文结论完全一致。
7. 末轮符号通扫：核对 $V(x,t)$ 与 $m(x,t)$ 时间方向（后向终值 $V(x,T)=G(x,m(T))$ vs 前向初值 $m(x,0)=m_0(x)$）、扩散系数 $\nu$ 与 $\frac{\nu^2}{2}$ 系数一致性、HJB 与 FPK 扩散项正负号、最优控制 $u^*(x,t)$ 符号、离散网格步长 $(h,\Delta t)$ 与离散质量 $h\sum_i M_i^n$ 全文无冲突。

## 五、确定性规范体检脚本（`scripts/`）

- 规则配置：`scripts/rule_spec.json`（摘要词数/0 公式/0 引用、引言组织段、均衡概念与耦合 HJB-FPK 系统、集中编号假设含单调性、定理与证明体例、质量守恒或密度非负/稳定性收敛性分析、模型局限与 Future work、零占位符）。
- 调用入口：在 `PaperWriter` 中调用 `audit_writing_norm_compliance(project_dir, norm_id="differential_and_mean_field_games")`，或在命令行运行 `python scripts/check_norm.py <project_dir>`。
