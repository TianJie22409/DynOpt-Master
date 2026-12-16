---
norm_id: pinn_and_operator_learning
class_index: "5"
core_focus: 网络结构与训练方案
title: 第五类：物理信息神经网络与算子学习（网络结构与训练方案型）
version: "2.0"
paper_type: pinn_neural_operator_sciml
target_venues:
  - Journal of Computational Physics
  - CMAME
  - SIAM SISC
  - Nature Machine Intelligence
  - JMLR
  - NeurIPS / ICLR / ICML (SciML)
triggers:
  - 第五类
  - PINN
  - 物理信息神经网络
  - 算子学习
  - DeepONet
  - FNO
  - TFC / XTFC
  - PIELM
  - BSDE 神经求解
  - 配点采样
  - 自适应损失加权
summary: 第五类（主贡献落在网络结构与训练方案）：面向 PINN、算子学习、TFC/XTFC 与 BSDE 神经求解论文的损失加权、配点演变、独立训练配置、网格误差表、多种子统计与失败模式披露技能包。
---

# 第五类：物理信息神经网络与算子学习写作规范（总体架构与引导）

适用范围：以网络架构改造、物理约束嵌入、自适应损失加权、自适应配点采样或神经算子训练方案为方法主体的科学机器学习（SciML）论文（包括各类 PINN、lbPINN、AM-PINN、FDE-PINN、AW-EL-PINN、PIELM、Deep-TFC/XTFC、DeepONet、FNO、多分辨率 PDE 学习与 BSDE 深度求解族）；数学方程（正问题、反问题、泛函/算子逼近）作为测试设定，核心证据来自固定表型的网格误差表、消融与多种子稳健性分析。

> 渐进式调用纪律：本文件仅提供第五类论文的定类判据、总体骨架、定性定量分配、写作顺序与分节索引。进入任一具体章节动笔前，必须先调用 `load_writing_norm_section(section="<ref_id>")` 加载该节详细模板与正反例；定稿前先调 `load_writing_norm_section(section="checklist_and_defects")` 并运行 `audit_writing_norm_compliance(project_dir)` 做确定性体检，再执行 TeX 编译与四重审计。

## 零、定类判据、子型细分与混类衔接

1. 直接选用本规范（`pinn_and_operator_learning`）的判定依据：
   - 主贡献落在“网络结构与训练方案”上：提出新的损失平衡/自适应权重策略、可移动或残差驱动配点策略、因果/多分辨率/硬边界约束架构（如 TFC/XTFC/PIELM）或新型神经算子，通过基准方程误差表、超参网格扫描与消融实验验证；
   - 典型细分形态：
     - 子型 A（PINN 损失加权与自适应配点型）：重点写清显式/自适应权重更新式、配点初始采样与迭代移动机理、训练收敛曲线（含 Loss 与权重演化）；
     - 子型 B（硬约束与极速求解型，如 Deep-TFC / XTFC / PIELM）：重点写清约束表达式解析构造、无边界惩罚项消融、线性/非线性最小二乘求解精度与毫秒级速度对比；
     - 子型 C（神经算子与高维 BSDE 求解型，如 FNO / DeepONet / Multi-resolution / BSDE）：重点写清算子输入输出泛函空间、离散分辨率无关性/泛化误差、跨分辨率测试与多种子均值±标准差统计。
2. 混类论文叠加规则（按主贡献定主类，次要体例通过 `secondary_norm_id` 补足）：
   - 航天轨道任务工程闭环应用为主、PINN 仅作子模块：改用第一类 `spacecraft_control_rl_dl`；
   - 求解耦合 HJB-FPK 平均场博弈并主打均衡唯一性与质量守恒审计：改用第三类 `differential_and_mean_field_games` 并叠加本规范第 4/5 节训练与误差表条款；
   - 带严格通用逼近定理或收敛率上下界证明：叠加第二类 `theory_proof_and_simulation` 或第七类 `learning_theory_and_online_learning` 的证明与附录体例。
3. 八类共用底线（强制遵守）：摘要给误差量级锚点且不定义符号；引言含缺口句 + 贡献条目 + 组织/路线图；方法给完整 $N_b,N_f,N_{data}$ 与迭代数；结果给误差定义、测试网格与多种子统计；图表必须被正文引用并解释；必须诚实披露失败模式与局限；声明齐全。

## 一、总体骨架

第五类论文拥有高度统一的九段式结构，最显著特征是“独立 `Training setup` 小节”与“按方程分节 + 固定表型误差网格”：

1. Abstract（问题类别 + 2 到 3 条网络/加权/配点机制要点 + 1 个误差量级锚点；0 公式 0 引用 0 网络层数）
2. Keywords（5 到 7 个精准检索词）
3. 1 Introduction（经典数值法 vs 既有 PINN/算子学习短板 → 训练病态技术缺口 → 贡献条目 → 组织段）
4. 2 Problem setup（控制 PDE / FDE / BSDE、边界与初值条件、严格区分正问题 Forward problem 与反问题 Inverse problem）
5. 3 Method（网络架构与唯一总框架图 → 显式或自适应损失加权公式 → 配点初始采样与自适应移动/聚集机理 → 因果性或硬物理约束嵌入）
6. 4 Training setup（独立成小节，严禁塞在零碎实现段！完整列出层数与宽度、激活、优化器与切换、$N_b,N_f,N_{data}$、迭代轮数/步数、学习率、随机种子数、测试网格与参考解来源）
7. 5 Results（先给误差定义式与测试网格 → 按基准方程分小节，每节一张固定格式误差表 + 训练收敛与权重演化曲线 + 真解/预测/逐点绝对误差三联图）
8. 6 Ablation and sensitivity（层数×每层神经元数网格误差表 + 配点数 $N_f/N_u$ 扫描表 + 初始权重与随机种子稳健性 + 最佳/最差配点对比 + 诚实披露失败模式）
9. 7 Discussion and limitations（维度扩展性、外推能力、加权与配点适用边界、结论收束与具体 Future work）→ Appendix / Supplementary（完整网络细节与额外算例）→ Declarations → References

## 二、分节 Reference 按需加载地图（写哪一节只调哪一份）

| 写作阶段 / LaTeX 章节 | 调用 `section` 参数 | 包含的核心细则 |
| :--- | :--- | :--- |
| 摘要与关键词（最后落笔） | `01_abstract_keywords` | 问题+机制要点+误差量级三件套、180-250 词、0 公式 0 引用、不写网络层数 |
| `01_intro.tex` 引言 | `02_introduction` | 数值法 vs SciML 综述、频谱偏置/梯度失衡/因果缺口、贡献与组织段 |
| `02_method.tex` 问题设定与方法 | `03_problem_and_method` | 正/反问题区分、唯一架构图、$\lambda_b/\lambda_r$ 与自适应权重、配点均匀初始化与可移动聚集机理 |
| `03_training.tex` 独立训练配置 | `04_training_setup` | 独立 `Training setup` 必备 10 字段（层宽/激活/优化器切换/$N_b,N_f,N_{data}$/迭代数/种子/测试网格） |
| `04_results.tex` 结果与消融敏感性 | `05_results_and_ablation` | 误差公式先行、层数×宽度网格表（lbPINNs）、$N_f/N_u$ 扫描、40k 收敛曲线、多种子 best/worst、失败模式与误差棒取舍 |
| `05_conclusion.tex` 讨论局限与结论 | `06_discussion_conclusion` | 维度扩展性/外推/策略适用面、三段结论、具体 Future work、补充材料指路与声明 |
| 定稿终审与 LaTeX 门禁 | `checklist_and_defects` | 15 项自查表、9 条 PINN/算子学习拒稿雷区、PaperWriter 逐节 LaTeX 门禁 |
| 查库内样本证据与对照表 | `literature_matrix` | 10 篇库内 PINN / TFC / 算子学习 / BSDE 样本证据矩阵（仅查对标先例时按需拉取） |

## 三、定性与定量的分配总表

| 章节 | 定性角色 | 定量角色 | 硬性约束 |
| :--- | :--- | :--- | :--- |
| 摘要 | 问题类别与 2-3 条机制要点 | 1 个相对 $L_2$ 误差或精度提升量级 | 180-250 词、0 公式、0 引用、不写层数 |
| 引言 | 数值法与 SciML 病态归类与缺口 | 误差量级背景对比 | 必有缺口句、贡献条目与组织段 |
| 问题与方法 | 正反问题区分、加权与配点物理机理 | 控制 PDE、总损失权重式、配点更新律 | 必须有唯一架构图与显式权重符号 |
| 训练设置 | 优化阶段切换与参考解说明 | 层宽、激活、学习率、$N_b,N_f,N_{data}$、迭代数、种子数 | 必须独立成节，严禁漏写配点数与迭代数 |
| 结果与消融 | 每图每表读数、失败模式归因、误差棒取舍声明 | 误差定义式、测试网格、层宽网格表、$N_f/N_u$ 扫描、均值±标准差 | 先给误差公式与测试网格；严禁只报最好一次 |
| 讨论与结论 | 维度扩展性、外推边界与结论收束 | 不新增未测算例 | 必须诚实披露失败模式与具体 Future work |

## 四、推荐写作顺序与终稿一致性通扫

1. 先锁定第 2 节各基准方程的精确 PDE/BC/IC 与正反问题定义，确定参考真解来源（解析解 / 高精度谱方法 / 极细 FEM 网格）。
2. 撰写第 3 节方法架构、显式/自适应损失权重表达式与配点采样演变机制，绘制唯一总框架图。
3. 独立写死第 4 节 `Training setup`：完整锁定层数宽度、激活、优化器（如 Adam + L-BFGS 切换点）、$N_b, N_f, N_{data}$、迭代轮数、学习率、随机种子数（3 到 10 seeds）与测试网格（如 $256\times 256$）。
4. 撰写第 5 节结果（先写误差公式 $\epsilon_t$ / Relative $L_2$，再按方程逐一给误差表、收敛曲线与场误差图）及第 6 节网格消融与敏感性（层数×宽度表、$N_f/N_u$ 表、best/worst 配点与失败模式分析）。
5. 撰写第 7 节讨论局限与结论、补充材料指路及第 1 节引言；最后落笔摘要。
6. 末轮符号通扫：核对 $N_b, N_f, N_r, N_{data}, N_u$ 记号全文一致（不混用 $N_f$ 与 $N_r$ 而不交代）、权重符号（$\lambda_b,\lambda_r$ vs $\epsilon,\xi$）与图注对齐、测试网格尺寸与表格有效数字一致、多种子数与图注误差棒说明一致。

## 五、确定性规范体检脚本（`scripts/`）

- 规则配置：`scripts/rule_spec.json`（摘要词数/0 公式/0 引用/误差量级数字锚点、总框架图、损失加权与 $N_b/N_f$ 配点数、误差定义与测试网格、消融与多种子均值±标准差统计、失败模式/局限披露、零占位符）。
- 调用入口：在 `PaperWriter` 中调用 `audit_writing_norm_compliance(project_dir, norm_id="pinn_and_operator_learning")`，或在命令行运行 `python scripts/check_norm.py <project_dir>`。
