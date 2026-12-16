# 数值算例与守恒审计细则（differential_and_mean_field_games）

## 一、章节开头：先写验证目标与算例分工，再写基线

算例章第一段严禁直接贴图或报参数，必须明确回答“做哪几组算例、每组验证什么性质、与谁对比”。
- 库内标准开篇范例（对标《A Mean-Field Game Control for Large-Scale Swarm Formation Flight in Dense Environments》§4）：
  > To verify the effectiveness, conservation fidelity, and robustness of our method, we conduct a series of numerical experiments spanning (i) an analytically solvable benchmark for convergence-order verification, (ii) coupled crowd-aversion dynamics for mass-conservation and nonnegativity auditing, and (iii) large-scale swarm scenarios benchmarked against baseline controllers.

## 二、三大强制量化审计指标（耦合系统论文必检）

任何求解耦合 HJB-FPK 系统的数值算例都必须定量报告以下三项审计结果，严禁只画好看的密度热力图：

1. 经验收敛阶（EOC / Mesh Refinement Table）：在逐级加密的空间-时间网格（如 $N_x \in \{32, 64, 128, 256\}$）下，报告值函数误差 $\|V_h - V_{\text{ref}}\|_{L^2/L^\infty}$、密度误差 $\|m_h - m_{\text{ref}}\|_{L^1/L^2}$ 及实测收敛阶，并与解析解或极细网格参考解对拍。
2. 质量守恒误差（Mass Conservation Audit）：给出全时域最大总质量漂移
   $$e_{\text{mass}} = \max_{0 \le n \le N_t} \left| h^d \sum_{i} M_i^n - 1 \right|,$$
   最好给出其随时间演化曲线或表格数值（结构保持隐式格式应达机器精度 $10^{-14}$ 到 $10^{-12}$ 量级；神经/PINN 求解器须诚实报告积分守恒误差）。
3. 密度非负性审计（Density Nonnegativity Audit）：明确报告全域全时域最小密度值 $\min_{i,n} M_i^n$（或负值违例幅度 $\max(0, -\min M_i^n)$），证实单调格式严格无负概率振荡，并与非单调中心差分反例对照（可选，极有说服力）。

## 三、参数表、超参表与参数扫描

1. 物理与离散参数成表：将域边界、时域 $T$、扩散系数 $\nu$、拥挤权重、初值分布 $m_0$、网格步长 $(h, \Delta t)$、外层不动点/Newton 容差汇总成三线表。
2. 参数敏感性扫描成组：按核心物理参数做结构化对比扫描——典型扫描轴包括扩散强度 $\nu$（观察从确定性激波/聚集向光滑扩散的过渡）、拥挤耦合强度（验证单调性对群体分散的影响）及主体数量 $N$（验证有限主体粒子系统向连续平均场极限的收敛误差 $O(N^{-1/2})$）。
3. 学习型或大规模集群 MFG 超参清单（对标《Swarm Formation Flight》§4）：必须给齐代价权重（如 $c_1=0.5, c_2=5$）、几何/编队系数（如 $l_1=5, l_2=10, l_3=5$）、网络拓扑（如三隐层每层 100 单元、ResNet 与 skip connection 权重）、优化器、批次、学习率与总步数/算力。
4. 学习型 MFG 须同步报告 exploitability 衰减曲线、多种子均值±标准差及与传统优化/多智能体基线的对比。

## 四、图型配额与读数规范

1. 推荐核心图型：
   - 群体密度 $m(x,t)$ 关键时刻快照或时空演化图；
   - 值函数 $V(x,t)$ 与最优速度场/反馈律 $u^*(x,t)$ 矢量图；
   - 守恒审计图（总质量漂移、$\min m$、HJB-FPK 耦合不动点残差随迭代衰减的对数曲线）；
   - 参数扫描对比图或集群轨迹避碰对比图。
2. 每张图、每张表后必须配 1 到 2 段“读数 + 物理/数值机理”文字解释，严禁“只贴图不解读”，严禁把满足稳定性条件写成“调参成功”。
