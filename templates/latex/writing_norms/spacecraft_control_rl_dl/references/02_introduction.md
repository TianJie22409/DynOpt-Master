# 引言写作细则（spacecraft_control_rl_dl）

## 四、引言

五段式，段序不可改，建议总篇幅控制在双栏 1.2 到 1.8 页（单栏 2 到 3 页）：

1. 第 1 段（工程背景段，约占引言 15%）：用具体物理量或工程约束锚定，不用宏大空话锚定。
   - 锚定要素示例：轨道高度（如 LEO 约 500 km / GEO / NRHO）、推进特性（电推进推力加速度 $10^{-4}$ 到 $10^{-3}\ \mathrm{m/s^2}$，或化学推进单次脉冲上限 $I_{\max}=50\text{--}100\ \mathrm{m/s}$）、机载算力与实时性约束、“低推力交会必须在长弧上连续或近连续工作”（[1.pdf](data/papers/1.pdf) P.2）。
2. 第 2 段（方法族综述一：经典最优控制与数值优化，约占 25%）：按间接法（PMP/TPBVP/Primer vector）、直接法与配点法（Hermite-Simpson/伪谱法/NLP）、序列凸优化（SCP/SOCP）与启发式搜索（GA/PSO）归类，**逐类指认机理短板**：
   - 间接法：收敛域窄、对协态初值极度敏感、切换结构难以预先猜测；
   - 直接法/NLP：高维离散变量导致在线求解慢、易陷局部极小、难以满足机载实时制导；
   - SCP：非凸动力学与控制约束线性化截断误差可能导致人工不可行或凸化振荡；
   - 演化算法：逐条轨迹独立寻优，面对大规模星座重构或多初值工况耗时不可接受。
3. 第 3 段（方法族综述二：数据驱动与学习制导法，约占 25%）：按监督学习/行为克隆、标准连续/离散 DRL（PPO/SAC/DDPG/DQN）、混合/参数化动作空间 RL（P-DQN/MP-DQN/PAMDP）与物理信息学习（PINN/PIOL）归类，**逐类指认短板**：
   - 监督学习：依赖大规模离线最优样本库、分布外初值或摄动下急剧退化；
   - 标准 DRL：长时域稀疏回报下的时间信用分配困难、脉冲时刻固定或步长离散化带来的次优性、仿真吞吐受限；
   - 混合/参数化动作 RL：离散触发与连续幅值价值网络双头耦合误差、硬物理约束仅靠软惩罚难以严格保证。
4. 第 4 段（Gap 段，约占 10%）：必须能用一句话复述，直指本文方法解决的那个精确卡点，绝不写成“相关研究还不够充分”。
   - 库内参照：Ren 2025 的 gap 是“长时域稀疏回报下的时间信用分配与变间隔脉冲联合决策”；Wu 2026 是“多圈相位非单调、长周期信用分配与 CPU 串行仿真吞吐瓶颈”；Xu 2024 是“演化算法逐条轨迹优化导致星座级多目标重构耗时过长”。
5. 第 5 段（方法概述 + 贡献列表 + 组织段，约占 25%）：先用 2 到 3 句概述总体技术路线，再给贡献列表，末段必接标准组织段 `The remainder of this paper is organized as follows. Section 2 formulates ... Section 3 presents ... Section 4 reports ... Finally, Section 5 concludes the paper ...`。

贡献列表两种合法写法（二选一，不可混用）：
1. 编号条目 `(i)(ii)(iii)` 或 `(1)(2)(3)`（推荐 3 条，至多 4 条）：每条固定三段信息——**“提出了什么具体机制 + 克服了哪类既有短板（隐含在对比动词中）+ 在文中哪一节展开”**。证据：《Impulsive thrust strategy for orbital pursuit-evasion games based on impulse-like constraint》用 `(1)(2)` 两条并明确写 “so that the optimal continuous thrust strategy can guide the impulsive thrust strategy” 与 “propose a combined shooting and DL method”（§1, P.2）；《Modeling and study of defense outsourcing ...》用 “Formulation and modeling of the SID problem.” 开头的条目式。
2. 方法分节式：将贡献融入两步/三步方法概述段落中（Xu 2024 §1 用单目标轨迹优化 + 多目标任务规划两步式，Front Matter 与 P.1）。

高分配套：谱系定位表（Table 1）。证据：[8.pdf](data/papers/8.pdf) P.2 用 Table 1 把本文放进 MPSP 与 QS-MPSP 谱系，按引言评价标准逐列对照。航天 RL 论文推荐列头：
`| Study | Orbital Dynamics | Action/Timing Formulation | Constraint Enforcement | Online/Inference Mode | OOD / Perturbation Eval |`
通过勾选/简词一眼展示本文在“固定时刻 vs 连续时刻 / 软惩罚 vs 硬映射 / 离线 vs 机载实时”谱系中的唯一位置。

组织段必写。证据：[8.pdf](data/papers/8.pdf) P.2 用完整段落给 “Section 2 presents ..., Section 3 presents ..., Section 4 presents ..., The paper concludes with Section 5 summarising the results ... and discusses potential ideas about further improving the methodology”。

定量程度与引文密度：引言以定性机理为主；Gap 中的短板可给量级（维数、仿真吞吐、分钟级 vs 毫秒级耗时），**不在引言提前承诺具体百分比结果**。单段引文密度 5 到 10 条（综述型如 Tipaldi 可达 15 条以上）；严禁引用未核验的文献。
