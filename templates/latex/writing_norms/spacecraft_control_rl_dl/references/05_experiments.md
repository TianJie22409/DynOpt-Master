# 数值实验与结果分析细则（spacecraft_control_rl_dl）

## 八、实验部分

总体版式：必须设计**双层次算例**——学术/解析基准求可比性与精度锚定，工程尺度任务求可信度与实用价值。库内三种成熟模板：
1. 求解器对比型（Ren 2025）：与 GA/PSO 比计算速度，与 PPO/SAC/DDPG 比训练效率与燃料消耗，且全部基线共享 Lambert 终端辅助保证公平（§4.3 P.12 原句 “These algorithms all utilized the Lambert algorithm as an aid, ensuring the fairness of the experiments.”）。
2. 双任务递进型（Xu 2024）：5.1 单目标多脉冲交会基准 + 5.2 多目标星座重构工程任务，两节各自给参数与结果（P.6 到 P.10）。
3. 学术基准 + 工程高保真型（[AW-EL-PINNs] Example 5 用 Heydari 交会基准横向对比 PINN 变体；[1.pdf](data/papers/1.pdf) 在多轨道构型评估并追加高保真摄动与地影推力中断复评）。

实验设置小节（4.1）逐项交代清单（缺一不可）：
1. 初始与目标轨道条件（固定标称向量或随机采样分布；证据：Ren 2025 §4.1 给六根数采样分布含 $a\sim\mathcal{N}(12500\ \mathrm{km},1000\ \mathrm{km})$、$\Delta t\sim\mathcal{N}(5\ \mathrm{h},1\ \mathrm{h})$；Xu 2024 §5.1 写 “the true anomaly of the initial orbit is randomized, while the other orbital elements are set to be fixed values”）；
2. 任务时域 $T$、时间步长 $\Delta t$、决策网格/最大脉冲数 $N$、推力或脉冲幅值上限、终端容差门槛（位置误差 $\le \epsilon_r$、速度误差 $\le \epsilon_v$）；
3. 奖励权重与物理参数表；
4. 全部对比基线的精确定义、来源文献与逐项差异；
5. 软硬件平台清单（CPU/GPU/内存/Python/PyTorch 或 JAX/积分器版本）。

关键标量与超参表（硬要求）：
- 正文用 1 小段提炼 3 到 8 个最关键物理/训练标量，**其余全部收拢进一张规范的三线超参表（Hyperparameter Table）**，严禁把十几个超参散碎塞在正文句子里。
- 证据：Xu 2024 §5.1.1 “the hyper-parameters chosen for the RL experiments in this paper are listed in Table 2”（P.6）；《CHPO》Table 2 给出完整字段（number of neurons / activation / number of networks / learning rate / optimizer / batch size / discount factor / clip ratio，P.28）；《DISTRIBUTIONS AS ACTIONS》Tables 4 到 13 分别给 DQN/PPO/PATD3/HHQN/PDQN 全套超参（P.28 到 P.32）。
- 超参表强制字段：`Hidden layers & width`、`Activation`、`Optimizer`、`Learning rate (actor/critic)`、`Batch size`、`Discount factor gamma`、`Target update tau`、`Replay buffer size`、`Gradient steps / UTD`、`Exploration noise / entropy`、`Training episodes / steps`、`Random seeds`。

基线公平性声明（必须落在 4.1 末段）：
- 显式声明所有方法共享同一仿真环境、同一初始分布、同一物理约束、同一目标代价口径、同一训练交互预算与同一辅助求解器（若某基线采用不同形式如回报 vs 代价或固定步长，须说明换算对齐方式）。
- 证据：Ren 2025 §4.3 的 Lambert 公平性声明（P.12）；《Learning When to Act》Appendix C 声明超参 “identical across all environments”（P.15）。

指标体系与统计口径：
- 必须给出明确的**成功判据数值门槛**并说明物理量级（如相对位置误差 $< 10\ \mathrm{m}$ 且相对速度 $< 0.05\ \mathrm{m/s}$）；
- 多指标并列报告，不藏拙：终端位置/速度误差、总燃料或总 $\Delta v$、相对最优解偏差、脉冲/机动次数、折扣代价、任务成功率、约束违约率；
- 统计口径必须写明 `Mean ± Std` 或 `Median [Q25, Q75]`（重尾分布优先用中位数加四分位距）并标明测试样本量 $N_{\text{test}}$ 与训练随机种子数（证据：Ren 2025 §4.3 用归一化比值消除初值随机差异，P.12；《Learning When to Act》给 “Mean ± Std” 与样本数，P.15 附近）。

结果解读段落“三步法”（每张表或每张图后必须配 1 到 2 段，严禁只摆数字）：
1. 精准读数：报出本文与核心基线的对比数字、统计分散度与改进倍数；
2. 图上特征定位：明确指出对应子图编号及图上肉眼可辨的结构特征（如收敛前期的探索波动、进入容许域后的二阶段切换拐点、脉冲集中在近地点/远地点的物理规律、长尾失败案例的分布区）；
3. 机理归因：回扣第 3 节具体模块解释“为什么会出现该特征”（证据：Ren 2025 §4.3 逐条曲线做机制解读并给单轮训练时间 SAC 38.476 s vs PPO 1.146 s vs DDPG 1.205 s vs CPRL 0.187 s，P.12；Wu 2026 在给 67 倍吞吐后紧接指出瓶颈来源是 CPU 串行 ODE 求解，P.6）。

必须包含的附加评估（按任务至少落实 2 项，其中第 5 项必给）：
1. 分布外（OOD）或未见初始轨道构型泛化评估（Ren 2025 “scenarios not encountered during training”，§5 P.18；Wu 2026 多轨道构型评估）；
2. 扰动与不确定度鲁棒性评估（目标非合作机动脉冲、初始导航误差、摄动二体模型 Monte Carlo；证据：Ren 2025 Abstract 与 P.5；《A hybrid model for robust impulsive control ...》Abstract P.1）；
3. 高保真动力学与工程约束复评（如全阶重力场、地影导致电推进推力中断、最小脉冲冲量死区；证据：Wu 2026）；
4. 消融实验与优化求解器热启动衔接（验证去掉每个核心模块后的退化幅度，以及把 RL 策略轨迹作为 NLP/直接法初值后的收敛率与速度提升；证据：Wu 2026 摘要末段；Xu 2024 把 actor 输出作 NLP 初值，Front Matter 与 §3.2）；
5. 计算成本与推理耗时表（必给）：必须落到**绝对时间数字（ms 或 s）+ 精确硬件配置**，同时区分“离线训练耗时”与“在线单次推理耗时”。证据：Wu 2026 Table 13 给推理时间（本文 32.77 s、直接法 510.30 s、混合法 1087.50 s，P.22）；Xu 2024 给硬件清单（Core i7-12700 2.1 GHz、RTX 3070、Python 3.8，P.6）。

标准图表排布顺序：
1. 方法总框架图（方法章）→
2. 训练收敛曲线（纵轴按需取对数，含代价/回报、成功率与阴影误差带）→
3. 典型轨迹时程图（位置与速度分量随时间变化，标注物理单位）→
4. 轨道几何与脉冲位置图（初始轨道、目标轨道、转移轨迹、脉冲矢量箭头）→
5. 多基线统计箱线图/对比柱状图（含燃料、精度、成功率）→
6. 机理剖析图（如触发信号/脉冲间隔与实际推力幅值同时间轴对照、或 OOD/扰动热力图）。
证据：Ren 2025 Fig. 8-10（p.12）；Xu 2024 Fig. 4、Fig. 12（P.6、P.11）；Wu 2026 Fig. 1。

配额：每类算例 1 个设置小节 + 1 个结果小节、1 到 2 张指标表、3 到 6 张图、每表或每图后 1 到 2 段三步法解读、1 张超参表、1 张耗时表。
