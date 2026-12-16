# 局限、结论、声明与排版细则（differential_and_mean_field_games）

## 一、模型局限专段（必写，不可回避）

微分博弈与平均场博弈论文往往依赖理想化数学前提（如无限同质主体、可分哈密顿量、Lasry-Lions 单调性、无公共噪声等），审稿人极易在此追问。必须在结论前单独设一段（或在讨论节中显式设 `Limitations` 小节）坦诚交代边界，对标库内《A stochastic differential game approach toward animal migration》明写 `"Limitations of the model are also discussed in this paper"` 的坦诚体例。

建议按具体物理与数学假设逐项收束（选与本文真实相关的 2 到 4 条）：
1. 同质性与无穷主体极限假设：未考虑有限个体噪声涨落（finite-$N$ fluctuations）或群体内显著异质能力差异；
2. 单调性与耦合形式限制：现有唯一性依赖 Lasry-Lions 拥挤厌恶单调条件，在强聚集/协同吸引（non-monotone / flocking attraction）情形下可能出现多均衡分岔；
3. 维度与网格瓶颈（针对网格法）或守恒软约束误差（针对神经/RL 法）：经典有限差分在 $d > 3$ 时面临维数灾难，而神经求解器无法像伴随隐式格式那样达到机器精度质量守恒；
4. 信息结构与完全观测假设：假设代表个体能够精确观测全局分布流 $m(\cdot, t)$，忽略了局部感知延迟或通信丢包。

## 二、三段式结论写法

1. 第 1 段（问题与系统收束）：重述所研究的博弈均衡概念（明确点出 Nash / 鞍点 / 反馈均衡 / $\epsilon$-MFNE）及耦合 HJB-FPK 系统构造。
2. 第 2 段（理论与数值主结论逐条复述）：与引言贡献条目 1:1 对应，分别复述存在唯一性与单调性条件、结构保持格式的四性质收敛与无步长限制特征、以及守恒/非负定量审计或有限样本复杂度结果；严禁新增正文未证命题或新数值表。
3. 第 3 段（具体 Future Work，2 到 4 条）：明确指向以下具体模型扩张或理论技术障碍，拒绝空泛套话：
   - 扩张至多类异质玩家（multi-population MFG）与主从（major-minor player）微分博弈；
   - 放宽 Lasry-Lions 单调性假设，研究非单调聚集耦合下的多均衡选择与主方程（Master Equation）分析；
   - 引入公共噪声（common noise）、非马尔可夫记忆效应或部分可观测群体状态估计；
   - 融入脉冲干预、随机跳过程（Lévy jumps）或马尔可夫模态切换（regime-switching）系统。

## 三、投稿声明与排版细节

1. 期刊声明：按目标出版社补齐 Acknowledgements、Funding、CRediT Author Contributions、Competing Interests / Declarations、Data and Code Availability。
2. 会议版补充（若投 NeurIPS / ICML MFG-RL 方向）：单列 Limitations，并在附录中给出完整算力说明、超参表与按所证定理命名的证明节。
3. 数学与图表排版：耦合方程组使用 `align` 或 `cases` 对齐时间导数与边值条件；所有误差表与参数表采用 `booktabs` 三线表且禁竖线；收敛阶与守恒误差统一使用科学计数法（如 `1.42e-14` 或 `$1.42\times 10^{-14}$`）并保持有效数字位数一致。
