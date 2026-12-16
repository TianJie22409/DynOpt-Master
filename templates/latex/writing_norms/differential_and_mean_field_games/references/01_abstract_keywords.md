# 摘要、关键词与 MSC 细则（differential_and_mean_field_games）

## 一、四句式摘要结构与硬性指标

第三类论文的摘要必须把“个体决策—群体耦合—均衡性质—数值/样本验证”四层信息压缩为单段 4 到 6 句、180 到 250 词（硬区间 150 到 280 词）的紧凑叙述：

1. 第 1 句（代表个体 + 耦合机制 + 噪声/扩散）：交代多主体或连续群体问题背景、个体控制与群体分布的耦合方式（如拥挤成本、交互势或对抗收益）以及是否含随机扩散噪声。
2. 第 2 句（系统构建与核心条件）：点明本文建立或分析的耦合系统（如后向 HJB 与前向 FPK 耦合 PDE、HJBI-QVI 或离散时空平均场博弈）以及关键结构条件（如 Lasry-Lions 单调性、正则性或隐式伴随离散格式）。
3. 第 3 句（理论结论类型）：明确给出所证结论的类型，例如 Nash/鞍点均衡的存在唯一性、质量守恒与密度非负性、半拉格朗日/有限差分格式的粘性解/经典解收敛性，或学习型 MFG 的 exploitability 界与有限样本复杂度。
4. 第 4 句（数值审计对象或大规模验证锚点）：若有数值章节，用 1 句话点出定量审计对象（如质量守恒误差、密度非负性、经验收敛阶或大规模集群避碰控制效果与基线对比）。

库内标杆范例：《Coupled HJB FPK Systems and Monotonicity in Mean-Field Games》摘要不堆砌符号，直接一次性点出三件核心内容：质量守恒（mass conservation）、密度非负（density nonnegativity）、以及 Lasry-Lions 单调性保证 Nash 均衡唯一性。

## 二、硬性红线（与确定性审计对齐）

1. 零展示公式与零未定义符号：摘要中不得出现 `$...$`、`\[...\]`、`equation` 环境或未定义的变量名（如直接裸写 $m_0$、$\nu$、$u^*(x,t)$）；所有概念使用规范学术英语表述（如 "backward Hamilton-Jacobi-Bellman and forward Fokker-Planck-Kolmogorov equations"、"Lasry-Lions monotonicity condition"）。
2. 零文献引用：严禁在摘要中出现 `\cite{...}`。
3. 必须明确均衡概念：绝不笼统写 "the solution of the game"，必须精确指明是 Nash equilibrium、feedback Nash equilibrium、open-loop equilibrium、saddle-point equilibrium 还是 $\epsilon$-mean-field Nash equilibrium。
4. 锚点要求：纯理论/分析型以明确解概念与核心性质（唯一性 + 质量守恒 + 密度非负）为定性锚点；含大规模仿真或有限样本复杂度时补充 1 个经核验的量级锚点（如收敛阶或样本复杂度阶）。

## 三、关键词与 MSC 2020 分类号

1. Keywords：给出 5 到 7 个精准检索词，覆盖“博弈类别 + 耦合系统 + 核心性质/数值方法 + 应用场景”，例如：`Mean-field games; Coupled HJB-FPK system; Lasry-Lions monotonicity; Mass conservation; Structure-preserving finite difference; Feedback Nash equilibrium`。
2. 数学/控制类期刊（SIAM SICON、AMO、Springer Nature、Automatica）同步补充 MSC 2020 分类号，常用集合：`91A16`（Mean field games）、`49N80`（Mean field games and control）、`49N70`（Differential games）、`35Q89`（PDEs in connection with mean field games）、`65M06`（Finite difference methods for PDEs）。
