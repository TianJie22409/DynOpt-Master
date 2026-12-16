# 数值算例、初值敏感性、消融与公平计时细则（numerical_optimal_control_trajectory）

本章是第四类论文决定录用的核心战场，必须严格落实“四步分步验证 + 初值敏感性表 + 带误差棒消融 + 公平计时与参考解声明 + 复杂度双份并列”五大刚性模块。

## 一、四步分步验证架构（每步对应一个核心主张）

在实验章开头直接用一段话交代验证路线图，将全部算例拆成逻辑递增的四步（对标 Koenig & D'Amico `"The proposed algorithm is validated in four steps"`）：
1. Step 1（实现正确性与解析/标准基准核验）：在已知解析解或标准低维基准上核验最优性误差与约束残差。
2. Step 2（挑战性/强非线性/复杂约束算例）：测试高维、强非凸、时变代价、紧边界或密集障碍物等极端场景下的鲁棒收敛能力。
3. Step 3（与主流既有求解器的横向对比）：在同一问题设定与同等精度容差下，与直接法（如 IPOPT / SNOPT / GPOPS）、SCP 或既有专有算法比拼目标值、约束违例与迭代次数。
4. Step 4（实时性、规模扩展性与机载可行性验证）：测试计算时间随离散时域 $H$、状态维度或脉冲/智能体规模的缩放曲线，确认满足闭环实时频率约束。

## 二、初值敏感性独立三线表（必给，直接粉碎“挑初值”质疑）

对于任何依赖迭代或热启动的数值优化算法，必须单列一张“初值敏感性测试表”，通过系统扰动初始猜测观察收敛迭代数与最优解一致性：
- 库内直接范例：[2.pdf](data/papers/2.pdf) 的 Table 1 标题即为 `"Effect of the initial guess X_0 on the converged AOG-VIT solution"`，列项包括：初始化参数（如 $\Delta t$ 比例或随机扰动幅度）、SQP/主算法迭代次数、收敛最优燃料 $\Delta V^\star$、最优时间 $T^\star$（示例：两组不同初始化分别 62 次与 59 次迭代收敛到同一最优解）。
- 建议补充成功收敛率（如 100 组随机初值下的收敛比例）及最坏情况迭代数。

## 三、逐模块带误差棒的消融实验（必给）

算法包含多模块（如并行加速、前向精化、先验估计、拓扑剪枝、信任域自适应）时，必须逐一剥离单个模块做消融并画出带误差棒的对比曲线：
- 库内直接范例：DiLQR §5.3 的 ablation 分别去掉并行化（without parallelization）、去掉前向算法（without forward algorithm），绘制 `"Computation Time (s) vs. Horizon"` 曲线，并在图注中严格注明统计口径：`"Error bars measure standard error across 5 samples."`

## 四、公平计时对比与省略基线的正当声明（必给）

严禁只报“比基线快 10 倍”却隐藏硬件差异、参考解网格或省略原因。计时小节必须一次性写清四件事（对标 BI-LEVEL PINN 附录 G.2 标杆体例）：
1. 随机种子与统计口径：`"We run all experiments with 5 random seeds (or 50 repeated trials) and report the mean and standard deviation."`
2. 精确硬件与软件环境：逐一写明本文算法与参考求解器各自运行的硬件与软件平台（例如：神经/GPU 算法在单张 RTX 2080 Ti 上运行，参考 FEM/NLP 在 8 线程 Intel i5-11300H CPU 上运行；或参照有限时域布尔网络篇写清 Python 3.7、Core i7-3770、16 GB RAM、Windows 10 及网络规模 $N=512, M=16$）。
3. 参考解精度与网格公平性：写明参考求解器的网格规模、停止容差 $\epsilon_{\text{tol}}$ 与线性求解器内核（如 MUMPS / MA57），确保没有通过把对手设成过高精度或过粗网格制造虚假优势。
4. 省略某基线的透明声明：若某个相关方法因机制不兼容而未列入计时表，必须坦诚写明原因（例如：`"We omit PI-DeepONet from the online timing comparison because it relies on an offline pre-trained operator network whose training overhead is not directly comparable."`）。

## 五、理论复杂度与实测耗时双份并列

将第 4 节推导的理论阶 $O(\cdot)$ 与第 5 节实测 wall-clock time / 迭代次数放进同一张对比表（或紧邻两表），用实测曲线斜率验证理论缩放阶，避免“理论复杂度好看但常数项巨大”或“实测快但无理论解释”的割裂。每表每图后附 1 到 2 段“读数 + 数值机理”解读。
