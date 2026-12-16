# 解析算例与数值仿真验证细则（theory_proof_and_simulation）

## 六、解析算例与数值仿真验证

节名与位置：置于定理章之后、结论章之前；纯理论加解析算例用 `Solvable Example`，数值仿真型用 `Numerical Examples` 或 `Simulation Results`。理论章与验证章之间必须先写一段**验证目标过渡段**。

### 1. 解析可解算例写法（子型 B）
1. 选定低维解析可算模型（如 1D 缩放布朗运动、线性运行收益、固定加比例脉冲成本），给全解析参数；
2. 写出该算例对应的特化 QVI 与自由边界条件（值匹配 + 光滑粘贴条件）；
3. 求解出显式候选值函数 $v_1, v_2$ 与干预阈值，**逐条核对验证定理的所有条件**（正则性、连续性、边界验证不等式、策略可容许性），闭环确证候选解即为均衡/最优解。

### 2. 数值仿真验证写法（子型 C，10 条细则）
1. 开头验证目标与算例分工段（标准三例式）：首段清晰列出全部算例各自承担的验证任务——
   - 算例 1：与既有理论工作/条件做量化对比；
   - 算例 2：对本文核心定理（如稳定性、干预区结构、值函数形态或收敛性）做直接数值示例；
   - 算例 3：在真实或经典应用物理模型上验证工程有效性。
   - 证据：《Stabilization of Positive Systems With Time Delay via the Takagi-Sugeno Fuzzy Impulsive Control》§V P.7 三例分工原句。
2. 仿真平台与参数小节：交代软件与求解器（MATLAB / Simscape / Python 版本 / LMI 工具箱 / PSO 工具箱）、硬件配置（CPU 型号、主频、内存、GPU、OS）、时间步长、总时长与收敛容差。
   - 证据：《Physics-Based Online Adaptive Koopman ...》§V.A；《Infinite-Horizon Optimal Control of Switched Boolean Control Networks ...》§VIII（Python 3.7、3.4 GHz Core i7-3770、16 GB RAM、Windows 10）。
3. 参数集中成表：全部基准参数汇入一张三线参数表（如 Table II），正文与图题统一用 `the parameters in Table II` 指代；若变动参数做敏感性对比，另起独立小段显式注明变化量（如 “with $w_2 = 3$” 或 “so that $w_1 = w_2 = 0$”，证据：《Feedback Nash Equilibria in Differential Games With Impulse Control》§V P.12）。
4. 固定四类图型 + 强制结构读数句：
   - 图型一：值函数曲线/曲面（随初值 $x$ 或时间 $t$）；
   - 图型二：干预区（intervention region）边界演化（如 $\ell_1(t), \ell_2(t)$ 与目标重置点 $\alpha(t), \beta(t)$）；
   - 图型三：闭环状态轨迹与脉冲触发时刻/跳变量；
   - 图型四：残差、Lyapunov 衰减或算法收敛误差曲线。
   - **每张图必须配结构特征读数句**，而非仅写“如图所示效果良好”：例如指明值函数在 $(\ell_1(0), \ell_2(0))$ 内部呈二次形态、外部呈线性形态，以及当状态偏离平衡路径越过 $\ell_1(t)$ 或 $\ell_2(t)$ 时玩家如何瞬间重置至 $\alpha(t)$ 或 $\beta(t)$ 体现强时间一致性（证据：《Feedback Nash Equilibria ...》§V）。
5. 参数敏感性扫描（理论型标配）：改变代价权重、脉冲间隔上界、衰减系数或初值分布，至少做 1 到 2 组参数扫描，每组配图并写清一条结构变化机理。
6. 与既有理论条件的量化对比表（理论型独有核心表格）：将本文定理条件的松紧度、最大容许脉冲间隔 $\bar{T}$、可行域大小或时间复杂度与前人文献逐列对比。
   - 证据：《Stabilization of Positive Systems ...》Table I（$\mu$ 从 $0.05$ 步进 $0.05$ 扫到 $1$，对比 [31][35][36] 与本文的 $\max\{\bar{T}\} = 0.92$）；《Infinite-Horizon Optimal Control of Switched BCNs》§VI Table I 对比 $O(zKMN^2)$ 与前人方法及是否覆盖全初态。
7. 精度验证先给误差公式再给数：明确定义最大绝对误差与相对 $L_2$ 误差公式，再报状态与控制各自量级（证据：《AW-EL-PINNs》状态 $5.22\times 10^{-4}$ / $3.10\times 10^{-4}$、控制 $1.24\times 10^{-4}$ / $2.36\times 10^{-4}$）。
8. 多任务分节清晰不混写：不同控制目标（如 Task 1 Minimum-Energy vs Task 2）或不同验证环节（如终端猜测表 vs 与 Method 1/2 消融）分别单列小节与表格（证据：《Finite-Horizon Optimal Control of BCNs》§VIII；《Impulsive thrust strategy ...》§5.1 Table 5-6）。
9. 算法型理论论文的分层消融与基线来源声明：逐层对比 Method 1 / Method 2 / 本文完整方法，标明基线实现来源与工具箱。
10. 复杂度上界与实测耗时并列：既报理论复杂度阶 $O(\cdot)$，又报具体规模（如 $N=512, M=16$）下的实测运行时间，绝不只报“faster”。
11. 诚实覆盖边界声明：若数值算例仅验证了特定维数、初值域或参数区间，必须在结果段末明写覆盖边界与未验证范围，禁止以一句“verified the validity of our theoretical results”笼统带过。
