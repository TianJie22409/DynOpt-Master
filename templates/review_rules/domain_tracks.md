# Step 0 范式定尺与 DynOpt-Master 学科专项审查细则（L3）

## 1. Step 0：范式先定尺（Paradigm Calibration）
审稿前先按研究方法定尺，绝不拿错尺子审稿：
- **纯理论证明型**（脉冲/QVI、微分博弈存在唯一性、BSDE/SHJB、Lyapunov/LMI 稳定性、学习理论）："实验"即"证明"，重点审计假设完备性、定理证明链闭环与边界情形；**严禁因缺少大规模实验表而称证据单薄**。
- **计算控制与 SciML 实证型**（轨迹优化、MPC、RL/MARL、PINN/FNO/DeepONet/PIOL、航天制导控制仿真）：重点审计动力学保真度、基线覆盖与公平性、消融归因（`R02`）、统计波动/鲁棒性（`E05`）与计算耗时权衡。
- **理论 + 数值混合型**：双轨并审，额外检查仿真算例是否真正满足并检验了正文所证定理的全部假设与边界条件。
- **综述型（Survey / Review）**：重点审计分类体系正交性、领域里程碑与近 3 年文献覆盖度、横向对比深度与开放问题洞察，不套用单篇论文的基线/消融规则。

## 2. 刊会契合度（Venue Fit）
检查稿件的贡献类型与目标期刊/会议 Scope 是否匹配：
- 例如纯工程调参投纯数学控制刊（SIAM SICON / IEEE TAC 理论栏），或纯粘性解理论无算法实作投偏向应用的顶会，均属实质性风险；
- 一旦发现明显错位，作为正式 Finding 指出并推荐 2–3 个更契合的目标刊会。

## 3. 维度 1：通用数学严密性审计清单
1. **隐含假设排查**：证明中用到但 Theorem/Assumption 未声明的前提——紧性、Lipschitz 连续性、全局/局部有界性、可测性、控制收敛/Fubini（极限与期望/积分交换）、Slater/MFCQ 约束规范、矩阵正定/满秩可逆。
2. **定理链闭合性**：`Assumption → Lemma → Proposition → Theorem → Corollary` 引用编号严格闭合；无循环论证；无"空洞定理"（能至少举出一个非平凡系统同时满足全部假设）。
3. **不等式与符号卫生**：取负号、取 $\inf/\sup$、Grönwall/Itô/Cauchy–Schwarz 放缩方向无翻转；常数对维数 $d$ 或时域 $T$ 是否隐式指数爆炸；量纲与矩阵维度全程自洽。
4. **边界与奇异情形**：初边值条件、终端横截条件、奇异弧、切换面与状态约束边界点均须处理。

## 4. DynOpt-Master 领域专项核查（联动 `load_math_convention_section` + SymPy）
- **连续最优控制 / PMP**：全局极小化或极大化符号全文统一；Hamiltonian $H = L + \lambda^\top f$、协态方程 $\dot{\lambda} = -\nabla_x H$ 符号、控制平稳条件 $\nabla_u H = 0$（或有界控制极小化）与终端横截条件严格无误。
- **脉冲 / 冲量控制与 QVI**：清晰区分跳变前后左右极限 $x(t_k^-)$ 与 $x(t_k^+)$；干预算子 $\mathcal{M}V$ 的极小/极大方向与代价符号一致；给出 Zeno 现象排除条件或最小脉冲间隔证明。
- **微分博弈（零和 / 非零和）**：严格区分开环（open-loop）、闭环状态反馈（feedback）与非预期策略（non-anticipative）；零和博弈验证 Isaacs 鞍点条件 $\min_u \max_d H = \max_d \min_u H$；非零和博弈核对耦合 Riccati / Nash 均衡解概念。
- **PDE 边界控制与随机控制**：分部积分所得伴随 PDE 与边界项正负号完整消元；随机 HJB 固有保留 Itô 二阶扩散项 $+\frac{1}{2}\operatorname{Tr}(\sigma\sigma^\top \nabla^2 V)$ 且系数 $1/2$ 与正负号无误；FBSDE 适定性条件齐全。
- **平均场博弈（MFG / MFC）**：逆向 HJB 扩散项 $+\frac{\nu^2}{2}\Delta V$ 与前向 FPK 扩散项 $-\frac{\nu^2}{2}\Delta m$ 必须异号；检查测度非负、总质量 $\int m\,dx = 1$ 守恒以及 Lasry–Lions 单调性/压缩映射唯一性条件。
- **航天动力学与制导控制**：检查坐标系（ECI / LVLH / 本体）变换、CW/TH 线性化适用轨道偏心率与相对距离范围、四元数单位模长约束与退绕（unwinding）处理、推力饱和与燃料预算物理一致性。
- **RL / MARL 与 PINN / 神经算子**：
  - 控制/RL 策略须回代至真实非线性动力学检验约束满足率与执行器饱和；
  - PINN / FNO / DeepONet / PIOL 须核查跨分辨率或分布外（OOD）泛化误差，并与传统数值求解器对比精度-墙钟耗时（Wall-clock / FLOPs）权衡。

## 5. 确定性验算动作
- 关键 Hamiltonian、伴随方程、Riccati、Itô SHJB、HJB-FPK 优先调用 `verify_symbolic_equations` 或 `derive_optimal_control_system` 符号核验；
- 对可疑定理条件、LMI 矩阵正定性、特征值或临界不等式，调用 `run_python_analysis` 编写短脚本执行数值复核或构造低维边界反例。
