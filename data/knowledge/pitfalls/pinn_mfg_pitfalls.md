# SciML / PINN / MFG 数值求解高频排障经验卡

## 1. PINN 求解 HJB 方程发生零值塌缩（E4_SCIML_COLLAPSE）

### 故障现象
训练 HJB PINN 时，PDE 残差迅速降到 $10^{-5}$ 以下，但网络输出的价值函数 $V_\theta(x, t)$ 在整个区域塌缩为常数 0，
导致闭环控制律 $u^* = -\frac{1}{2r} B^\top \nabla_x V_\theta \equiv 0$，闭环轨迹完全发散。

### 根因与标准修复策略
1. **硬边界 Ansatz 构造**：放弃软罚项终端条件，改用精确满足终端边界的参数化形式：

$$
V_\theta(x, t) = \Phi(x) + (T - t)\,N_\theta(x, t)
$$

2. **因果时间加权（Causal Weighting）**：在有限时域逆向传播问题中，靠近终端 $t \to T$ 的残差必须先收敛，
   再逐步把权重传递到 $t \to 0$，防止早期时间片误差污染全局解。
3. **自适应残差重采样（RAD）**：每隔若干 epoch 在高残差区域加密配点。

## 2. MFG 耦合 HJB–FPK 出现负密度与交替震荡（E5_GAME_EQUILIBRIUM）

### 故障现象
直接用无约束 MLP 逼近群体密度 $m_\theta(x, t)$ 并做全步长不动点迭代时，容易出现 $m_\theta(x, t) < 0$、
总质量 $\int_\Omega m_\theta(x, t)\,dx$ 偏离 1 超过 10%，且 HJB 与 FPK 来回拉锯震荡不收敛。

### 根因与标准修复策略
1. **结构保正与质量守恒层**：对密度网络输出施加 Softplus（确保 $m > 0$）并在每个时间切片做数值积分归一化，
   从网络架构上硬性锁定 $\int_\Omega m(x, t)\,dx \equiv 1$。
2. **阻尼 Fictitious Play 迭代**：采用递减阻尼步长 $\alpha_k = \frac{1}{k + 1}$ 更新平均场密度：

$$
m^{(k+1)} = (1 - \alpha_k)\,m^{(k)} + \alpha_k\,\tilde{m}^{(k)}
$$

## 3. 随机 HJB 漏写 Itô 1/2 系数与 FPK 扩散号写反（E2_SYMBOLIC）

### 故障现象
随机最优控制数值结果相对 Cole-Hopf 或解析解出现系统性偏差，或 MFG 密度在时间推进中发散成尖峰。

### 标准修复策略
立刻回退 SymPy 符号校验工具 `verify_symbolic_equations`：
- 确认 Stochastic HJB 精确包含 $+\frac{1}{2}\operatorname{Tr}(\sigma\sigma^\top \nabla_x^2 V)$；
- 确认前向 FPK 方程的扩散项为**负号** $-\frac{\nu^2}{2}\Delta m$（与逆向 HJB 的 $+\frac{\nu^2}{2}\Delta V$ 严格相反）。
