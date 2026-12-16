# 经典动力系统最优控制与随机控制标准型算例卡

## 1. LQR 标准型（L1-01）

标准二次型 LQR 采用全局极小化形式：

$$
\dot{x} = A x + B u, \qquad J(u) = \frac{1}{2} x(T)^\top S_f x(T) + \frac{1}{2} \int_0^T \big(x^\top Q x + u^\top R u\big)\,dt
$$

对应的 Hamiltonian 与最优反馈律为 $H = \frac{1}{2}(x^\top Q x + u^\top R u) + \lambda^\top(Ax + Bu)$、$u^* = -R^{-1}B^\top \lambda$。
当使用 `scipy.linalg.solve_continuous_are(A, B, Q, R)` 求无穷时域稳态矩阵 $P$ 时，价值函数满足 $V(x) = \frac{1}{2} x^\top P x$，协态 $\lambda = P x$，
闭环最优反馈律为 $u^*(x) = -R^{-1}B^\top P x$。

## 2. Van der Pol 极限环最优镇定（L2-01）

二维非线性振子动力学为：

$$
\dot{x}_1 = x_2, \qquad \dot{x}_2 = \mu(1 - x_1^2)x_2 - x_1 + u
$$

其中 $\mu > 0$ 为非线性阻尼系数（典型取值 $\mu = 1.0$）。采用运行代价 $L = \frac{1}{2}(x_1^2 + x_2^2 + r u^2)$ 时，
伴随方程为 $\dot{\lambda}_1 = -x_1 + \lambda_2(2\mu x_1 x_2 + 1)$、$\dot{\lambda}_2 = -x_2 - \lambda_1 - \lambda_2\mu(1 - x_1^2)$。
自治系统沿最优轨迹必须满足 Hamiltonian 守恒律 $\frac{dH}{dt} \equiv 0$。

## 3. 100 维高维非线性 HJB（E-Han-Jentzen Deep BSDE 基准，L5-07）

对于高维受控扩散系统 $dX_t = 2 u_t\,dt + \sqrt{2}\,dW_t$（$X_t \in \mathbb{R}^{100}$），运行代价 $L = \|u_t\|^2$，
终端代价 $\Phi(x) = \ln\!\big(\frac{1 + \|x\|^2}{2}\big)$，其 100 维 Stochastic HJB 方程可通过 **Cole-Hopf 变换**
转化为精确蒙特卡洛验证锚点：

$$
V(x, t) = -\ln\,\mathbb{E}\!\left[\exp\!\Big(-\Phi\big(x + \sqrt{2}\,W_{T-t}\big)\Big)\right]
$$

在 $t = 0, x = 0, T = 1.0$ 处，精确基准值约为 $V(0, 0) \approx 4.5901$，是检验高维 Deep BSDE 求解器精度的权威标杆。
