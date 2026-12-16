# Pitfall Card: PDE 边界/分布控制显式格式 CFL 爆破与伴随边界符号错配

## 适用错误归因
- `E3_NUMERICAL_BC`（`pde_state_residual`、`adjoint_kkt_residual`、`terminal_bc`、`closed_loop_stability`）

## 典型症状
1. 显式时间步进求解抛物型热传导/反应扩散 PDE 时，在 `alpha * dt / dx^2 > 0.5` 时出现高频锯齿震荡与 NaN 爆破。
2. `adjoint_kkt_residual` 停滞不降，L-BFGS-B 线搜索提前失败（Line search failed）。
3. 边界控制 `y(1, t) = u(t)` 在 `t=0` 处与初始温度场 `y(xi, 0)` 存在跳变，导致边界匹配误差超标。

## 根因诊断
- 显式欧拉格式受严格 CFL 步长约束；
- 连续伴随离散化与离散状态转置不一致，造成梯度检验方向存在 O(dt) 或符号偏差；
- 未在边界处同步赋值或未对 `u` 施加一致的投影梯度 KKT 检验。

## 确定性修复动作
1. 使用 `tpl_pde_boundary_control.py` 的无条件稳定隐式 Crank-Nicolson 格式（`scipy.linalg.solve_banded` 三对角求解），彻底消除抛物型 CFL 爆破。
2. 采用“先离散后伴随（Discrete Adjoint）”精确转置递推梯度，确保与 L-BFGS-B 目标函数数值梯度误差 `< 1e-8`。
3. 核对 `y_field[:, 0] == 0` 与 `y_field[:, -1] == u_opt` 的严格同步，并加大 `L-BFGS-B` 的 `maxiter` 直至投影 KKT 残差 `< 1e-3`。
