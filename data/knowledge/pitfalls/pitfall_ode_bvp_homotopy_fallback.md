# Pitfall Card: ODE / BVP 两点边值发散与同伦降级策略

## 适用错误归因
- `E3_NUMERICAL_BC`（`ode_rollout_consistency`、`closed_loop_stability`、`terminal_bc`、`conjugate_point`）

## 典型症状
1. `scipy.integrate.solve_bvp` 报告 `A singular Jacobian encountered` 或最大网格节点溢出。
2. 控制存在硬饱和 `|u| <= u_max` 或 Bang-Bang 开关时，BVP 在切换点处梯度不连续导致震荡。
3. 零和 LQ 微分博弈在 `gamma` 偏小或时域 `T` 偏长时，Riccati 矩阵 `P(t)` 出现有限时间逃逸（共轭点）。

## 根因诊断
- BVP 射靶法对非线性强度与初值猜测极度敏感；
- Bang-Bang 控制存在一阶导数间断，不适合光滑 BVP；
- 零和博弈 Riccati 方程中正定惩罚项与负定干扰项竞争，当 `gamma < gamma_crit` 时不再有界解。

## 确定性修复动作
1. 光滑非线性系统：在 `tpl_bvp_pmp.py` 中提高 `HOMOTOPY_STEPS`（如由 4 增至 8 或 12），让非线性系数 `eps` 从 `0 -> 1` 渐进延拓。
2. 存在控制饱和或切换点：放弃 BVP，直接范式降级至 `tpl_direct_collocation.py`（梯形配点 + SLSQP 显式盒式边界），保证 `control_violation_max == 0`。
3. LQ 博弈共轭点：严格报告 `conjugate_point_detected=True`，不可伪造收敛；建议增大 `gamma` 或缩短时域 `T`。
