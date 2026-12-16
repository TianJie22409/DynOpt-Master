# Pitfall Card: HJB / HJI PINN 零值塌缩、因果违背与非光滑扭结

## 适用错误归因
- `E4_SCIML_COLLAPSE`（`pinn_zero_collapse`、`hjb_hji_pde_residual`）

## 典型症状
1. PINN 训练损失看似降到 `1e-4`，但独立校验检测到 `max|V| < 1e-4` 或 `max||grad_V|| < 1e-4`（平凡零解塌缩）。
2. 在接近初时 `t -> 0` 的区域误差极大，而终时 `t -> T` 误差很小（违反逆向因果传播）。
3. 零和博弈 HJI 方程值函数存在特征线交叉/不可微扭结，光滑网络在扭结附近震荡发散。

## 根因诊断
- 仅用软惩罚项 `w_T * |V(x,T) - Phi(x)|^2` 时，网络偏向输出全零解以压低梯度项；
- 逆向 HJB 从终端 `t=T` 向 `t=0` 演化，均匀采样会让早期错误解污染全程训练；
- HJI 的粘性解在非光滑处缺乏正则化。

## 确定性修复动作
1. 强制开启硬终端边界 Ansatz：`V_theta(x, t) = Phi(x) + (T - t) * N_theta(x, t)`，结构性锁死 `V(x, T) == Phi(x)`。
2. 启用逆向因果时间加权（Causal Weighting）与 RAD 残差自适应重采样。
3. 针对非光滑 HJI 粘性解，在 `tpl_pinn_hjb_hji.py` 中启用递减人工粘性项 `eps(epoch) * Laplacian(V)` 并随训练步数衰减至接近 0。
4. 若高维博弈 PINN 仍受限于采样密度，降级切换至 `tpl_rl_control_game.py`（Gymnasium RK4 + Self-Play 交替最佳响应）。
