# Pitfall Card: 随机最优控制漏 Itô 1/2 项与高维 Deep BSDE 方差失控

## 适用错误归因
- `E2_SYMBOLIC`（遗漏 Itô 二阶扩散项或其 `1/2` 系数）
- `E4_SCIML_COLLAPSE`（`bsde_terminal_mse`、`value_vs_baseline`）

## 典型症状
1. 随机 HJB 方程误写为 `V_t + H* + sigma^2 * V_xx = 0`，漏掉 Itô 引理的 `1/2` 系数，导致解析解与蒙特卡洛代价系统性偏差。
2. 10D 至 100D Deep BSDE 终端鞅误差 `E|Y_T - Phi(X_T)|^2` 震荡不收敛，或初始标量 `Y_0` 相对 Cole-Hopf 基准偏差超过 5%。
3. 受控扩散问题（如 Merton 投资组合）遗漏了控制量 `u` 在二阶项 `sigma(x, u)^2 * V_xx` 中的驻点求导。

## 根因诊断
- Itô 引理展开二阶泰勒项自带 `1/2` 因子，手动推导极易漏写；
- Deep BSDE 批次太小或未对 `dW` 做对偶采样时，梯度方差过大；学习率不衰减导致 `Y_0` 围绕真值抖动。

## 确定性修复动作
1. 始终先用 `derive_optimal_control_system`（SymPy 引擎）自动推导 `ito_diffusion_term` 与完整 Stochastic HJB，严禁手算。
2. 在 `tpl_deep_bsde_shjb.py` 中启用余弦退火学习率、梯度裁剪（`clip_grad_norm_`）与独立 4096 路径评估。
3. 当维数 `<= 4` 且需要全域值函数时，可将 `MODE` 切换为低维二阶 `SHJB` 模式或加大 `BATCH_SIZE` 与 `EPOCHS`。
