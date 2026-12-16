# Pitfall Card: 物理信息神经算子（PI-DeepONet / PI-FNO）跨场景欠拟合与高频吉布斯振铃

## 适用错误归因
- `E4_SCIML_COLLAPSE`（`operator_in_dist_generalization`、`operator_ood_generalization`）

## 典型症状
1. PI-DeepONet 在训练集参数点上残差很低，但在 24 组未见参数场景上的平均相对 L2 误差超过 5%。
2. PI-FNO 在粗网格 `N=32` 上表现良好，但零样本迁移到细网格 `N=128` 时出现高频吉布斯（Gibbs）振铃或相位失真。
3. 算子推理速度相比传统单场景求解没有显著加速（未利用批量 GPU 张量推理）。

## 根因诊断
- Branch 网络参数采样覆盖面不足或未加硬终端边界 Ansatz `V(x, T) = Phi(x)`；
- FNO 的 `FNO_MODES` 截断过高（超过粗网格 Nyquist 频率 `N_COARSE // 2`）导致未学习的高频权重在细网格上放大噪声；
- 未在 FNO 损失中加入频域/微分算子物理一致性约束。

## 确定性修复动作
1. PI-DeepONet：强制在输出层乘以 `(T - t)` 实现终端硬边界 `Phi(x) + (T - t) * <Branch, Trunk>`，并在参数族区间做均匀/拉丁超立方充分采样。
2. PI-FNO：严格约束 `FNO_MODES <= N_COARSE // 2 - 2`（如粗网格 32 时取 `FNO_MODES = 10`），叠加频域物理衰减残差损失确保零样本跨分辨率 `32 -> 128` 误差 `< 5%`。
3. 评估加速比时务必使用 GPU 批量推理与 `torch.cuda.synchronize()` 精确计时。
