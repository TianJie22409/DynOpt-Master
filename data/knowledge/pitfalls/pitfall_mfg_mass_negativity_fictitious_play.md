# Pitfall Card: 平均场博弈（MFG）负密度、质量漂移与耦合振荡

## 适用错误归因
- `E2_SYMBOLIC`（前向 FPK 扩散项符号误写为 `+` 而非 `-(nu^2/2) * Delta m`）
- `E5_GAME_EQUILIBRIUM`（`mfg_nonnegativity`、`mfg_mass_conservation`、`mfg_exploitability`）

## 典型症状
1. 前向 FPK 方程用中心差分或自由神经网络直接预测 `m(x, t)`，导致局部区域出现非法负密度 `m < 0`。
2. 随时间推进，总概率质量 `int m(x, t) dx` 偏离 1.0 超过 1%，群体凭空产生或湮灭。
3. 朴素定点迭代 `m_{k+1} = BR(m_k)` 在强拥挤系数 `kappa` 下发生极限环来回振荡，`mfg_exploitability_gap` 始终高于 5%。

## 根因诊断
- 中心差分对对流项不满足单调性（M-matrix 性质），必然产生负值过冲；
- 逆向 HJB 扩散项为 `+(nu^2/2)*Delta V`，前向 FPK 扩散项为 `-(nu^2/2)*Delta m`，符号严格相反；
- 无阻尼 Best-Response 迭代缺乏收缩性。

## 确定性修复动作
1. FPK 必须采用一阶守恒迎风通量（Upwind Conservative Flux）配合隐式扩散，结构性保证离散总质量守恒与 `m(x, t) >= 0`。
2. 耦合迭代必须采用阻尼 Fictitious Play 步长 `alpha_k = 2 / (k + 2)`，并在每轮混合后执行非负截断与单位积分归一化。
3. 若 Exploitability 仍大于 5%，增大 `FP_ROUNDS`（如由 25 增至 45）或加密空间网格 `N_X`。
