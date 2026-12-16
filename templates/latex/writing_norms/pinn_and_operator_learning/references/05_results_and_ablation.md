# 结果、固定表型误差网格、消融与失败模式细则（pinn_and_operator_learning）

## 一、误差定义先行与按方程分小节

1. 先给误差公式，再报任何数值（对标《Multi-resolution PDEs preserved learning framework》先给 $\epsilon_t$ 定义式再给表的做法）：
   $$\epsilon_{L_2} = \frac{\|\hat{u} - u_{\text{ref}}\|_2}{\|u_{\text{ref}}\|_2} = \frac{\sqrt{\sum_{j=1}^{N_{\text{test}}} (\hat{u}(x_j, t_j) - u_{\text{ref}}(x_j, t_j))^2}}{\sqrt{\sum_{j=1}^{N_{\text{test}}} u_{\text{ref}}(x_j, t_j)^2}}, \qquad \epsilon_{\infty} = \max_{1\le j\le N_{\text{test}}} |\hat{u}(x_j, t_j) - u_{\text{ref}}(x_j, t_j)|.$$
2. 明确写清评估测试网格（如 `256 × 256 uniform grid`）。
3. 主结果章按基准 PDE 分小节（例如 5.1 1D Burgers / Allen-Cahn、5.2 2D Helmholtz / Lid-driven Cavity、5.3 Navier-Stokes 正/反问题、5.4 高维 FDE/BSDE），每一小节配一张综合对比误差表和一组“参考解—预测解—逐点绝对误差”对比图。

## 二、第五类两大固定表型消融与敏感性网格（必学标配）

1. 表型 A：层数 × 每层神经元数网格误差表（Architecture Sensitivity Grid）
   - 必须把表题写得完整透明，明确声明其余配点数与初始权重保持固定。
   - 库内标杆范例（《Self-adaptive loss balanced PINNs》Table 12）：
     > Relative L2 error between the predicted and the exact solution for different numbers of hidden layers and different numbers of neurons per layer. Here, the total number of training and collocation points is fixed to $N_b = 200$, $N_f = 700$, $N_{\text{data}} = 200$, with identical initial adaptive weights.
2. 表型 B：配点数 $N_f$ 与边界/观测点数 $N_u$（或 $N_b$）扫描表（Collocation & Data Point Scan）
   - 按 $N_f$ 与 $N_u$ 交叉扫描相对 $L_2$ 误差（对标同篇 Tables 6、7、15、16），定量呈现精度随采样规模的收敛趋势与边际收益递减点。
3. 训练收敛与权重演化曲线（必须对齐优化器与迭代步数）：
   - 库内标杆范例（同篇 Fig. 31 图注）：
     > Numerical convergence curves of lbPINNs after 40k iterations of gradient descent using the Adam optimizer are shown, including the total loss, adaptive weights $\epsilon$, and total weights $\xi$.
4. 配点分布可视化（适用自适应配点法）：并列展示初始均匀配点与第 10 轮移动后的配点分布图，直观印证配点自动聚集到高梯度/激波区域。

## 三、多种子统计稳健性、Best/Worst 配点与误差棒取舍声明

1. 严禁只报“最好的一次随机初始化结果”！必须报告多次独立随机种子下的均值 ± 标准差（如 3 seeds / 5 seeds / 10 seeds）。
2. 进阶稳健性表（对标《Physics-informed neural networks for functional differential equations》Table 12）：
   - 表注写明 `"The error bars are the standard deviation over 10 training runs with different random seeds"`；
   - 分列 **best collocation point** 与 **worst collocation point** 的相对误差和绝对误差，彻底堵住“平均误差低但局部严重失真”的质疑。
3. 曲线图上误差棒的透明取舍声明（对标 Backward SDE 族 checklist 标准回应）：
   - 若多条曲线叠加导致阴影误差带过于杂乱，可以在表格中全量报告 `mean ± std`，而在曲线图中只画均值并明确声明理由：
     > All models are trained over 3 different random initialization seeds, and we report the average relative L2 error and runtime ± one standard deviation in the tables. For the figures, we plot only the mean curves to avoid visual clutter, as the standard deviation is modest relative to the mean.

## 四、诚实披露失败模式（高分加分项，绝不隐藏）

遇到困难刚性参数、长时域演化或特定泛函退化导致 PINN 表现不佳时，绝不悄悄删掉算例，而是像库内 FDE-PINN 原文那样专业、坦诚地展示并给出机理分析与改进预期：
> We observe that under extreme stiffness/long horizons, the learned functional becomes nearly constant in time—a known failure mode of PINNs that leads to large errors. We anticipate that this behavior can be mitigated with causal weighting or further hyperparameter optimization.
