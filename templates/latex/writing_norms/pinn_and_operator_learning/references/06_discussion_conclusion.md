# 讨论、局限、结论与声明细则（pinn_and_operator_learning）

## 一、Discussion 与 Limitations 专节（必写四维边界）

第五类论文的讨论与局限节不能泛泛而谈，必须紧扣 SciML 审稿人最关心的四个核心边界逐一交代：
1. 维度扩展性（Dimensional Scalability）：随着空间维数 $d$ 升高，域内配点数 $N_f$ 与自动微分高阶导数计算开销如何增长，何时仍优于经典网格法、何时面临采样稀疏瓶颈。
2. 时间外推与长期积分能力（Extrapolation & Long-Horizon Integration）：模型在训练时域 $[0, T]$ 之外或未见边界参数上的外推精度衰减边界与物理守恒漂移情况。
3. 自适应加权与配点策略的适用面：说明自适应权重/可移动配点在平滑解上的边际开销（可能略慢于固定轻量 PINN），以及在强刚性/多尺度奇异解上可能出现的失败模式（如预测趋近常数解）。
4. 训练开销与经典求解器的权衡（Amortization Trade-off）：诚实区分“单次求解总时间（含训练）”与“多查询/反问题/参数扫描下的均摊推理速度”，不拿单次训练几小时的 PINN 去宣称在低维单次正问题上击败传统 FEM。

## 二、结论与具体 Future Work

1. 结论主体（2 段）：概括网络/加权/配点机制创新，并汇总正/反问题误差量级与消融稳健性发现（不新增未证数据）。
2. 具体 Future Work（2 到 4 条）：明确落到 SciML 前沿技术方向，例如：
   - 拓展至更高维 PDE/FDE 与非规则复杂几何域（结合领域分解或几何感知算子）；
   - 融合时间因果步进（time-marching / causal training）与守恒律硬投影解决长期积分误差累积；
   - 将 PINN/神经算子与经典 FEM/FVM 数值求解器混合耦合（如神经热启动 + 传统迭代精化），兼具高速与严格误差保证；
   - 面向含噪稀疏实验观测的贝叶斯不确定性量化（UQ）。

## 三、投稿声明与排版细节

1. 期刊版（JCP / CMAME / SIAM SISC / Nature MI）：补齐 Acknowledgements、Funding、Data and Code Availability（明确标注代码与复现随机种子是否开源）、Competing Interests。
2. 会议版（NeurIPS / ICLR / ICML）：单列 Limitations，并在 Appendix 中附上完整超参表、每算例硬件耗时与额外失败案例图。
3. 排版规范：所有网格误差表采用 `booktabs` 三线表且禁竖线，相对 $L_2$ 误差统一科学计数法（如 `2.34e-4 ± 1.1e-5` 或 `$2.34 \times 10^{-4}$`），同一张表保留一致有效数字位数。
