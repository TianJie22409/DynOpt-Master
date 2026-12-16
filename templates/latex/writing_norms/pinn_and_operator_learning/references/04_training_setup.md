# 独立训练设置小节细则（pinn_and_operator_learning）

硬性结构规范：第五类论文必须将 `Training setup` 独立成小节（例如 `Section 4 Training setup` 或 `Section 4.1 Training setup`），严禁把层数、配点数、优化器切换和迭代数零散埋在各算例文字段落里！

## 一、`Training setup` 必备 10 项全量清单

在本小节中用“简洁说明段 + 集中训练配置三线表”一次交代以下 10 项参数：

1. 网络架构：隐藏层数 $L$、每层神经元宽度 $W$（或算子模态截断数 $k_{\max}$ 与通道宽度）、残差/跳跃连接或傅里叶特征映射维数。
2. 激活函数与初始化：如 $\tanh$ / $\sin$ / GELU / Swish 及权重初始化方案（Xavier / Glorot normal、He 或 SIREN 初始化）。
3. 采样与配点总量（绝不可缺！）：清晰给出边界点数 $N_b$（含每条边界的分配数）、初值点数 $N_0$、内部配点数 $N_f$（或 $N_r = N_{rn} + N_{rm}$）及监督观测点数 $N_{\text{data}}$（或 $N_u$）。
4. 优化器与两阶段切换策略：明确主优化器（如 Adam）的学习率、衰减调度与迭代步数，以及二阶精化优化器（如 L-BFGS）的切换时机、线搜索方式与最大迭代/停止容差。
5. 损失权重与自适应更新超参：初始权重（如 $\lambda_b=100, \lambda_r=1$ 或初始自适应权重 $\epsilon_f^{(0)}, \epsilon_b^{(0)}, \epsilon_d^{(0)}$）、权重更新频率与学习率、AM-PINN 类移动配点迭代轮数（如 10 rounds）。
6. 数值精度与自动微分框架：FP32 vs FP64（双精度对高精度 L-BFGS PINN 极为关键，必须声明！）、PyTorch / JAX / DeepXDE 版本。
7. 随机种子与重复次数：明确用于统计均值±标准差的独立随机初始化种子数（如 3 seeds、5 seeds 或 10 seeds）。
8. 评估测试网格（Testing grid）：精确写出测试误差所用的统一评估网格，对标库内《Enhancing PINNs ...》原句：`"For testing, a 256 × 256 uniform grid is used to compute the relative L2 error."`
9. 参考真解（Reference solution）生成方式：解析解公式或高阶数值求解器（写明求解器、阶数与极细参考网格规模）。
10. 计算硬件与单次训练耗时基准：GPU/CPU 型号、显存及典型算例的墙钟训练时间。

## 二、补充材料指路范式

若跨多个高维方程有大量差异化超参细节，正文 `Training setup` 给核心共用配置与默认表，其余细分表移入 Appendix / Supplementary，并用规范句式指路（对标《Multi-resolution PDEs preserved learning framework》）：
> More details about the neural network architectures and numerical settings for each benchmark PDE can be found in Supplementary Note 3 / Appendix A.
