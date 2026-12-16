# 问题设定与方法设计细则（pinn_and_operator_learning）

## 一、Section 2 Problem Setup（严格区分正问题与反问题）

1. 统一写出一般偏微分方程（或泛函微分方程 / BSDE）形式：
   $$\mathcal{N}[u(x, t); \lambda] = f(x, t), \quad (x, t) \in \Omega \times (0, T],$$
   配边界条件 $\mathcal{B}[u(x, t)] = g(x, t)$（$(x,t)\in\partial\Omega\times[0,T]$）与初值条件 $\mathcal{I}[u(x,0)] = h(x)$。
2. 明确区分两类任务设置：
   - 正问题（Forward problem）：物理参数 $\lambda$ 已知，给定初边值与域内配点集合，求解全场映射 $(x,t)\mapsto u(x,t)$（或算子映射 $a(\cdot)\mapsto u(\cdot)$）；
   - 反问题（Inverse problem）：部分物理参数 $\lambda$（或隐藏源项/边界系数）未知，利用少量带噪观测数据 $\{(x_i^d, t_i^d, u_i^d)\}_{i=1}^{N_{\text{data}}}$ 联合反演 $\lambda$ 与全场 $u$，并明确说明噪声模型与噪声水平（如 1% / 5% 高斯白噪声）。

## 二、Section 3 Method（架构图 + 显式加权 + 配点演变 + 物理约束）

1. 唯一总方法架构图（必给）：用单张清晰的 `figure*` 展示输入坐标/函数、编码/傅里叶特征/多分辨率分支、主干网络、自动微分算子、各项物理残差损失、自适应权重模块与配点更新闭环，并在正文逐块解释。
2. 损失函数必须显式加权并写清权重符号与更新规则：
   - 固定显式加权写作：
     $$\mathcal{L}(\theta) = \lambda_r \mathcal{L}_r(\theta) + \lambda_b \mathcal{L}_b(\theta) + \lambda_0 \mathcal{L}_0(\theta) + \lambda_d \mathcal{L}_d(\theta),$$
     并给出各权重取值。库内证据：《Enhancing PINNs for solving PDEs via adaptive collocation point movement and adaptive loss weighting》§3.2 明确写清 `"the loss function weights are set as \lambda_b = 100, \lambda_r = 1"`。
   - 自适应损失平衡写作带可学习或同方差不确定性权重 $\epsilon_f, \epsilon_b, \epsilon_d$ 与总权重 $\xi$（对标 lbPINNs），显式写出权重更新公式、正性保证（如 $\exp(-s)$ 或 Softplus）及初始值设置，避免梯度爆炸或权重坍缩为零。
3. 配点策略必须写清“初始采样 + 演变聚集机制 + 更新轮数”三要素：
   - 初始采样方式（均匀网格、拉丁超立方 LHS 或 Sobol 准随机序列）；
   - 自适应移动或重采样判据（如何依据 PDE 残差梯度或误差指示子将可移动配点向激波/边界层/高梯度区域聚集，同时保留一部分固定背景配点防止低梯度区域遗忘）；
   - 库内证据：《Enhancing PINNs ...》§3.2 清晰写出 `"collocation points initialized as uniformly sampled points within the computational domain"`，给出 $N_b=400$（`"100 data points are uniformly sampled at each boundary, resulting in a total of 400 boundary data points"`）、$N_r=2000$（其中固定与可移动配点 `"N_{rn} and N_{rm} are both chosen as 1000"`），以及自适应移动迭代轮数 `"the number of iteration rounds for AM-PINN is set to 10"`。
4. 因果性或硬物理约束嵌入（如适用）：若采用时间因果加权、TFC/XTFC 解析约束表达式或周期/守恒硬投影层，给出精确公式并说明它消除了哪项软边界惩罚损失。
