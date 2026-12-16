# 实验配置、全字段超参表与独立算力声明细则（reinforcement_learning_methods）

## 一、基准环境套件与维度清单（必给）

1. 在实验开头或附录中以三线表列出全部测试环境的观测空间维度、动作空间类型（离散维度 $K$ / 连续参数维度 $m_k$）、回合最大步数 $H$ 与奖励性质（稠密/稀疏）。
   - 库内先例：《Learning When to Act》Table 3 清晰列出 DeepMind Control Suite 各任务的观测与动作维度。
2. 明确每个基线的来源实现（官方开源代码、CleanRL/SB3 或作者复现）及调参预算一致性。

## 二、全字段双分类超参数表（第六类最硬可复现门禁）

严禁只给两三个学习率敷衍了事！必须按“算法族”与“环境套件”两类分表给出全量字段（正文给主算法共用表，完整跨算法跨环境细表可放附录并正文指路）：

1. 必备 12 项核心超参字段：
   - 网络结构（Actor/Critic 隐藏层数与每层宽度）
   - 激活函数（ReLU / Tanh / ELU / LayerNorm）
   - 优化器（Adam / RMSProp 与 $\beta_1, \beta_2, \epsilon$）
   - 学习率（Actor lr、Critic lr、温度/拉格朗日乘子 lr 及衰减调度）
   - Batch size
   - 折扣因子 $\gamma$（与 GAE $\lambda$，如适用）
   - Replay buffer 容量与预热步数（warm-up steps）
   - 目标网络更新率 $\tau$（或硬更新周期）
   - 每环境步梯度更新次数（UTD ratio / gradient steps per env step）
   - 探索与噪声退火机制（$\varepsilon$-greedy 起点/终点/退火步数或高斯/OU 噪声标准差）
   - 总训练交互步数（Total environment steps / episodes）
   - 评估频率与评估回合数（如每 10k 步评估 10 个确定性回合）
2. 库内双标杆范例：
   - 《DISTRIBUTIONS AS ACTIONS》（DA-AC）Tables 4 到 13 严格按 DQN、PPO、MuJoCo/DMC 连续控制、MinAtar 与 PAMDP 分表，其中 Table 13 并排给出 DA-AC、PATD3、HHQN、PDQN 四列超参，一目了然；
   - 《CHPO》Table 2 采用 `"Sort | Hyper-parameters | Setting"` 三列分组式，清晰易查。
3. 多任务下的超参差异必须显式写入表注（严禁隐瞒！）：
   - 库内证据 1（《CHPO》Table 2 表注）：`"The batch size is set to 320 for the Moving and Sliding tasks, and 64 for the HardMove and Parking tasks."`
   - 库内证据 2（《Learning When to Act》Appendix C）：注明 `"Hyperparameters are identical across all lower-dimensional environments; Quadrotor3D uses a wider 256→128→122 network and 2M training steps."`

## 三、独立计算资源（Compute / Hardware）小节（必给）

必须单独设一小节（如 `Section 5.X Computational Resources` 或 `Appendix D Compute Resources`），对标《Learning When to Act》Appendix D 完整列出：
1. CPU 型号、GPU 型号与显存、系统内存（示例：`single workstation with Intel Core i9-13900KF, NVIDIA RTX 4090 24 GB, and 64 GB RAM`）；
2. 软件框架与 CUDA 版本（PyTorch / JAX）；
3. 每算法在每类环境上的总训练步数、单种子平均墙钟耗时与全篇实验估算总 GPU 小时数（满足 NeurIPS/ICML 算力透明度要求）。
