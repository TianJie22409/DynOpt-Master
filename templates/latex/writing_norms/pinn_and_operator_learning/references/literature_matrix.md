# 库内证据来源与横向对照表（pinn_and_operator_learning）

本文件汇总第五类规范所依托的本地文献库真实样本与代表写作范例，仅在需要查对标先例时按需加载。

## 一、核心样本横向对照表

| 样本简称 / 标题 | 技术路线 | 核心规范先例与精确证据 |
| :--- | :--- | :--- |
| 《Physics-informed neural networks - A deep learning framework ...》（Raissi 等） | 标准 PINN 奠基体例 | 正问题与反问题双轨设定、$N_u / N_f$ 采样表、Adam + L-BFGS 优化配置、相对 $L_2$ 误差标准口径 |
| 《Self-adaptive loss balanced Physics-informed neural networks》（lbPINNs） | 自适应损失加权 | Table 12 经典表型：层数×每层神经元数网格相对 $L_2$ 误差表，明写固定 $N_b=200, N_f=700, N_{\text{data}}=200$ 与初始自适应权重；Tables 6, 7, 15, 16 做 $N_f/N_u$ 扫描；Fig. 31 图注展示 40k Adam 迭代的 Loss、自适应权重 $\epsilon$ 与总权重 $\xi$ 收敛曲线 |
| 《Enhancing PINNs for solving PDEs via adaptive collocation point movement and adaptive loss weighting》（AM-PINN） | 可移动配点 + 显式权重 | §3.2 完整披露 $\lambda_b=100, \lambda_r=1$、每边界均匀采 100 点共 $N_b=400$、$N_r=2000$（$N_{rn}=N_{rm}=1000$）、初始均匀采样、10 轮移动迭代（rounds=10）；测试网格明确为 $256\times 256$ uniform grid |
| 《Physics-informed neural networks for functional differential equations - cylindrical approximation and its convergence guarantees》（FDE-PINN） | 泛函微分方程 + 稳健性与失败模式 | Table 12 给 10 次随机种子标准差误差棒，分列 best 与 worst collocation point 的相对与绝对误差；正文坦诚披露失败模式（`"We observe that the learned functional is almost constant in time, a failure mode of PINNs, causing large errors. We anticipate the result can improve with further hyperparameter optimization"`） |
| 《Multi-resolution PDEs preserved learning framework》 | 多分辨率 PDE 学习 | 先给误差公式 $\epsilon_t$ 定义再给误差表；采用标准补充材料指路句（`"More details about the neural network settings can be found in Section Supplementary Note 3 in supplementary information"`） |
| Backward SDE 神经求解一族（Checklist 回应） | 高维 BSDE + 误差棒取舍声明 | 3 个随机初始化种子在表内报 `average RL2/runtime ± one standard deviation`，并在正文声明图上只画均值以避免视觉杂乱且标准差相对均值较小 |
| 《AW-EL-PINNs》 / 《Physics-Informed Extreme Learning Machine》（PIELM） / 《Deep Theory of Functional Connections》 / 《Extreme theory of functional connections》（XTFC） | 硬约束与极速最小二乘求解 | 硬边界解析嵌入消除边界损失项、极速求解精度与耗时并列对照 |

## 二、常见复用句式速查

1. 测试网格与误差声明句：`"For evaluation, a 256 × 256 uniform grid is used to compute the relative L2 error defined in Eq. (X)."`
2. 网格消融表题模板：`"Relative L2 error across different numbers of hidden layers and neurons per layer with fixed collocation budget (N_b = ..., N_f = ..., N_data = ...) and identical initial weights."`
3. 失败模式坦诚句：`"Under stiff regimes, the baseline exhibits a known PINN failure mode where the predicted field collapses toward a trivial nearly constant state; further causal weighting or adaptive refinement is needed in this extreme limit."`
