# 摘要与关键词细则（pinn_and_operator_learning）

## 一、三件套摘要骨架（180 到 250 词，单段 4 到 6 句）

1. 问题类别与既有 PINN/算子学习痛点（1 到 2 句）：明确求解的方程类别（非线性偏微分方程、刚性/多尺度 PDE、泛函微分方程 FDE、正/反问题或高维 BSDE）以及传统数值法或标准 PINN 的核心痛点（如频谱偏置、多损失项梯度量级失衡、高梯度区域配点稀疏或网格依赖）。
2. 方法核心机制要点（2 句）：简明提炼 2 到 3 条网络结构或训练机制要点（例如自适应损失权重平衡、残差驱动的可移动配点采样、硬边界约束嵌入、多分辨率特征融合或因果权重调度）。
3. 基准范围与量化误差锚点（1 句）：给出测试的基准方程类型与 1 个核验过的相对 $L_2$ 误差量级或精度提升倍数（例如 "achieving relative L2 errors on the order of 1e-4 and reducing prediction error by up to 85% compared with standard PINNs across forward and inverse benchmarks"）。

## 二、硬性红线

1. 不写网络层数、每层神经元数、学习率或 batch size：网络拓扑与超参留给独立的 `Training setup` 小节和层宽扫描表。
2. 零公式与零未定义符号：禁止在摘要里出现 `$...$`、`\[...\]` 或裸符号 `$N_f$`、`$\lambda_b$`，用自然学术英语描述（如 "relative L2 error down to 1e-4" 或 "one to two orders of magnitude lower error"）。
3. 零文献引用：严禁在摘要中出现 `\cite{...}`。
4. 必须给误差量级锚点：绝不只写“显著提升了精度”，须给出经表格核验的误差量级或相对降幅。

## 三、关键词建议

给出 5 到 7 个精准检索词，例如：`Physics-informed neural networks; Neural operators; Adaptive loss weighting; Adaptive collocation points; Partial differential equations; Forward and inverse problems`。
