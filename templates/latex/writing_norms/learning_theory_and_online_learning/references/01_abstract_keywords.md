# 摘要与关键词细则（learning_theory_and_online_learning）

## 一、三段式理论率与界摘要骨架（150 到 230 词，单段 4 到 5 句）

1. 第 1 到 2 句（问题设定与既有界瓶颈）：精准界定在线学习/统计学习模型（如去中心化在线凸优化 D-OCO、非平稳动态遗憾、异方差噪声线性 Bandit、多分类 Bandit 反馈或正则化 MFG 有限样本分析），并指出既有最好结果的率瓶颈或下界缺失。
2. 第 3 到 4 句（本文算法与主界率）：明确给出所提算法/估计量及核心上界或下界的渐近率形式（例如 `$O(n\rho^{-1/2}(\log n)\log T)$` 动态/静态遗憾界，或 `$\tilde{O}(1/\epsilon^6)$` 样本复杂度），显式保留关键问题参数（如时域 $T$、网络规模 $n$、谱隙 $\rho$、维度 $d$ 或精度 $\epsilon$）。
3. 第 5 句（紧性或本质改进幅度）：用专业理论措辞点出紧性结论——例如“与我们同时建立的 $\Omega(n\rho^{-1/2})$ 信息论下界匹配直至多对数因子（matches the lower bound up to polylogarithmic factors）”，或点明消除的维度/谱隙因子改进。

## 二、硬性红线（第七类专属纪律）

1. 绝对不写“实验表明（Experiments show / Numerical results demonstrate）”：即使正文末尾带有验证性短实验，摘要的主体论据仍是数学定理与紧性，绝不把理论论文降格为实验导向口吻。
2. 禁止展示公式与符号定义：摘要不得出现 `\begin{equation}`、`\[...\]`、`$$...$$` 或长篇符号定义；允许在行内使用高度紧凑、读者一眼可懂的标准渐近阶（如 `$O(\sqrt{dT})$`、`$\tilde{O}(1/\epsilon^6)$`、`$\Omega(n\rho^{-1/2})$`）并在紧邻词语中自然说出其含义（如 horizon $T$、spectral gap $\rho$）。
3. 零文献引用：严禁在摘要中出现 `\cite{...}`。
4. 必须含精确率或紧性锚点：绝不只说“获得更紧的遗憾界”，必须给出率的形式或明确改进阶。

## 三、关键词建议

给出 5 到 7 个精准检索词（会议/期刊适用），例如：`Online convex optimization; Decentralized learning; Regret bounds; Minimax lower bounds; Spectral gap; Sample complexity`。
