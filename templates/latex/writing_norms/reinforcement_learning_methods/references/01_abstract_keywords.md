# 摘要与关键词细则（reinforcement_learning_methods）

## 一、四句式 RL 算法摘要骨架（160 到 240 词，单段 4 到 5 句）

1. 第 1 句（问题设定）：点明所关注的决策问题与动作/约束结构（如混合离散-连续参数化动作空间 PAMDP、稀疏奖励安全可达避碰、连续时间自适应决策频率或离线策略优化）。
2. 第 2 句（既有基线缺陷）：直指主流 RL 路线的结构短板（如松弛为连续动作破坏离散结构、交替更新引入非平稳方差、或固定控制周期浪费采样与计算预算）。
3. 第 3 句（本文策略/值/动作机制）：简明提出算法简称与核心机制（如何解耦策略与值、参数化动作分布或引导扩散规划），讲清机理而非堆砌网络术语。
4. 第 4 句（基准覆盖与量化锚点）：给出 1 到 2 个经实验核验的量化锚点——评估的基准环境数量或相对强基线的平均回报/样本效率提升幅度（例如 `"Evaluated across 12 continuous-control and hybrid-action benchmarks, our method improves asymptotic return by 18.4% while requiring 40% fewer environment steps than strong baselines"`）。

## 二、硬性红线

1. 绝对不给超参：学习率、batch size、replay buffer 大小、网络隐藏层宽度、探索退火步数一律不进摘要。
2. 零公式与零未定义符号：禁止出现 `$Q(s,k,x_k)$`、`$\gamma$` 等数学符号与公式。
3. 零文献引用：严禁出现 `\cite{...}`。
4. 克制表述：结论幅度严格匹配真实多种子均值，严禁写 “outperforms all existing RL algorithms”。

## 三、关键词建议

期刊版给出 5 到 7 个精准检索词，例如：`Deep reinforcement learning; Parameterized action space; Policy architecture; Value function decomposition; Constrained RL; Sample efficiency`。
