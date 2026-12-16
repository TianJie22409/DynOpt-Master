# 学习曲线、统计显著性与消融分析细则（reinforcement_learning_methods）

## 一、多随机种子统计口径与学习曲线规范

1. 多种子底线：每个环境上的每个算法必须使用多组独立随机种子运行（顶会推荐至少 5 个随机种子，轻量环境 10 个，重算力环境不少于 3 个），严禁报单种子曲线。
2. 统计汇总表：主结果表列出各算法在每个任务上的最终评估均值 ± 标准差（或 95% 置信区间 / IQM 四分位均值），并加粗统计最优结果（若均值重叠在 1 个标准差内则不盲目单加粗，或配 Welch t-test / bootstrap 显著性标注）。
3. 学习曲线图与图注硬要求：
   - 横轴统一为环境交互步数（Environment steps，便于跨算法公平比样本效率），纵轴为评估回报或任务成功率；
   - 图上带阴影误差带或误差棒，且图注必须写死误差口径（对标 DiLQR 标准句式）：
     > Solid lines show the mean return and shaded regions (or error bars) measure one standard error / standard deviation across 5 independent random seeds.
   - 若子图曲线过密而选择在图中仅画均值，必须按 Backward SDE 范式在正文或图注诚实交代理由：`"For visual clarity, figures display the mean across seeds as the standard deviation is modest relative to the mean; full mean ± std values are reported in Table X."`

## 二、逐模块消融与敏感性实验（必给）

1. 消融设计必须针对本文 Method 章提出的每一个核心创新点（例如：去掉多通道解耦、去掉自适应 `Definition` 规则、替换动作分布头、改变扩散步数或去掉约束投影），每次只变一个因素，证实每个模块都确实带来正向收益而非偶然叠加。
2. 超参敏感性分析：针对本文新增的 1 到 2 个关键超参（如温度系数、正则权重、动作重复上限或扩散步数）做稳健性扫描，证明算法在较宽区间内保持稳定，不依赖极端精调。
3. 附加行为分析图（强烈推荐）：除总回报曲线外，增加动作分布可视化、离散动作切换频率或约束违例率随训练步数的演化图，直接印证方法机理。

## 三、图表三步解读纪律

每张表、每张学习曲线图后必须紧跟 1 到 2 段“趋势读数 + 样本效率/收敛方差比较 + 算法机理归因”的文字分析，绝不允许贴完曲线图只写一句 `"As shown in Fig. 3, our method outperforms all baselines."`。
