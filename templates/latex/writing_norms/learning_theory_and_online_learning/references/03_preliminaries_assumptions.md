# 预备知识、假设必要性与记号细则（learning_theory_and_online_learning）

## 一、一次性集中给完：模型、定义、假设、记号

第 2 节 `Preliminaries` 必须把后文全部定理和证明会用到的对象一次性定义清澈，绝不在第 4 节证明中途突然冒出未定义的新记号或隐藏假设：

1. 交互协议与问题模型：用清晰的编号协议框（Protocol 1）或有序列表写清第 $t=1,\dots,T$ 轮的先后时序（环境选损失/上下文 → 学习者选动作 → 观测反馈 → 累积遗憾或样本误差定义），明确随机源（oblivious vs adaptive adversary、i.i.d. vs heteroscedastic noise）。
2. 统一记号段（Notations）：
   - 明确渐近记号 $O(\cdot), \Omega(\cdot), \Theta(\cdot)$ 以及 $\tilde{O}(\cdot)$ 精确隐藏了哪些对数因子（如 $\log T, \log n, \log(1/\delta)$），避免审稿人质疑“是否把维度 $d$ 也偷偷藏进 $\tilde{O}$”；
   - 明确范数（$\|\cdot\|_2, \|\cdot\|_*$）、内积、集合 $[K] = \{1,\dots,K\}$、图谱隙 $\rho$、方差参数与折扣因子 $\gamma$。
3. 集中编号假设（`Assumption 1`, `Assumption 2`, ...）：
   - 紧性、凸性、光滑性、有界性、子高斯噪声、通信图连通谱隙或探索覆盖条件全部集中编号陈述（对标《DISTRIBUTIONS AS ACTIONS》Assumption 3.1 明确写出紧性与连续性条件后再推导后续结论）。

## 二、每条假设后的必配条款：必要性说明与公开问题透明交代

第七类论文的审稿人最看重“你的假设是不是太强、能不能去掉”。因此在每条核心假设后必须紧跟 1 到 2 句解释：
1. **为什么需要这条假设**：指出它在证明链的哪一步发挥作用（例如保证局部强凸性、控制自协调势函数的 Hessian 变化或确保通信矩阵混匀速度）；
2. **能否放宽或去掉**：若已知放宽会导致率退化或存在已知反例，直接说明并引用文献；
3. **若相关存在性/一般情形仍属公开问题，在 Notations / Assumptions 后立即坦诚声明**：
   - 库内标杆范例（《Value Approximation for Two-Player General-Sum Differential Games with State Constraints》）：在 Notations 之后立刻写明 `"we will only investigate best-response policies ... because the existence [of general Nash equilibria under state constraints] is still an open question"`——直接把假设范围与领域公开问题一并交代，既严谨又堵住审稿人苛责。
