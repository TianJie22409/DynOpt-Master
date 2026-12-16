# 短实验验证与开放问题收束细则（learning_theory_and_online_learning）

## 一、Section 5 Numerical Experiments（可选、短小克制、仅作理论辅助）

第七类论文的理论定理本身就是主证据，数值实验绝不可喧宾夺主，更严禁用实验曲线代替理论证明：
1. 标题与定位极其克制：对标库内《Finite-Sample Convergence Bounds for Trust Region Policy Optimization in Mean Field Games》§3 标题——`"Numerical experiments validating the efficiency and effectiveness of our approach in representative MFRL settings"`。
2. 内容要求：1 到 2 个合成或代表性算例即可，核心目标是用双对数或累积遗憾曲线验证理论预测的缩放阶（例如 $R_T / \sqrt{T}$ 趋于常数，或不同谱隙 $\rho$ 下的遗憾斜率与 $\rho^{-1/2}$ 一致），不堆砌 5 页工程超参表。
3. 统计底线：即便实验很短，也应给出重复随机试验次数与阴影误差带（遵守八类共用底线）。

## 二、Section 6 Open Problems and Future Work / Conclusion

学习理论论文不必僵硬拆分“Conclusion”与“Future work”，允许直接以开放问题节收尾（或者用极简 1 段结论引出 2 到 4 条精确开放问题）：

1. 库内多样合规节标题先例：
   - 《The Real Price of Bandit Information in Multiclass Classification》：设 §1.3 / 末节 `"Open problems and future work"`；
   - 《Self-Concordant Perturbations for Linear Bandits》：设 §7 `"Future Directions"`；
   - 《Active Observing in Continuous-time Control》：用一段清晰列举三条高度具体的理论开放方向：① 同期优化多次观测（concurrent optimization of multiple observations）、② 联合优化动作轨迹与观测时刻（jointly optimizing action trajectories and observation times）、③ 理论刻画最优观测策略的结构（theoretically characterizing the structure of optimal observation policies）。
2. 高质量开放问题的写法标准：
   - 每条开放问题必须指向一个真实的**理论差距**（例如消除残留的 $\log n$ 或 $\sqrt{d}$ 因子、将高概率界推广至自适应对手、放宽强凸/谱隙已知前提、或扩展至非光滑/非平稳设定），而不是空洞写 “apply to real-world tasks”。

## 三、声明与排版细节

补齐 Acknowledgements、Funding 与 Competing Interests（期刊版）；所有定理、引理、推论与假设使用 `amsthm` 连续编号环境，长公式使用 `align` 断行并杜绝超栏。
