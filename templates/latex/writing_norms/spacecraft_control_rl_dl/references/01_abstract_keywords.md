# 摘要、关键词与 Highlights 细则（spacecraft_control_rl_dl）

## 二、摘要

结构四动作，四到六句，约 200 到 260 词，无公式、无引用：

1. 动作一（第 1 句，任务与工程需求）：点出具体航天任务与核心约束（如 on-orbit servicing、fuel-optimal multi-impulse orbital transfer、satellite constellation reconfiguration、low-thrust multi-revolution rendezvous、proximity operations）。
2. 动作二（第 2 句或第 2-3 句，现有方法族与具体短板）：必须指认到计算/优化机理，库内三种典型写法：
   - 数值优化维数与约束瓶颈：“traditional numerical optimization suffers from high dimensionality and strict operational constraints that substantially increase computation time”（Ren 2025）；
   - 长时域多圈与吞吐瓶颈：“conventional numerical methods struggle with long-horizon multi-revolution transfers, while standard DRL is limited by simulation throughput and sample efficiency”（Wu 2026）；
   - 两层耦合拆分痛点：把多目标任务规划与单目标轨迹优化拆解并指出逐条演化优化耗时过长（Xu 2024）。
3. 动作三（第 3-4 句或第 4-5 句，本文方法与核心机制）：固定起手式 `To address these challenges, this paper proposes ...`，只写具体机制构件（如状态/动作耦合设计、两阶段交接、对比预训练、并行仿真或课程调度），禁止堆砌“novel / effective / superior / powerful”等空形容词。
4. 动作四（末 1-2 句，验证结果与工程意义）：给出 1 到 2 个可核验头条数字锚点（如成功率、吞吐加速比、相对最优燃料偏差或在线毫秒级耗时），再用半句收束工程适用价值（如 onboard autonomous guidance 或 warm-starting numerical solvers）。

定量程度：定性叙述加一到两个头条数字，不给逐项结果表。证据：Ren 2025 摘要只给“average mission success rate remains at 96.8%”（Abstract, P.1）；Wu 2026 只给“up to a 67-fold increase in simulation throughput”（Abstract, P.2）。反例在库内也有：Xu 2024 摘要全篇定性、无任何数字，仅以“can rapidly optimize”收尾（Front Matter, P.1），主张力度明显弱于同题两篇，属于必须避免的写法。

正反例核对：
- 坏写法（禁止）：“Numerical simulations show that the proposed novel method achieves superior performance and rapid convergence across various scenarios.”（空形容词、无数字、无对比对象）
- 好写法（对标）：“Extensive Monte Carlo evaluations under randomized initial orbits and perturbations demonstrate an average mission success rate of 96.8% while reducing single-episode optimization time by two orders of magnitude compared with direct shooting baselines.”

禁止项：出现 $\gamma$、$N$、$\lambda_p$、$\Delta v$ 等未定义数学符号；出现 `\cite{...}` 引用；逐条罗列 `(1)(2)(3)` 三条贡献（那是引言的活）；只写“结果表明方法有效”而不给核验数字。

## 三、关键词与 Highlights

1. Keywords：5 到 8 个，严格按“任务词（2 个）+ 方法词（2 个）+ 技术构件词（1 到 4 个）”编排。
   - 证据：Xu 2024 给 Constellation reconfiguration、Reinforcement learning、Multi-impulse、Orbital rendezvous、Monte-Carlo tree search（Front Matter, P.1）；Wu 2026 给 Deep reinforcement learning、Low-thrust rendezvous、Curriculum learning、Massively parallel simulation、Soft Actor-Critic、Trajectory optimization（P.2）；[5.pdf](data/papers/5.pdf) 给 Spacecraft rendezvous、Feedback control、Low thrust。
2. Elsevier 期刊 Highlights（投 Acta Astronautica / ASR / AST 时必给）：3 到 5 条独立要点，每条不超过 85 字符（含空格），直接点出核心机制与 1 个关键量化结果，不与摘要逐字复制。
