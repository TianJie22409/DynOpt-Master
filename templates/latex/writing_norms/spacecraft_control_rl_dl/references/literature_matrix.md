# 库内证据来源与横向对照表（spacecraft_control_rl_dl）

# 航天器控制与 RL/DL 交叉方向论文写作规范（深度细化执行版，仅依据本地文献库）

适用范围：Acta Astronautica / Advances in Space Research / Aerospace Science and Technology 等航天期刊，IEEE TAC / TAES / JGCD 类控制期刊；方法类投稿若改投 NeurIPS / ICLR / ICML，按第十一节与第十七节会议版补充规则执行。

证据来源：仅取本地文献库已入库文献，不包含任何在投或未定型的稿件。主要样本：

1. 《Reinforcement learning-based multi-impulse rendezvous approach for satellite constellation reconfiguration》（Acta Astronautica 224 (2024) 325-337，Xu、Zhang、Qiu、Cao，库内 [13.pdf](data/papers/13.pdf)）
2. 《Efficient fuel-optimal multi-impulse orbital transfer via contrastive pre-trained reinforcement learning》（Advances in Space Research 75 (2025) 7377-7396，Ren、Gui、Zhong）
3. 《Deep reinforcement learning with massively parallel simulation for low-thrust multi-revolution rendezvous》（Acta Astronautica 2026，Wu、Zhou、Cheng、Zhang、Baoyin，库内 [1.pdf](data/papers/1.pdf)）
4. 《Efficient screening of near-optimal rendezvous maneuvers via bi-impulse transfer solutions》（Acta Astronautica 238 (2026) 642-655，McElreath、Majji，库内 [6.pdf](data/papers/6.pdf)）
5. 《All-directional optimal Glideslope approach for rendezvous of satellites in proximity》（库内 [2.pdf](data/papers/2.pdf)）、《CORTEX ...》（[3.pdf](data/papers/3.pdf)）、《Pulsed feedback control for directional rendezvous on eccentric orbits under propulsion constraints》（[5.pdf](data/papers/5.pdf)）、《Quasi-spectral predictive guidance for autonomous rendezvous and docking ...》（[8.pdf](data/papers/8.pdf)）
6. 《Event-Based Impulsive Control for Spacecraft Rendezvous Hovering Phases》、《A hybrid model for robust impulsive control applied to spacecraft rendezvous》、《A Hybrid Dynamical System Approach to the Impulsive Control of Spacecraft Rendezvous》、《Impulsive thrust strategy for orbital pursuit-evasion games based on impulse-like constraint》
7. 《Fast Algorithm for Fuel-Optimal Impulsive Control of Linear Systems with Time-Varying Cost》（Koenig、D'Amico，IEEE TAC 66(9)）、《Fast Fuel-Optimal Constrained Impulsive Control with Application to Distributed Spacecraft》
8. 《Reinforcement learning in spacecraft control applications - Advances, prospects, and challenges》（Annual Reviews in Control 54 (2022)）、《Recent advances in spacecraft dynamics and control》
9. 方法侧：《Parametrized Deep Q-Networks Learning》、《Hybrid Actor-Critic Reinforcement Learning in Parameterized Action Space》、《Multi-Pass Q-Networks for Deep Reinforcement Learning with Parameterised Action Spaces》、《DISTRIBUTIONS AS ACTIONS》、《CHPO》、《TempoRL》、《Learning When to Act》、《MOSEAC》、《Solving Minimum-Cost Reach Avoid using Reinforcement Learning》
10. 《AW-EL-PINNs - A multi-task learning physics-informed neural network for Euler-Lagrange systems in optimal control problems》（Neural Networks 199 (2026) 108694，含 Heydari 航天器交会算例）

标注约定：“证据”指库内可核对的具体位置；“配额”为本篇给出的执行下限，非期刊硬性规定；“未核到”表示该篇我未在库内检索到对应要素，不做推断。

## 十四、库内横向对照表

| 文献 | 摘要数字锚点 | 框架图 | 伪代码 | 理论结果 | 超参表 | 成本或耗时 | future work |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Xu 2024（[13.pdf](data/papers/13.pdf)） | 无（反例） | Fig. 3 总体架构、Fig. 4 MCTS 流程 | 未核到 | 无定理，附录 A 给解析偏导推导 | Table 2 | §5.1.1 硬件清单 + 结论给速度量级 | 有限燃烧、低推力、控制空间离散化（P.11） |
| Ren 2025 | 96.8% | Fig. 5 网络结构、Fig. 6 对比学习、Fig. 7 决策流程 | 未核到 | 无定理，有动作缩放承担约束的构造式 | 正文段落 | 逐轮训练时间表（P.12） | 未核到 |
| Wu 2026（[1.pdf](data/papers/1.pdf)） | 67 倍 | Fig. 1 训练架构（§3.1 逐块解释） | 未核到 | 无定理 | 未核到 | Table 13 推理时间（P.22） | 未核到 |
| McElreath 与 Majji（[6.pdf](data/papers/6.pdf)） | 有量级（结论给加速比） | 未核到 | 未核到 | 无定理，用解析双脉冲结构作证明 | 未核到 | 给加速比与搜索次数对比 | 未核到 |
| [2.pdf](data/papers/2.pdf) Glideslope | 有（$\Delta V$ 最小化） | 未核到 | 未核到 | 无定理 | 未核到 | 未核到 | 未核到 |
| [8.pdf](data/papers/8.pdf) QS-MPSP | 未核到 | 未核到 | 未核到 | 无定理，用 $C^\infty$ 混合处理状态触发不连续 | 未核到 | 未核到 | 结论段明写“discusses potential ideas about further improving” |
| Event-Based Impulsive Control | 无数字，以“efficient algorithm”替代 | 未核到 | 未核到 | 有（局部不变性经脉冲系统理论评估） | 未核到 | 未核到 | 未核到 |
| Hybrid Dynamical System Approach | 无 | 未核到 | 未核到 | 有（Lyapunov 反馈律、推力器饱和） | 未核到 | 未核到 | 三条具体（P.5） |
| Hybrid model for robust impulsive control | 无 | 未核到 | 未核到 | 有（Lyapunov 加 LMI，鲁棒化） | 未核到 | 与 MPC 做 Monte Carlo 对比 | 未核到 |
| OPEG 脉冲追逃 | 无 | 未核到 | 未核到 | 有（TPBVP 求解，射法加 DL 初值） | 未核到 | 未核到 | 见 §6 结论 |
| Koenig 与 D'Amico（TAC） | 无 | 未核到 | 三步算法描述 | 有（可达集性质、半无限凸规划、全局最优） | 不适用 | 未核到 | 未核到 |
| PADQN | 有（Atari 与王者荣耀实验） | 有（网络结构图） | 未核到 | 有 Bellman 关系式 | 未核到 | 未核到 | 未核到 |
| CHPO | 有 | 未核到 | 未核到 | 未核到 | Table 2 全字段 | 未核到 | 未核到 |
| DA-AC（DISTRIBUTIONS AS ACTIONS） | 有 | 未核到 | 未核到 | 有理论（框架层） | Tables 4 到 13，含 PAMDP 三种基线 | 未核到 | 未核到 |
| Learning When to Act | 有 | 未核到 | 未核到 | 未核到 | Tables 6 到 7 + Appendix C | Appendix D 硬件全列 | 未核到 |
| MOSEAC | 有 | 未核到 | Algorithm 1 | 收敛性分析在附录 A | 未核到 | 未核到 | 未核到 |
| TempoRL | 有 | 未核到 | 未核到 | 未核到 | 未核到 | 未核到 | 未核到 |
