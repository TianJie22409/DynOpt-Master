# 理论论文库内证据来源与横向对照表（theory_proof_and_simulation）

# 理论分析型论文写作规范（深度细化执行版：定理推导加解析/仿真验证，仅依据本地文献库）

适用范围：脉冲控制、微分博弈、粘性解与拟变分不等式（QVI/HJBI-QVI）、自适应动态规划（ADP）、脉冲系统稳定性与镇定、有限样本收敛界与复杂度分析等理论型论文；既覆盖“纯理论加解析算例”，也覆盖“定理推导加数值仿真验证”两类，适配 Applied Mathematics & Optimization（AMO）、SIAM SICON、IEEE TAC、Automatica、Systems & Control Letters、Journal of Control and Decision（JCD）及 NeurIPS / ICML / L4DC / CDC 理论投稿。航天 RL 实作型论文的规范见同目录 `spacecraft_control_rl_dl.md`，两份可互换引用，不重复内容。

证据来源（本地文献库，仅限已入库文献）：

1. 《A Zero-Sum Deterministic Impulse Controls Game in Infinite Horizon with a New HJBI-QVI》（Applied Mathematics & Optimization 88:71, 2023）
2. 《Stochastic differential games involving impulse controls》
3. 《Nonzero-Sum Stochastic Differential Games Between an Impulse Controller and a Stopper》
4. 《Nonzero-Sum Stochastic Impulse Games with an Application in Competitive Retail Energy Markets》
5. 《Deterministic differential games in infinite horizon involving continuous and impulse controls》（Journal of Control and Decision）
6. 《Feedback Nash Equilibria in Differential Games With Impulse Control》
7. 《Neuro-Optimal Event-Triggered Impulsive Control for Stochastic Systems via ADP》
8. 《An Efficient Impulsive Adaptive Dynamic Programming Algorithm for Stochastic Systems》
9. 《Stabilization of Positive Systems With Time Delay via the Takagi-Sugeno Fuzzy Impulsive Control》
10. 《Infinite-Horizon Optimal Control of Switched Boolean Control Networks With Average Cost - An Efficient Graph-Theoretical Approach》、《Finite-Horizon Optimal Control of Boolean Control Networks - A Unified Graph-Theoretical Approach》
11. 《Fast Algorithm for Fuel-Optimal Impulsive Control of Linear Systems with Time-Varying Cost》（Koenig、D'Amico，IEEE TAC）
12. 《A hybrid model for robust impulsive control applied to spacecraft rendezvous》、《Event-Based Impulsive Control for Spacecraft Rendezvous Hovering Phases》
13. 《Impulsive thrust strategy for orbital pursuit-evasion games based on impulse-like constraint》
14. 《Physics-Based Online Adaptive Koopman Model Predictive Attitude Control for Combined Spacecraft With Dynamic Uncertainties》
15. 会议与理论方法侧：《Finite-Sample Convergence Bounds for Trust Region Policy Optimization in Mean Field Games》、《State-Constrained Zero-Sum Differential Games with One-Sided Information》、《Value Approximation for Two-Player General-Sum Differential Games with State Constraints》、《Corrupted Learning Dynamics in Games》、《Neural Stochastic Differential Games for Time-series Analysis》、《MOSEAC》、《Online Convex Optimization with a Separation Oracle》、《Collaborative defense model for crowdsensing networks based on incomplete Information differential games》

标注约定：“证据”指库内可核对位置；“配额”为执行下限；“未核到”表示未检索到该要素，不做推断。

## 十二、库内横向对照表

| 文献 | 解概念或工具 | 定理体系 | 验证方式 | 与既有结果对比方式 | future work |
| --- | --- | --- | --- | --- | --- |
| A Zero-Sum Deterministic Impulse Controls Game ... New HJBI-QVI（AMO 2023） | 粘度解、新 HJBI-QVI、比较定理 | Theorem 3 粘度刻划、Theorem 7 唯一性、Corollary 1 主结果 | 无仿真，纯理论 | 引言指认经典 QVI 在两方脉冲下失去唯一性，并点明把单脉冲结果推广 | 未核到 |
| Stochastic differential games involving impulse controls | 粘度解、QVI、验证定理 | Theorem 4.2 验证定理（含 QVI-control 构造） | 未核到 | 引言按控制集合类型综述并指认随机脉冲博弈缺失 | 未核到 |
| Nonzero-Sum Stochastic Differential Games Between an Impulse Controller and a Stopper | QVI 系统、验证定理 2.1 | 验证定理 + 均衡策略刻划 | 解析可解算例（一维缩放布朗运动、线性收益、候选解核对） | 贡献直接点名为 Verification Theorem 2.1 | 未核到 |
| Nonzero-Sum Stochastic Impulse Games ... Retail Energy Markets | 不连续与约束粘度解、系统 QVI | 验证定理 + 均衡收益的粘度解性质 | 能源市场应用算例 | 说明与既有模型在脉冲算子可交换性上的差别 | 未核到 |
| Deterministic differential games infinite horizon continuous and impulse | 粘度解（下/上）、HJBI-QVI | Lemma 4.1（缩放引理）、Theorem 4.1 比较定理 | 未核到 | 比较定理注明来源（El Farouq 等） | 未核到 |
| Feedback Nash Equilibria in Differential Games With Impulse Control | QVI 系统、反馈均衡、强时间一致性 | 未核到（未读正文定理部分） | §V 数值算例：Table II 参数、干预区演化、值函数、两组参数扫描 | 未核到 | 未核到 |
| Neuro-Optimal Event-Triggered Impulsive Control ... via ADP | ADP、事件触发、GITM | 有（ADP 收敛与最优性），Remark 1 说明 GITM 优势 | 有仿真（对比既有脉冲控制方法） | 引言四条“现状—对比—本文”条目，含首次性声明 | 未核到 |
| An Efficient Impulsive ADP Algorithm for Stochastic Systems | 脉冲 ADP | 有收敛性结果（未逐条核到） | 有数值对比（未逐条核到） | 参考文献覆盖离散时间脉冲 ADP 系列 | 未核到 |
| Stabilization of Positive Systems ... T-S Fuzzy Impulsive Control | Lyapunov、LMI、正系统 | Theorem 1、2 与 Corollary 1（可行脉冲间隔上界） | §V 三算例（对比已有工作、示例定理、应用模型） | Table I 对比可行上界 $\max\{\bar T\}=0.92$ 与其他文献条件 | 未核到 |
| Infinite-Horizon Optimal Control of Switched BCNs | 图论、平均代价 | $O(zKMN^2)$ 复杂度上界 | §VI 与既有方法比较，Table I | 时间复杂度与适用范围（是否处理所有初态）逐项比 | 未核到 |
| Finite-Horizon Optimal Control of BCNs | STP、图论 | 统一图论结果（未逐条核到） | §VIII 生物基准（16 节点、$N=512$、$M=16$），Task 1/2 分节 | 与既有方法比效率 | 未核到 |
| Fast Algorithm for Fuel-Optimal Impulsive Control（TAC） | 可达集、半无限凸规划、primer vector | 全局最优性 + 每步有界次优性保证 | 四步验证 + 算例速度对比 | 与 primer vector 理论对应，给出几何解释 | 未核到 |
| A hybrid model for robust impulsive control ... rendezvous | Lyapunov、LMI、混合系统 | 稳定性与鲁棒化条件 | Monte Carlo 与 MPC 对比（Abstract P.1） | 与 MPC 在消耗与捕获时间上对比 | 未核到 |
| Event-Based Impulsive Control ... Hovering Phases | 脉冲系统理论、瞬时可达集 | 局部不变性 | 数值结果（Abstract：“numerical results are shown and discussed”） | 与 pogo/teardrop 策略比较燃料效率（§1） | 未核到 |
| Impulsive thrust strategy for OPEG | TPBVP、脉冲型约束、射法加深度学习 | 必要性条件与求解框架 | §5.1 十算例，Table 5、6，Method 1/2 消融 | 与直接 PSO 优化对比 | 未核到 |
| MOSEAC | 变时间步 RL | 收敛分析在 Appendix A | 有数值实验（未逐条核到） | 与固定步长方法对比（未逐条核到） | 未核到 |
| Finite-Sample Convergence Bounds for TRPO in MFGs | 有限样本复杂度界 | $\tilde{O}(1/\epsilon^6)$ 环境交互量界 | 数值实验验证效率与有效性 | 与既有 MFG 学习结果比界 | 未核到 |
| State-Constrained Zero-Sum Differential Games One-Sided Information | 状态约束、单边信息 | 有理论结果（未逐条核到） | 未核到 | 未核到 | §7 Conclusion and Future Work |
| Value Approximation Two-Player General-Sum Games State Constraints | HJI、值逼近 | 有逼近误差结果（未逐条核到） | 有实验（未逐条核到） | §II Related Work + 明确指出仅研究 best-response 策略及其原因 | 未核到 |
| Corrupted Learning Dynamics in Games | 遗憾界 | 有（含最优性声明） | 未核到 | 与既有学习动力学结果比 | §7 三方向 |
| Neural Stochastic Differential Games for Time-series Analysis | 随机微分博弈、fictitious play | 有收敛性分析 | 有实验（未逐条核到） | 未核到 | §6 Future Work 段 |
| Collaborative defense ... incomplete Information differential games | 不完全信息微分博弈、贝叶斯推断 | 有鞍点策略求解 | §Simulation experiment and analysis（含实验设置） | 与静态防御策略对比 | Conclusion 三条 |
