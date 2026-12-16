# 多主体方法、信息流框架图与伪代码细则（multi_agent_and_game_learning）

## 一、唯一多主体网络分工与信息流总框架图（必给）

第 4 节开头必须放置一张清晰的跨栏架构图（`figure*`），用明确虚线框严格切分 **Centralized Training（左侧/上方）** 与 **Decentralized Execution（右侧/下方）** 两大区域，标出以下信息流箭头并在正文逐块解释：
1. 每个智能体局部观测 $o_i$（或历史 $\tau_i$）进入个体编码器/策略头与动作参数映射 $\mu_{k_i}$；
2. 若有通信或共识推理模块（如去中心化共识推理、图注意力通信），标出邻域消息聚合节点与输出维度；
3. 训练侧集中 Critic / 混合网络（Mixing Network / Hypernetwork）如何接收全局状态 $s$ 与联合动作 $(\mathbf{k}, \mathbf{x}_{\mathbf{k}})$ 并回传梯度至个体网络；
4. 若为对抗博弈，标出双方策略网络与对手池/自博弈采样回路。

## 二、核心交互机制公式化

按本文机制类型给出完整、可直接编码复现的数学式：
1. 值分解/CTDE 机制：写出单调混合约束（如 IGM 条件 $\arg\max_{\mathbf{a}} Q_{\text{tot}}(s,\mathbf{a}) = (\arg\max_{a_1} Q_1,\dots,\arg\max_{a_N} Q_N)$）或集中多主体策略梯度公式；
2. 顺序更新机制（Sequential MARL）：写出按排列顺序逐智能体优势分解与单调改进更新目标；
3. 层级与共识推理机制（Hierarchical / Consensus MARL）：清晰写出高层子目标/角色分配策略与底层连续控制执行器的时间尺度耦合关系及共识更新式。

## 三、完整伪代码与探索/博弈更新流程（层级或对抗必给）

1. 当算法含层级分工、角色切换、混合动作交替更新或对抗自博弈时，必须给出 `Algorithm 1` 完整伪代码。
2. 库内标杆范例（《Pursuit and Evasion Strategy of a Differential Game Based on Deep Reinforcement Learning》§5.2.3）：
   - 先讲清网络模型结构与 $\varepsilon$-greedy 探索衰减机制；
   - 紧接用 `Algorithm 1` 完整呈现 Deep Q-learning Network 的经验回放、目标网络同步、双方交互采样与训练循环，做到训练流程与探索机制一目了然。

## 四、收敛或样本复杂度结论的强假设声明（如适用）

若方法章给出多智能体收敛性、策略改进或样本复杂度定理，必须显式单列其依赖的假设，因为多智能体情形下收敛保证往往比单智能体强得多（例如全合作共享奖励、精确集中状态、表格/线性函数逼近、或对对手策略变化速率的限制）。若本文属于以“贡献条目 + 样本复杂度上界”为主体的理论型多智能体论文（如《Breaking the Curse of Multiagency》），直接按第七类 `learning_theory_and_online_learning` 体例组织定理、上下界紧性与目录化附录。
