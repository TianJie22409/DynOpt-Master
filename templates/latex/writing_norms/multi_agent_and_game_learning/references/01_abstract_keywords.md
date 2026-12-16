# 摘要与关键词细则（multi_agent_and_game_learning）

## 一、四件套摘要骨架（160 到 240 词，单段 4 到 5 句）

第八类论文的摘要必须一次说清四件事，缺一不可：
1. 第 1 句（多主体设定）：点明多智能体协作、竞争或混合博弈场景（如大规模无人机协同追逃、混合离散-连续多智能体控制、多主体编队或零和/一般和马尔可夫博弈）。
2. 第 2 句（动作空间或信息结构挑战）：精确指出核心结构痛点——如联合动作空间维度随智能体数指数膨胀、离散-连续混合动作耦合、部分可观测下环境非平稳性或去中心化执行通信受限。
3. 第 3 句（本文方法与交互机制）：点明核心交互架构（如集中训练分布执行值分解、顺序多智能体更新、共识推理层级策略、参数化混合联合 Critic 或对手池自博弈机制）。
4. 第 4 句（量化胜率或回报锚点）：给出 1 个经多随机种子核验的量化结果——如对抗胜率/抓捕成功率提升幅度、平均团队回报增幅或可扩展智能体数量规模（例如 `"Across multi-agent hybrid-action and pursuit-evasion suites with up to 20 agents, our framework achieves an 89.5% capture win rate and improves mean episode return by 24.3% over strong CTDE baselines"`）。

## 二、硬性红线

1. 不给网络细节与超参：隐藏层维度、通信头数、学习率、batch size 或 $\varepsilon$-greedy 退火步数一律不放摘要。
2. 零公式与零未定义符号：禁止在摘要中出现 `$A = \prod_i A_i$`、`$Q(s,k,x_k)$` 等数学公式与裸符号。
3. 零文献引用：严禁在摘要中出现 `\cite{...}`。
4. 严禁回避多主体规模与指标口径：量化的胜率或回报锚点必须与实验主表真值严格吻合。

## 三、关键词建议

给出 5 到 7 个精准检索词，例如：`Multi-agent reinforcement learning; Centralized training with decentralized execution; Hybrid action spaces; Markov games; Pursuit-evasion; Self-play`。
