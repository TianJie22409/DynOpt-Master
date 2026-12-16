# 理论论文摘要、关键词与 MSC 细则（theory_proof_and_simulation）

## 二、摘要

四到六句，约 180 到 250 词，无公式（严禁出现复杂算式或未定义符号），允许出现解概念与算子学名，不摆数值表：

1. 第 1 句（数学对象与系统类）：点明动力系统类型（确定性/随机/混合/切换/时滞）、控制与博弈结构（双人零和/非零和/脉冲-连续混合/脉冲-停时）与时域（有限/无限）。
2. 第 2 句（已有结果的理论短板）：必须精确指认到**“既有假设过强、经典解/经典 QVI 失效、或模型未覆盖某耦合机制”**这一技术层面，绝不写空泛的“研究较少”。
3. 第 3 句（模型与新解概念/新算子）：起手式 `In this paper, we formulate / investigate ...`，点出建立的数学模型及采用的新解概念或新工具（如不连续粘性解、约束粘性解、新算子定义的 HJBI-QVI、事件触发 ADP 或 LMI 稳定条件）。
4. 第 4 句（主定理链条类型）：明确点名建立了哪些定理——存在性（existence）、比较定理（comparison theorem）、唯一性（uniqueness）、博弈值存在（existence of the value）、验证定理（verification theorem）、稳定性/不变性、或收敛性与复杂度速率。
5. 第 5 句（若有解析算例或数值仿真）：用 1 句交代验证方式与验证对象（如构造显式可解脉冲-停时算例核验验证定理，或通过数值算例验证理论可行上界与策略结构）。
6. 第 6 句（意义与适用边界）：点出理论推广价值或适用范围。

定量程度与关键词体例：
- 摘要以定性说明定理类型与解概念为主；具体收敛率/样本复杂度阶（如 $\tilde{O}(1/\epsilon^6)$ 环境交互量）通常放在引言贡献条目里给，不在摘要主体堆砌（证据：《Finite-Sample Convergence Bounds for Trust Region Policy Optimization in Mean Field Games》）；带数值仿真的论文可在摘要点出至多 1 个核心条件上界或性能量级，绝不罗列表格数字。
- 关键词行按数学与控制期刊体例写，逗号分隔，必含**模型词 + 方法词 + 解概念词**（纯数学刊如 AMO / SICON 同时补齐 MSC 2020 分类号，如 `49N70, 49L25, 91A23, 93C30`）。证据：《Stochastic differential games involving impulse controls》P.1 的 “Keywords and phrases. Stochastic differential game, impulse control, quasi-variational inequalities, viscosity solution.”

正反例核对：
- 坏写法（禁止）：“Few studies have considered impulse games. In this paper we prove some theorems and run simulations showing good performance.”（短板空泛、未点名解概念与定理链条）
- 好写法（对标）：“... However, when both players exert impulse controls, the value function generally fails to be the unique viscosity solution of the classic HJBI-QVI. In this paper, we introduce a modified HJBI-QVI via a directional impulse operator, establish a comparison theorem under mild growth hypotheses, prove existence and uniqueness of the value function, and derive a verification theorem synthesizing optimal impulse strategies.”
