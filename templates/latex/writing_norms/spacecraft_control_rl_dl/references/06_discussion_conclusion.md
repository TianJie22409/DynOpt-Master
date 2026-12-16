# 讨论、结论、图表声明与期刊/会议适配细则（spacecraft_control_rl_dl）

## 九、讨论与限制

库内航天期刊有两种合法安排（二选一，但限制必须显式落位，不可省略）：
1. 独立 Discussion 小节：用于跨算例的机理提炼、失效边界剖析与工程部署权衡，不机械重复前节表格数字；
2. 不设独立小节：将机理分析写入各结果段末，将显式限制与边界分析放在结论前的专门段落或结论中（Xu 2024、Ren 2025、Wu 2026 均属此类，P.11、p.18、p.22）。

会议或 ML 期刊版（NeurIPS / ICLR / ICML）必须设独立 `Limitations` 小节或段落。证据：《Solving Minimum-Cost Reach Avoid using Reinforcement Learning》与《Model-based Diffusion for Trajectory Optimization》的 NeurIPS checklist 中 “2. Limitations” 单列，并在正文对应小节回应（P.28、P.24）。

限制段的硬写法——写**具体物理/算法失效机制**而非谦虚套话：
- 动力学近似落点（如“仅处理理想瞬时脉冲，有限燃烧弧段与低推力连续推力需扩展”，Xu 2024 P.11）；
- 时间/动作离散化带来的分辨率损失或局部不变性范围（《Event-Based Impulsive Control ...》将不变性明确限定为 “local”）；
- 极端 OOD 工况、导航测量噪声耦合、强多体摄动或星载嵌入式量化部署尚未覆盖的边界。

## 十、结论与 Future Work

固定三段式结构，简洁克制：
1. 第 1 段（收束段，2 到 3 句）：一句话总结解决的航天控制问题与提出的核心方法框架。
2. 第 2 段（贡献回扣段）：按引言贡献条目**逐条一一对应复述**已由实验验证的结论，不遗漏、不新增引言和实验未覆盖的主张，至多保留 1 个头条锚点数字（证据：Ren 2025 结论只提 96.8% 与两阶段交接，p.18；Xu 2024 结论用一句给 “computation time reduced by at least one order of magnitude with only a 0.1% increase in fuel consumption”，P.11）。
3. 第 3 段（Future work 段，2 到 3 句）：必须采用**“将本文方法扩展至何种具体工程/物理场景 + 必须攻克哪项具体技术难点”**句式。
   - 证据：Xu 2024 “the proposed method ... will be extended to the cases of finite burn transfers using chemical propulsion, and low-thrust transfers using electric propulsion. The discretization of the control space and the approximation of the constant thrust and the continuously variable thrust with a series of parameters will be considered.”（P.11）；《A Hybrid Dynamical System Approach ...》§VII 列三条：minimum impulse bit 要求、安全约束、更复杂的编队/偏心轨道/Halo 轨道场景（P.5）。

结论章三禁：禁止引入新符号；禁止出现正文未报道的新百分比或新表格；禁止脱离实验样本域作无条件普适断言。

## 十一、图表、引用、声明与期刊/会议版适配细则

1. 图表配比：航天期刊（Acta Astronautica / ASR / AST）通常 8 到 20 图、1 到 6 表；控制期刊（IEEE TAC / TAES / JGCD）6 到 12 图、2 到 5 表；方法会议（NeurIPS / ICLR / ICML）6 到 10 图，超参表与完整算力表进附录。
2. 单位与符号：所有物理量带标准 SI 单位（km、m/s、s、h、N、kg）；无量纲算例必给 $T$、$\Delta t$、脉冲上限的物理折算；符号首次出现即时定义，跨节复用同一符号严禁改义（如折扣因子 $\gamma$ 与衰减率 $\beta$ 的关系在一处说死）。
3. 参考文献体量：航天期刊 40 到 60 条（Xu 2024 约 50 条），方法会议 30 到 60 条（综述或长文如 Ren 2025 可至 80-110 条）；所有 `\cite{}` 必须经本地 RAG 或 `verify_citation_doi` 核验真实存在。
4. 出版商体裁声明映射：
   - Elsevier（`elsevier`，含 Acta Astronautica / ASR / AST）：`frontmatter`（Highlights + Keywords）+ 末节必齐 `CRediT authorship contribution statement`、`Declaration of competing interest`、`Data availability`、`Acknowledgments`（含基金号；证据：Xu 2024 P.11）；
   - IEEE 期刊（`ieee_journal`，含 TAC / TAES）：10 页双栏硬门禁、`\IEEEPARstart` 首字下沉、图题置图下（`Fig. 1.`）、表题置表上大写罗马数字（`TABLE I`）、无竖线 `booktabs` 三线表；
   - 方法顶会（`conference`，NeurIPS / ICLR / ICML）：8 页正文硬门禁、独立 `Limitations` 段、Claims 与 Limitations 自查回应、附录补全超参表与 `Compute Resources`（CPU/GPU 型号、显存、内存、单次与总训练时长；证据：《Learning When to Act》Appendix C 与 Appendix D，i9-13900KF + RTX 4090 24 GB + 64 GB RAM，P.15）。
5. 排版硬规：一律 `booktabs` 三线表禁竖线；公式连续编号；伪代码统一缩进；图内字号与正文一致（不低于 8 pt）；严禁靠改字号/改边距/负 `\vspace` 压页。
