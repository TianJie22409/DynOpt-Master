# 讨论、局限、结论与体例排版细则（theory_proof_and_simulation）

## 七、讨论与局限

理论型论文在期刊版通常不单设 Discussion 大节，而由三处精密承接：结果段末的结构机理句、定理后的适用边界 Remark、以及结论段中的局限与展望。若投会议（NeurIPS / ICML / L4DC）或 ML 期刊，必须显式单列 `Limitations` 与 `Impact Statement`（证据：《State-Constrained Zero-Sum Differential Games with One-Sided Information》§7 Conclusion and Future Work 后接 Acknowledgement 与 Impact Statement）。

局限陈述五项标准内容（逐项落到数学与验证硬边界）：
1. 解概念的强弱与正则性代价：粘性解保证存在唯一性与刻划，但不自动提供 $C^1/C^2$ 光滑性；若需不连续或约束粘性解，说明比较定理对模型小扰动或边界条件的额外依赖；
2. 最强或最可能受质疑的假设条款：点名假设标号（如 `(H2)` 中的一致有界或严格正固定脉冲成本 $c_0 > 0$），交代实际含义与潜在放松方向；
3. 数值/解析验证的覆盖范围：维数、状态约束形态、样本与参数区间；
4. 尚未涵盖的模型扩张：多人非零和、不完全信息、状态硬约束、马尔可夫切换、有限燃烧或时滞耦合；
5. 坦承学界公开难题：若某类存在性仍是 open question，直接如实写出（证据：《Value Approximation for Two-Player General-Sum Differential Games with State Constraints》§II 明确指出不完全信息一般和微分博弈的值与策略存在性仍是公开问题）。

## 八、结论与 Future Work

两到三段，纯定性为主，不重复数值表（带数值仿真的论文至多回扣 1 个条件上界或精度锚点）：

1. 第 1 段（模型与解概念收束）：用 1 到 2 句简洁重述研究的系统模型、控制/博弈设定与核心解概念。
2. 第 2 段（主定理逐条回扣）：按引言贡献条目逐条对应复述已证定理（存在性、比较定理、唯一性、值存在、验证定理，或稳定性/收敛界），每条 1 句，不新增引言与正文未证主张。
3. 第 3 段（具体 Future work，2 到 4 条）：每条必须采用**“拟推广至何种数学/工程模型 + 面临哪项具体理论或计算技术障碍”**结构，三种标准排版任选其一：
   - 编号列举式（`Future work will be carried out in the following aspects: (1) ... (2) ... (3) ...`，证据：《Collaborative defense model ...》Conclusion）；
   - 自然分句列举式（`A natural next step is ... Another promising direction is ...`，证据：《Corrupted Learning Dynamics in Games》§7）；
   - `Future Work.` 独立段小标题式（证据：《Neural Stochastic Differential Games for Time-series Analysis》§6）。

## 九、体例、排版与出版商规范

1. 定理环境编号：`Definition`、`Lemma`、`Proposition`、`Theorem`、`Corollary`、`Remark` 按全文或按节统一连续编号，核心定理附带括号内联标题（如 `Theorem 4.1 (Comparison theorem)`、`Theorem 5.1 (Verification theorem)`）。
2. 假设集中引用：模型章集中定义 `(H1)-(Hk)`，后文定理只写 `Assume (H1) and (H2)`，绝不重复展开假设文本。
3. 证明体例与结符：短证明随排、长证明入附录并正文指路；QED 符号全文统一；跨页证明标注 `Proof (continued)` 且结符只出现一次。
4. 附录命名与目录：按 `Appendix A. Proof of Theorem 3.1` 写明所证对象，多附录开头附 `Contents of Appendix` 总览表。
5. 期刊与会议尾注声明：
   - 数学/Springer 期刊（AMO / JOTA / Math. Prog.，`springer_nature`）：正文末依次排 `Acknowledgements`、`Funding`、`Declarations`（含 `Conflict of interest` 与 `Data availability`；证据：《A Zero-Sum ...》P.30）；
   - SIAM（`siam`）：含 MSC 2020 代码与 `siam.bst`；
   - IEEE TAC / Automatica（`ieee_journal` / `elsevier`）：三线表无竖线，IEEE 表题置表上且 10 页硬门禁；
   - 理论顶会（`conference`，NeurIPS / ICML）：致谢后加 `Limitations` 与 `Impact Statement`（证据：《State-Constrained Zero-Sum ...》P.9），附录附目录。
6. 图题自洽性：图题必须独立可读，标明参数来源表格与对应定理/算例编号（如 `Value function for the parameters in Table II`）。
7. 精准数学引文句式：引用经典定理或工具时精确到章节或定理号（如 `By an appropriate version of Itô's formula (see, e.g., Sect. IV.45 of [10])`、`see Theorem 2.3 in [12]`，证据：《Stochastic differential games involving impulse controls》Theorem 4.2 证明）。
