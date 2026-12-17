# 维度 5：写作细节、英文语法（G1–G7）、LaTeX（L1–L12）、图件与静默门禁（L3）

## 1. 段落与节级写作细节
- **节首导读（Leading Text）**：每节与小节开头用 1–2 句点明本节目标、结构预览与承上关系，避免一上来直接堆公式或段落。
- **段落纪律**：每段首句必须是主题句（Topic Sentence），单段只讲一个主题（通常 3–8 句、不超 10 行），过长拆分、2 句孤立段并入邻段。
- **图表读数句**：每张图/表在正文首次引用处须有结构特征读数句（点明核心量化规律与物理解释），严禁只写“如图 3 所示，效果优异”。
- **摘要结构**：规范覆盖 5 要素——研究对象（What）、重要性（Why）、现有痛点（Challenges）、核心方法（How）、最硬理论/实验结果（Results）。

## 2. 非母语英文语法核查规则（发现语法问题须标注 `G1–G7`）
- **`G1` 冠词（Articles）**：单数可数名词特指/泛指须配 `a/an/the`（如 `We propose novel method` → `We propose a novel method`）。
- **`G2` 主谓一致（Subject-Verb Agreement）**：第三人称单数主语配单数动词（`The method predicts...` 而非 `The method predict...`）。
- **`G3` 分节时态统一（Tense Consistency）**：
  - Abstract / Methodology / 正文论断：一般现在时；
  - Experiments / Related Work 既有工作：一般过去时；
  - Conclusion 成果总结：现在完成时（`We have shown...`）。
  - 同一段内禁无故混用时态。
- **`G4` 长难句与逗号拼接（Sentence Complexity / Comma Splice）**：一句一核心意思；禁两个独立子句仅用逗号连接；超长句在自然边界拆分为短句（可用 `Specifically,` / `In particular,` 衔接）。
- **`G5` `that` vs `which`**：限定性定语从句用 `that`（无逗号），非限定性补充说明用 `, which ...`。
- **`G6` 过度被动语态（Passive Overuse）**：优先主动语态交代主体（`We evaluate...` 优于连篇 `It was evaluated...`）。
- **`G7` 中式直译（Chinglish）**：排查典型中式直译（如 `have a great improvement`、`do an experiment`、`very obviously`、`with the rapid development of...` 陈词滥调、冗余 `in order to` / `the reason why ... is because`）。

## 3. LaTeX 机械格式细则（标注 `L1–L12`，配合 `audit_manuscript_pdf`）
- **`L1`–`L3` 标号与引用**：`\label{...}` 统一用前缀与下划线（如 `sec:`、`eq:`、`fig:`、`tab:`、`ass:`），禁空格；杜绝 `??` / `[?]` 断链。
- **`L4`–`L5` 非断行波浪号**：引用文献与交叉引用必须加 `~`（如 `ResNet~\cite{...}`、`Figure~\ref{...}`、`Section~\ref{...}`、`Eq.~\eqref{...}`）。
- **`L6`–`L9` 图表规范**：每张图表必有自洽题注；默认置顶 `[t!]` 或置底 `[b!]`；终稿图件用矢量（PDF/EPS/SVG）禁位图截图；先在正文引用再出现图表；采用 `booktabs` 三线表禁竖线。
- **`L10`–`L11` 公式编号纪律**：**每一条带编号的公式正文至少被引用一次**，未引用的公式应改为 `equation*` / `align*`；长公式用 `align`/`multline` 分行，禁 `\resizebox` 强缩公式。
- **`L12` 引号与页限**：英文引号用 `` ``...'' `` 和 `` `...' ``，禁直引号 `"`；严守目标刊会页数上限且禁篡改字号/页边距/堆负 `\vspace`。

## 4. 视觉图件审计（对齐卡 `F01` + `audit_nature_figure` + `audit_framework_pptx`）
- 矢量清晰（高倍率放大不糊）、缩放后实际字号 $\ge 5\text{ pt}$、无文字遮挡与轴标重叠；
- 色盲安全色板 + **颜色与线型/标记双重编码**（黑白打印也能分辨各曲线）；
- 坐标轴变量名与 SI 单位齐全；多子图横纵坐标或色条刻度一致可比；
- 图注独立可读：**第一句点明核心发现**，完整标注样本/种子数 $N$ 与误差棒定义（`SD` / `SEM` / `95% CI`）；
- 方法框架图中的模块名称与正文章节标题一一对应。

## 5. AI 腔禁词与英文破折号扫描口径
- **Mode A（自稿内审）**：通过 `audit_manuscript_review_checks` 或全文分块对全稿执行完整扫描（非抽样）：
  - 高频 AI 腔禁词：`innovative`, `pioneering`, `revolutionary paradigm`, `transformative framework`, `superior`, `surpass`, `excel`, `remarkable`, `unprecedented`, `breakthrough performance`, `general-purpose`, `is capable of`, `notably`, `yielding`, `at its essence`, `encompass`, `differentiate`, `reveal`, `underscore`, `pave the way for`, `highlight the potential of`, `profound challenges`, `stems from`, `rigid`, `impede`, `delve`, `tapestry`, `realm`, `leverage`（作为空泛修饰时）；全文出现 $\ge 3$ 次升格 `MAJOR`；
  - 英文破折号 `—` / `---` 作句间连接滥用（Mode A 出现多处标 `MAJOR`，建议改用逗号/从句/冒号/括号）。
- **Mode B（外部审稿）**：仅当泛滥到明显损害学术严谨性或可读性时作 `MINOR` 提醒，不按内部禁词表教条扣分。

## 6. 静默自检门禁（Silent Integrity Gate）
输出最终审稿报告前，**内部静默逐条核验，绝不打印“自检通过”等仪式废话**：
1. 每条缺陷都引用了稿件真实原句/公式号/图表号/行号，无空泛指责；
2. 每条 `CRITICAL` 都给出了具体可执行的修改方案（非“整节重写”）；
3. 零编造原句、零编造漏引文献；
4. 严重度遵循分级定义，无审美偏好滥标 `CRITICAL`；
5. 语法类 Finding 均附带 `G1–G7` 编号，LaTeX 类附带 `L1–L12` 编号；
6. Mode A 禁词扫描已覆盖全文（长稿写明分块覆盖范围）；
7. 最终总分/录用建议与 `CRITICAL + MAJOR` 数量严格自洽。
