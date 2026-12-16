# DynOpt-Master 垂直科研 Agent Harness 架构与操作说明文档

本文档面向项目维护者与日常使用者，系统说明 DynOpt-Master 垂直科研领域 Agent Harness（智能体驾驭框架）及其独立工作台外壳的整体架构、每个核心板块的搭建方式与代码落点，以及从启动部署到高频科研场景的完整操作指南。

当前版本状态：核心 Harness 内核（`dynopt/`）、强解耦工作台外壳（`app/` + `frontend/`）与 60 题评测基准（Eval Harness）三阶段全部完成并持续精进，内置 7 人科研智能体编排团队、10 套白盒科学求解模板、14 类国际出版商官方原版 LaTeX 模板、8 大类论文写作规范技能包、引文配额与 BibTeX 硬门禁、内置渐进式 Nature-Figure 数据可视化技能包、iOS 晴空冰川蓝液态玻璃 Web 科研工作台、左下角 `+` 外部 MCP 按需开关与计划/目标模式、标准 stdio MCP 服务端（`dynopt/mcp_server.py`）以及 Cherry Studio OpenAI 兼容网关，全库 171 项零 Token 自动化测试 100% 通过。

---

## 一、Harness 定位与总体架构

### 1.1 为什么是垂直科研 Agent Harness（定位、六大支柱与工程边界）

DynOpt-Master 并不是单一的聊天套壳，而是一套面向动态优化与前沿控制领域的**垂直科研 Agent Harness（Domain-Specific Scientific Agent Harness）**，完整覆盖 ODE 最优控制、脉冲与冲量控制、微分博弈（零和/非零和）、PDE 边界控制、随机 BSDE/SHJB、平均场博弈（MFG/MFC）、强化学习控制以及物理信息神经算子（PINN/FNO/DeepONet/PIOL）。

从工程形态上看，整个仓库清晰拆分为三层解耦资产：
- **核心科研 Agent Harness 内核（`dynopt/`）**：把大模型包裹在确定性的运行循环、上下文治理、工具与沙盒隔离、权限护栏、科学校验自修与轨迹追踪体系之中；
- **强解耦交互外壳（`app/` + `frontend/` + `main.py`）**：独立于 Harness 内核的 Web 科研工作台、CLI、OpenAI `/v1` 网关及对外 `stdio` MCP 服务端，可随时替换或无头运行；
- **评测与回归体系（Eval Harness：`benchmark/` + `eval/` + `tests/`）**：自带 60 题多领域基准、权威数学/物理锚点、E0–E6 错误归因与 4 组组件消融实验。

作为严格意义上的垂直科研 Agent Harness，内核 `dynopt/` 完整具备六大工程支柱：
1. **模型无关适配与协议兼容（Model-Agnostic Adapter）**：统一屏蔽各厂商流式推理字段、JSON Schema 严格度与双协议差异，支持跨模型无缝切换与横向对比；
2. **运行驾驭与上下文治理（Execution & Context Harness）**：具备分段无感续跑、按真实窗口触发的轮次级安全压缩、死循环/连错熔断、截断自愈、运行中 `after_turn` 无损并入与计划/目标执行模式；
3. **工具编排、渐进式技能与执行沙盒（Tool, Skill & Sandbox Harness）**：按角色精准挂载/裁剪工具集，对 15 章数学约定、8 类写作规范与 Nature-Figure 绘图技能实施四层渐进按需披露，并在 AST 守卫的本地 CUDA 沙盒中执行白盒模板；
4. **权限治理与科学护栏（Permission & Guardrail Harness）**：提供四档本地权限（`Request Review` / `Default` / `Auto` / `Turbo`）、高危异步 HITL 审批、算力/写保护工具护栏与输出防数值编造护栏；
5. **确定性科学验证与自修复闭环（Verification & Self-Repair Harness）**：脱离模型主观自评，用纯 Python 数学/物理六维校验器、OOXML 框架图审计、Nature-Figure 几何字号碰撞审计与 LaTeX 四重成稿/引文配额硬门禁驱动自动诊断修复；
6. **全链路可观测性与评测基准（Observability & Eval Harness）**：本地 JSONL 轨迹全量脱敏落盘，配合 60 题 DynOpt-Bench v1 实现分层解耦评测、自修复增益量化与组件消融。

**客观工程边界说明**：
- 为了在 Windows 本机直通 RTX 5060 Ti CUDA 算力与本地 TeX Live 2026 / PowerPoint COM，默认执行沙盒采用「AST 静态白名单 + 栈感知 Path Jail + 子进程树超时强杀」的本地进程级隔离（同时在 `dynopt/sandbox/` 保留 `SandboxBackend` 抽象以便扩展容器后端），而非 Docker/MicroVM 级强虚拟化隔离；
- 底层 Agent 循环依托 `openai-agents` SDK 并在此之上构建完整的稳态驾驭层与确定性状态机，属于面向垂直科研场景的工程化 Harness 实现。

系统在工程搭建上严格遵守三条底层铁律：

1. Harness 内核与交互外壳强解耦：`dynopt/` 为纯 Python 垂直科研 Agent Harness 内核，严禁导入任何 FastAPI、HTTP 或 Web 依赖（由 `tests/test_shell.py` 中的 AST 扫描测试强制守护）；`app/` 是独立 Web 网关与持久化外壳，CLI（`main.py`）、Web 前端（`frontend/`）与 Cherry Studio 均消费同一套 `StreamEvent` 事件协议，`dynopt/mcp_server.py` 则可将同一科研底座以标准 stdio MCP 暴露给外部主控代理。
2. 确定性科学底座优先：数学方程由 SymPy 符号推演，数值求解跑在受 AST 约束的本机 CUDA 沙盒与白盒模板中，物理/博弈残差、Nature-Figure 图件、PPTX 框架图布局、LaTeX 排版与引文配额全部由确定性 Python 校验器把关，模型不得凭空编造实验数值或幽灵参考文献。
3. 全厂商模型原生兼容：所有 `FunctionTool` 统一设置 `strict_json_schema=False` 且使用纯英文 ASCII 命名，所有外部 MCP 统一配置 `convert_schemas_to_strict=False`，底层同时适配 Chat Completions 与 Responses 双协议，确保 MiniMax、DeepSeek、智谱 GLM、Gemini、Claude、OpenAI 与本地 Ollama 均可稳定接入同一套 Harness。

### 1.2 分层架构总览

```mermaid
flowchart TB
    subgraph UI["表现与多端接入层"]
        WUI["React 19 + Vite 6 液态玻璃 Web 工作台 (frontend/ -> static/dist/)"]
        CLI["命令行科研终端 (main.py / prompt_toolkit)"]
        CS["Cherry Studio / Open WebUI (OpenAI 兼容 /v1 接口)"]
        EXTMCP["外部主控代理如 Antigravity (stdio MCP: dynopt/mcp_server.py)"]
    end

    subgraph SHELL["独立 Web 外壳与持久化层 (app/)"]
        API["FastAPI 路由网关 (127.0.0.1:8002): chats / inject / cancel / approvals / models / workspace / knowledge / dashboard"]
        DB["SQLite WAL 持久化 (data/app.sqlite): 用户鉴权 / 多会话无损历史 / 模型配置 / 项目权限"]
    end

    subgraph RUNTIME["运行驾驭层 / Execution Harness (dynopt/)"]
        RUN["stream_agent_turn 驾驭引擎 (runner.py): 分段续跑 / 安全压缩 / 熔断 / 无损并入 after_turn / Plan & Goal 模式"]
        WF["确定性五阶段科研状态机 (workflow.py): /solve 建模->路由->求解->校验自修->出图"]
        ST["共享实验白板 RunState (context.py) + 权限护栏 (hitl/ & guardrails/) + 去 AI 味过滤 (streaming.py)"]
    end

    subgraph TEAM["7 人垂直科研编排团队 (dynopt/agents/)"]
        CO["Coordinator 总控主管 (32 工具)"]
        FM["Formulator 理论建模 (10 工具)"]
        SV["Solver 白盒求解 (4 工具)"]
        AN["Analyst 分析绘图 (10 工具)"]
        DG["Debugger 排障修复 (16 工具)"]
        IL["Illustrator 绘图与框架图 (18 工具)"]
        PW["PaperWriter 论文写作与引用 (34 工具)"]
    end

    subgraph BASE["确定性工具、沙盒与验证底座 (Tool & Verification Harness)"]
        RAG["本地文献 RAG + 联网学术检索 + 按需 arXiv/Lacuna MCP"]
        MATH["15 章统一数学约定 + SymPy 符号引擎"]
        SBX["10 套白盒模板 + AST 守卫 CUDA 沙盒 + 六维确定性校验"]
        PUB["Nature-Figure 控制绘图 + PPTX 框架图 + 14 出版社 LaTeX + 8 类写作规范 + 引文硬门禁"]
        ENG["原子工作区读写 + 本地文件只读 + 长期记忆 + 170+ 本地技能 + 外接插件 + JSONL 追踪"]
    end

    subgraph EVAL["评测与回归层 / Eval Harness (benchmark/ & eval/ & tests/)"]
        EV["DynOpt-Bench v1 (60 题与锚点) + 分层/消融/E0-E6 归因 + 171 项零 Token 回归测试"]
    end

    WUI --> API
    CS --> API
    API --> DB
    API --> RUN
    API --> WF
    CLI --> RUN
    CLI --> WF
    EXTMCP --> BASE
    EV --> WF
    RUN --> ST
    WF --> ST
    RUN --> CO
    WF --> CO
    CO -->|as_tool 派单| FM
    CO -->|as_tool 派单| SV
    CO -->|as_tool 派单| AN
    CO <-->|双向 handoff| DG
    CO <-->|双向 handoff| IL
    CO <-->|双向 handoff| PW
    TEAM --> RAG
    TEAM --> MATH
    TEAM --> SBX
    TEAM --> PUB
    TEAM --> ENG
```

### 1.3 仓库目录地图

| 目录 / 文件 | 职责定位 |
| :--- | :--- |
| `dynopt/` | 核心科研 Agent Harness 内核（零 Web 依赖），含 7 人团队、流式驾驭引擎、五阶段状态机、RAG、长期记忆、CUDA 沙盒、六维校验器、护栏、四档 HITL、MCP 客户端与 stdio 服务端（`mcp_server.py`）、技能与插件加载器 |
| `app/` | FastAPI 独立 Web 工作台外壳（默认监听 `127.0.0.1:8002`），含 SQLite 持久化、SSE 流、无损 `/inject` 注入、模型调配、工作区/终端/内置浏览器与 OpenAI `/v1` 网关 |
| `frontend/` | React 19 + TypeScript + Tailwind CSS v4 + Motion 前端源码，构建产物输出至 `static/dist/` |
| `static/` | 静态资源目录，含 `static/dist/` 编译包与离线 KaTeX 字体/样式（`static/vendor/katex/`） |
| `templates/` | 10 套白盒数值求解模板（`tpl_*.py`）、内置渐进式 Nature-Figure 技能包（`templates/figures/nature_figure/`）、14 套国际出版商官方 LaTeX 模板（`templates/latex/`）与 8 大类论文写作规范技能包（`templates/latex/writing_norms/`） |
| `docs/MATH_CONVENTIONS.md` | 15 章统一数学约定与符号根基文档（支持按章渐进读取） |
| `data/` | 本地运行时数据目录，含文献原件 `papers/`、向量与全文库 `knowledge.sqlite`、Web 数据库 `app.sqlite`、长期记忆 `research_memory.sqlite`、上传图片与本地轨迹 `traces/` |
| `runs/` | 未挂载外部项目目录时的默认实验沙盒、图表、框架图与论文输出目录 |
| `benchmark/` 与 `eval/` | Eval Harness：DynOpt-Bench v1（60 题 + 60 份权威验证锚点）与多模型横评/消融/雷达报告生成脚本 |
| `tests/` | 171 项零 Token 自动化回归测试套件，覆盖 Harness 内核、沙盒、校验、Nature-Figure 绘图、14 类 LaTeX 实编、引文门禁、stdio MCP 服务端、Web SSE 与前端产物 |
| `start.bat` / `test.bat` / `main.py` | 一键启动 Web 工作台外壳脚本、一键运行全库测试脚本与命令行 CLI 入口 |
| `mcp_servers.json` / `external_plugins.json` | 外部 MCP 服务配置（arXiv stdio + Lacuna Streamable HTTP）与外接 Agent 插件注册表 |

---

## 二、Harness 各核心板块的搭建原理与代码落点

### 板块 1：模型无关适配层（Model-Agnostic Adapter）、三层配置与官方能力画像

核心文件：`dynopt/config.py`、`dynopt/llm.py`、`app/model_catalog.py`、`app/routers/models.py`

1. 三层优先级 `.env` 加载：在 `dynopt/config.py` 中，配置按「操作系统环境变量 > 项目根目录 `.env` > 共享 `AGENT_ENV_FILE`」的顺序回退加载；所有密钥在 `repr()` 与安全摘要中自动掩码脱敏，绝不打印明文。
2. 弹性多模型适配器：`dynopt/llm.py` 实现 `ResilientChatCompletionsModel` 与 `build_llm_model`，统一处理流式思考字段（`reasoning_content` / `reasoning`）、OpenAI o1/o3/o4/gpt-5 的 `max_completion_tokens` 转换以及瞬时断流重试，且强制关闭 OpenAI 云端 Tracing 上报。
3. 厂商官方能力画像与精确路由：`app/model_catalog.py` 按官方规格维护 MiniMax、DeepSeek、OpenAI、Anthropic、Google Gemini、智谱 GLM、豆包、硅基流动与 Ollama 的思考强度档位、上下文窗口选项（支持 `128K` / `200K` / `1M` 等 K/M 单位）与协议兼容矩阵。
   - 对仅支持 Chat Completions 的端点，即便误选 Responses 协议也会自动回退并给出协议兼容提示；
   - 选择 `.env` 内核默认模型时前端显式传递哨兵 `"__kernel__"`，防止被数据库中设置为默认的自定义模型静默劫持；指定不存在的 `model_config_id` 时直接返回 HTTP 404，绝不静默误调其他计费模型。

---

### 板块 2：7 人科研智能体编排拓扑与共享实验白板（Agent Orchestration & RunState）

核心文件：`dynopt/agents/`（8 个模块）、`dynopt/context.py`

团队采用「总控主管 + 派单汇总（`as_tool`）+ 深度接管（双向 `handoff`）+ 共享白板（`RunState`）」混合拓扑：

| 专家角色 | 代码文件 | 挂载工具数 | 协作方式 | 核心职责 |
| :--- | :--- | :---: | :--- | :--- |
| Coordinator（总控主管） | `dynopt/agents/coordinator.py` | 32 | 入口总控，自动注入高优长期记忆 | 统筹科研任务、快速 SymPy 推导、文献/联网检索、工作区代码读写、本地技能与外接插件调度、任务清单与交互选项卡 |
| Formulator（理论建模专员） | `dynopt/agents/formulator.py` | 10 | `call_formulator`（`as_tool`） | 按 15 章统一数学约定建模，查本地库，调用 SymPy 推导哈密顿量/伴随/Riccati/HJB-FPK 并核验符号一致性，写入白板 |
| Solver（白盒数值求解专员） | `dynopt/agents/solver.py` | 4 | `call_solver`（`as_tool`） | 选用 10 套白盒模板在 CUDA 沙盒执行求解，强制输出 `solution_artifact.npz` 与 `metrics.json` |
| Analyst（分析与出图专员） | `dynopt/agents/analyst.py` | 10 | `call_analyst`（`as_tool`） | 基于校验产物与内置 Nature-Figure 技能包产出实验曲线图、统计分析与可溯源结论，受 OutputGuardrail 保护 |
| Debugger（诊断与修复专员） | `dynopt/agents/debugger.py` | 16 | 双向 `handoff` | 针对 E1–E6 校验失败或沙盒报错进行定位修复、工作区改码复测，并将有效排障经验沉淀为排障卡 |
| Illustrator（绘图与框架图专员） | `dynopt/agents/illustrator.py` | 18 | 双向 `handoff` | 负责内置 Nature-Figure 风格出版级控制曲线图（状态轨迹/脉冲控制/控制轨迹/多面板，含确定性字号碰撞审计）与顶刊可编辑 `.pptx` 方法框架图（OMML 公式 + 深度审计） |
| PaperWriter（论文撰写与排版专员） | `dynopt/agents/paper_writer.py` | 34 | 双向 `handoff` + 按需外部 MCP | 负责 14 套官方 LaTeX 排版、8 大类写作规范四层渐进加载、本地库优先+多源联网引用治理、全 BibTeX 管理、四重成稿审计与 arXiv 打包 |

共享实验白板 `RunState`（`dynopt/context.py`）贯穿整轮会话，统一记录 `run_id`、当前阶段、激活专员、执行模式（`standard`/`plan`/`goal`）、启用 MCP 集合、激活写作规范与已读章节、已读 Nature-Figure 指南、数学模型草稿、符号推导结果、校验报告、图表路径、框架图路径、论文工程路径与实时任务步骤，并通过 `compact_summary()` 持久化到 SQLite，刷新页面后状态零丢失。

---

### 板块 3：运行驾驭引擎（Execution Harness）：统一流式、五阶段闭环与无损并入

核心文件：`dynopt/runner.py`、`dynopt/workflow.py`、`dynopt/streaming.py`、`dynopt/context_compact/compactor.py`

1. 统一事件协议与自然中文流式过滤：`dynopt/runner.py` 定义标准 `StreamEvent`（含 `thinking`、`stage_change`、`task_list`、`agent_handoff`、`tool_call`、`tool_result`、`guardrail`、`approval_required`、`user_options_required`、`user_options_resolved`、`user_injected`、`text_delta`、`cancelled`、`error`、`done`）。`dynopt/streaming.py` 中的 `HumanStyleStreamFilter` 在流式逐字输出时实时剥离模板化 AI 腔与多余装饰符号，同时严格保护 fenced 代码块、行内/块级 LaTeX 公式、Markdown 链接，并自动将文献标识转换为中文书名号《论文标题》。
2. 长任务稳态驾驭与自愈机制（`stream_agent_turn`）：
   - 分段无感自动续跑与执行模式切换：单轮默认总步数预算 200 步（支持 `DYNOPT_MAX_TURNS` 配置 10–500 步；目标模式 `goal` 自动升至 320 步与 5 轮排障；计划模式 `plan` 硬屏蔽全部写入/执行工具仅做只读调研与方案规划），每执行满 40 步自动检查上下文长度并按需触发段间安全压缩，随后无感续跑下一段；真正耗尽总步数时关闭工具做无损阶段总结并保留全部历史，回复「继续」即可断点续跑。
   - 安全上下文压缩（`compactor.py`）：按当前选中模型的真实上下文窗口换算字符阈值，复用当前对话实际绑定的模型和客户端（绝不串调 `.env` 默认模型），压缩旧轮次时保证 `function_call` 与 `function_call_output` 成对留存，杜绝孤立工具项引发 HTTP 400。
   - 死循环与连续报错熔断（`_ToolLoopGuard`）：相同工具+参数连续重复 3 次、窗口内重复 4 次或连续报错 5 次时先纠偏换思路，仍卡死则平滑收尾；缺失工具名（如 HITL 恢复）绝不误触发熔断。
   - 空思考与截断自愈：遇到思考耗尽输出上限（`finish_reason='length'`）或仅思考未吐正文时，自动降档思考强度（同时避开不支持 `medium` 的模型）并放大 `max_tokens` 无损续跑；启用 `tool_not_found_behavior="return_error_to_model"` 防止跨专员误调工具崩溃。
3. 运行中无损并入新问题（新老问题全部执行）：
   - 当智能体正在思考或执行工具时，点击排队区的「立即插入」调用 `POST /api/chats/{chat_id}/inject`，将新问题写入该会话的 `inject_queue`，绝不触发 `/cancel` 强杀。
   - `stream_agent_turn` 监听到注入后调用 SDK 原生 `streamed.cancel(mode="after_turn")`，耐心等待当前思考和全部工具调用安全执行完毕，100% 保留老问题上下文、工具输出与当前专员，再把新问题附带「严禁打断、覆盖或放弃原问题，新老一并完整完成」指令追加进历史继续运行；同时在 `app/routers/chats.py` 中对五阶段 `solve` 模式和收尾瞬间做了零竞态顺接补跑与 SQLite 按序落盘，确保刷新回放与实时界面完全一致。
4. 确定性五阶段科研闭环（`dynopt/workflow.py`，`/solve` 触发）：
   - 阶段 1：Formulator 检索文献并调用 SymPy 推导与核验公式；
   - 阶段 2：确定性范式路由器按物理关键词匹配最优白盒求解路线（覆盖 L1–L7 全部范式）；
   - 阶段 3：Solver 适配白盒模板在 CUDA 沙盒产出标准三件套；
   - 阶段 4：确定性六维硬校验器验收；不通过则按错误类别 E1–E6 自动移交 Debugger 修复并复验（默认最多 3 轮，目标模式最多 5 轮，仍未通过则诚实汇报卡点，绝不编造成功）；
   - 阶段 5：校验全绿后调用 Analyst 出图并生成带数字溯源的科研报告。

---

### 板块 4：知识与检索底座（Retrieval & MCP Harness）：本地 RAG、联网检索与双向 MCP

核心文件：`dynopt/knowledge/`、`dynopt/tools/academic.py`、`dynopt/tools/web.py`、`dynopt/mcp_client/`、`dynopt/mcp_server.py`

1. 本地文献 RAG 引擎：
   - 解析与切块（`parsers.py`、`chunking.py`）：支持 PDF、`.tex`、`.md` 与排障经验卡，按章节语义切块并保留页码与章节名；PDF 上传与同步支持自动提取真实论文标题并以空格命名（去下划线）。
   - 去重与零成本重定位（`store.py`、`retrieval.py`）：基于文件内容 SHA-256 哈希做跨文件名去重，文件改名或移动后自动原地更新元数据不重算向量；默认结合 SQLite FTS5 关键词召回与 BGE-M3 向量召回（及可选 Rerank）做混合排序，引用统一输出中文书名号《论文标题》。
2. 实时联网与多源学术检索：
   - `web_search`（`web.py`）：自动读取 Tavily / Bocha / Serper 密钥，未配置时零配置自动回退 DuckDuckGo、Wikipedia、OpenAlex 与 arXiv；`fetch_webpage` 内置防 SSRF 私网地址拦截与 HTML 正文清洗。
   - `search_academic_papers`（`academic.py`）：联合检索 CrossRef、OpenAlex、arXiv 与 Google Scholar 发现结果，支持按目标投稿期刊 `journal_filter` 与起始年份 `min_year` 定向过滤，返回去重结果、目标期刊命中标记及出版级 BibTeX。
   - `verify_citation_doi` 核验真实 DOI 与 BibTeX 防幽灵引用；`download_and_ingest_arxiv` 直接下载 arXiv 论文按标题命名并增量入本地 RAG 库。
3. 双向 MCP 集成（外部 MCP 按需消费 + 本地 Harness MCP 服务端）：
   - **消费外部科研 MCP**（`mcp_servers.json` + `dynopt/mcp_client/`）：内置 `arxiv_research`（本地 `stdio` 子进程 `dynopt.mcp_client.arxiv_server`）与 `lacuna_research`（远程 `streamable_http` 直连 `https://lacuna.tiptreesystems.com/api/mcp`）。在 Web 工作台外壳中，由输入框左下角 `+` 菜单按需开关控制（默认都不勾选，此时强制不挂外部 MCP 并剥离外部学术检索工具，严格仅检索本地库；勾选后实时挂载至 `Coordinator`、`Formulator` 与 `PaperWriter`）；在 CLI 中由启动生命周期统一托管并支持 `--no-mcp` 离线模式，任一外部服务异常时优雅降级不阻断主程序。
   - **作为确定性科研 MCP 服务端对外暴露**（`dynopt/mcp_server.py`）：可将 DynOpt-Master 的 SymPy 推导、CUDA 沙盒、六维硬校验、本地 RAG、控制曲线/Nature-Figure 审计、PPTX 框架图与 LaTeX/引文门禁以标准 `stdio` MCP 工具链开放给 Antigravity 等外部主控代理直接调用，并与 Web/CLI 共享 WAL SQLite 知识库与长期记忆库。

---

### 板块 5：符号与计算沙盒底座（Symbolic & Sandbox Harness）：统一数学约定、SymPy 与 CUDA 沙盒

核心文件：`docs/MATH_CONVENTIONS.md`、`dynopt/tools/conventions.py`、`dynopt/tools/symbolic.py`、`dynopt/sandbox/`、`templates/tpl_*.py`

1. 统一数学约定基石：`docs/MATH_CONVENTIONS.md` 固化了全局极小化符号、代价泛函、冲量/脉冲跳变、零和/非零和微分博弈、PDE 伴随、MFG/MFC、RL、PINN/PIOL 及航天器轨道姿态动力学等 15 章规范；智能体通过 `load_math_convention_section` 按章按需读取，避免塞爆上下文。
2. SymPy 符号推演引擎（`symbolic.py`）：提供 `derive_optimal_control_system` 与 `verify_symbolic_equations`，以纯符号微积分精确推导哈密顿量、一阶平稳条件、协态/伴随方程、ARE/DRE、Isaacs 鞍点、随机 Itô 修正项与 MFG HJB-FPK 耦合方程，并输出可直接粘贴进论文的 LaTeX 公式。
3. 10 套「三段式」白盒求解模板（`templates/`）：每套模板均划分为「问题定义区 / 算法求解区 / 标准导出区」，覆盖 `tpl_lqr_riccati.py`、`tpl_bvp_pmp.py`、`tpl_direct_collocation.py`、`tpl_pinn_hjb_hji.py`、`tpl_pde_boundary_control.py`、`tpl_deep_bsde_shjb.py`、`tpl_mfg_coupled_solver.py`、`tpl_rl_control_game.py`、`tpl_neural_operator_piol.py` 与 `tpl_plot_report.py`。
4. AST 守卫 CUDA 沙盒（`dynopt/sandbox/`）：脚本执行前先过 `ast_guard.py` 静态抽象语法树检查（校验导入白名单、拦截危险系统调用与超限步数），随后在独立 Python 进程中调用本机 CUDA 环境（`D:\anaconda3\envs\MyPytorch\python.exe`）运行并强制收集产物与日志。

---

### 板块 6：校验、护栏与权限治理层（Verification, Guardrail & Permission Harness）

核心文件：`dynopt/verifiers/`、`dynopt/guardrails/`、`dynopt/hitl/policy.py`、`dynopt/tools/interaction.py`、`dynopt/tracing.py`

1. 六维确定性校验器（`dynopt/verifiers/`）：脱离大模型纯用 NumPy/SciPy 核验动力学 ODE/PDE 残差、初边值/终端条件、Hamiltonian 极小化与鞍点条件、随机 Itô 项与终端方差、MFG 密度非负与总质量守恒、神经算子跨分辨率泛化误差，并按 E0（全通过）至 E6（解读幻觉）输出结构化诊断 JSON。
2. 科学护栏（`dynopt/guardrails/`）：
   - `ToolGuardrail`（`tool_guard.py`）：限制单次沙盒算力与写入边界，严禁篡改只读框架图技能库 `dl_framework`；
   - `OutputGuardrail`（`output_guard.py`）：挂载于 `Coordinator`、`Analyst`、`PaperWriter`，比对回答中的关键指标数值与真实校验产物，拦截 E6 数值编造。
3. 四档项目本地权限与异步审批（`dynopt/hitl/policy.py`、`app/routers/approvals.py`）：
   - 权限通过协程级 `contextvars` 生效，支持「全局默认 + 单项目工作区覆盖」；
   - 四个档位：`Request Review`（每条敏感/写/终端命令都弹窗审批）、`Default`（默认仅对写文件、高耗时沙盒、删库等敏感操作审批，只读命令直通）、`Auto`（自动放行常规开发/构建/实验，仅保留高危删除与超限算力审批）、`Turbo`（仅保留不可逆黑名单防线，其余全速放行）；
   - 高危审批在 Web 端通过 `asyncio.Future` 挂起当前工具并弹窗等待「批准/拒绝」，审批后原地无损续跑。
4. 交互式推荐选项卡（`ask_user_options`）：面对多方案路线选择或需要温和澄清参数时，弹出结构化单选/多选/自定义输入卡片，并将最优方案置顶标注「推荐」，支持一键采纳推荐。
5. 本地 JSONL 轨迹追踪（`dynopt/tracing.py`）：所有对话、工具调用、压缩、熔断与审批决策本地记录至 `data/traces/trace_YYYYMMDD.jsonl`，便于事后复盘与日志取证。

---

### 板块 7：科研交付物生成与审计底座（Artifact & Publication Harness）：绘图、框架图与论文

核心文件：`dynopt/tools/nature_figure.py`、`dynopt/tools/control_plots.py`、`dynopt/tools/diagram.py`、`dynopt/tools/paper.py`、`templates/figures/nature_figure/`、`templates/latex/`

1. 内置 Nature-Figure 数据可视化技能包与控制曲线引擎（`templates/figures/nature_figure/`、`dynopt/tools/nature_figure.py`、`control_plots.py`）：
   - 完整内置为四层渐进加载结构，严防 Token 浪费：L1 仅在 `Illustrator` 系统提示词驻留极简索引（`< 4200` 字符）；L2 正文 `SKILL.md` 固化五点图契约、非协商性可编辑字体规则（`svg.fonttype='none'`、`pdf.fonttype=42`、Arial/无衬线、隐去上右脊线、无框图例、最低字形 `>= 5 pt`）与 Nature 语义色板 / NMI 柔和色板；L3 19 份 `references/*.md`（`api`、`multipanel`、`common-patterns`、`chart-types`、`qa-contract`、`figure-legend-conventions` 等）仅在需要时通过 `load_nature_figure_guide` 按需读取并自动记录 `[已读]` 去重；L4 9 份可执行 `scripts/` 预接入分析沙盒（直接可 `import figure_safety` 与 `audit_panel_alignment` 检查 `<= 1.5 pt` 多面板对齐），成图后调 `audit_nature_figure` 一键跑源码预检 + PDF 5 pt 字号审计 + PyMuPDF 几何碰撞审计；
   - `plot_control_trajectories` 与 `run_python_analysis` 全部默认切为 `nature` 风格，同步导出可编辑 `.svg` + 可编辑矢量 `.pdf` + 300 DPI `.png`，支持状态轨迹（脉冲跳变空心/实心断点、局部放大、2D 相图）、脉冲控制（Dirac-delta 垂线与累计燃料）、控制轨迹（连续/MPC/Bang-Bang 切换与饱和阴影）及综合多面板出版图。
2. 顶刊可编辑 `.pptx` 方法框架图引擎（`diagram.py`）：
   - 零拷贝只读调用本机 `dl_framework` 技能目录中的 11+ 套方法框架图模板（并支持自动发现新模板）；
   - 自动根据拓扑规划布局、生成含原生 Word/PPTX OMML 数学公式的 `.pptx`，再经 `audit_framework_pptx` 做几何重叠/越界/字体/公式完备度深度审计，并渲染 PNG 供视觉复核。
3. 14 类国际出版社/顶会官方原版 LaTeX 模板（`templates/latex/`）：
   - 覆盖 `elsevier`（`elsarticle.cls`）、`ieee_journal` / `conference`（`IEEEtran.cls`，10 页/8 页硬限）、`aiaa`（`new-aiaa.cls`）、`springer_lncs`（`llncs.cls`，15 页）、`springer_nature`（`sn-jnl.cls v3.1`，含 Declarations）、`nature`（`sn-nature`）、`mdpi`（`Definitions/mdpi.cls` + 四项强制后置声明）、`siam`（`siamart.cls`）、`acm`（`acmart.cls`，10 页）、`aps_revtex`（`revtex4-2.cls`）、`neurips`（`neurips_2025.sty`，双盲 9 页）、`jmlr`（`jmlr2e.sty`）及 `arxiv`（`arxiv.sty` + `package_arxiv_submission` 一键打包 `.tar.gz` 含 `.bbl`）；
   - 编译采用本机 TeX Live 2026 并强制 `-no-shell-escape`，成稿执行四重审计（静态排版/出版社声明/防作弊压页 + 编译日志 + PyMuPDF 页面几何 BBox 防溢出与页限 + 引用真值核对）。
4. 8 大类论文写作规范技能包（`templates/latex/writing_norms/`）：
   - 覆盖航天动力学与制导控制实作、脉冲/冲量最优控制理论、微分博弈与平均场博弈、最优控制数值方法与轨迹优化、PINN 与算子学习、强化学习算法与方法、学习理论与在线学习、多智能体与博弈学习；
   - 采用四层渐进加载省 Token 且零串扰：L1 极简索引常驻 -> L2 `select_writing_norm` 锁定唯一主规范（混类支持叠加 `secondary_norm_id`）读 `NORM.md` -> L3 写哪章才用 `load_writing_norm_section` 读哪章细则 -> L4 完稿调 `audit_writing_norm_compliance` 跑确定性规则体检。
5. 全量 BibTeX 学术引用治理与配额硬门禁（`audit_citation_portfolio`）：
   - 选文优先级：第一要义从本地文献库挑选与正文各节论点严格一一对应的文献，不足时调用 `search_academic_papers`、arXiv & Lacuna MCP 与 `web_search` 联网补充近期相关论文；
   - 格式强制：全部采用 `refs.bib` + `\bibliography{refs}` 管理（`export_rag_bibtex` 支持非破坏式追加并自动补全真实作者/期刊/年份/DOI，外部文献经 `verify_citation_doi` + `append_verified_bibtex` 入库），严禁手写 `\begin{thebibliography}` 与塞入未引用的凑数条目；
   - 确定性数量硬门禁（按正文去重有效 `\cite` 计数）：全部论文不少于 30 篇；研究类（`research`）30–55 篇；综述性（`review`）30–150 篇；学位论文（`thesis`）不少于 30 篇且上限不设限；目标投稿期刊相关文献不少于 8 篇（内置期刊全称/缩写匹配与单词刊名防误配，不足直接报精确缺口驱动定向检索补齐）。

---

### 板块 8：工作区原子读写、产物直落、长期记忆、技能库与外接插件（Workspace, Memory & Extension Harness）

核心文件：`dynopt/tools/workspace.py`、`dynopt/tools/local_files.py`、`dynopt/tools/document.py`、`dynopt/tools/analysis.py`、`dynopt/memory/`、`dynopt/skills/`、`dynopt/plugins/`

1. 加固工作区读写与产物直落：
   - 全部文件修改采用「按路径 `RLock` 互斥锁 + 同目录临时文件 `fsync`/`os.replace` 原子写盘」，根治并发改同一文件丢改或切坏 UTF-8 字节；支持 `batch_replace`（一次多处原子替换）、`replace_lines`、`append`、`delete` 与 `inspect_file_outline`（一步提取 Markdown/LaTeX/Python/TS/JSON 结构大纲与精确行号）；
   - `run_workspace_command` 专项修复 Windows 下多行 `python -c` 截断与 GBK 乱码；`read_local_file` 与 `read_document_file` 支持跨盘符只读本机任意 PDF、Word（`.docx`）、Excel（`.xlsx`）、CSV、TeX 与源码；
   - 挂载外部项目目录后，所有科研交付物直落当前项目目录：`code/`（可复现源码）、`results/`（数据指标）、`figures/`（实验图）、`diagrams/`（框架图）、`manuscript/`（LaTeX 投稿工程），隐藏缓存放 `.dynopt_runs/`，不再散落进主仓库 `runs/`。
2. 跨会话长期科研记忆（`dynopt/memory/`）：基于 SQLite 存储用户的目标期刊、符号偏好、绘图与实验习惯，支持自动注入主管提示词，并在 Web 界面支持单条删除、多选批量删除、一键清空以及「暂停/启用」隔离开关，切换课题时零串味。
3. 本地技能库与外接 Agent 插件：
   - `dynopt/skills/` 零拷贝只读扫描本机 `~/.agents/skills`（170+ 技能）与项目 `skills/`，在 `/` 联想、技能面板与智能体按需加载中统一可用；
   - `dynopt/plugins/` 基于 `external_plugins.json` 集成 Codex、Qoder、豆包工作、Antigravity、DeepSeek Harness（DSH）与 Claude Code CLI，自动探测本机 CLI 可用性，支持聊天中 `/plugin <插件名> <任务>` 直接委派。

---

### 板块 9：解耦工作台外壳与评测体系（Decoupled Shell & Eval Harness）

核心文件：`app/`、`frontend/`、`benchmark/`、`eval/`、`tests/`

1. FastAPI 独立外壳（`app/`）：包含 13 个路由模块（`auth`、`chats`、`approvals`、`models`、`workspace`、`terminal`、`browser`、`commands`、`knowledge`、`dashboard`、`uploads`、`plugins`、`openai_compat`），提供 Path-Jail 严格防越权的本地文件预览流（`/api/files/preview`、`/api/files/raw`、`/api/files/artifact`），屏蔽 `.env` 与 `.sqlite` 等敏感文件。
2. React 19 晴空冰川蓝 Liquid Glass 科研工作台（`frontend/`）：
   - 采用 React 19 + Vite 6 + TypeScript + Tailwind CSS v4 + Motion 弹簧物理动效 + Lucide + CodeMirror 6 + 离线 KaTeX 0.16.11；
   - 布局为 4 块 24px 大圆角悬浮毛玻璃岛：极左 Dock 导航栏 + 可折叠左侧会话栏 + 居中科研对话/IDE 主舞台 + 可拖拽调宽可折叠右侧工作区/多标签文档预览栏；
   - 同步配备「晴空冰川蓝」浅色与「午夜黑曜石」深色双主题、iOS 灵动岛实时任务胶囊（`TaskChecklistCard`）、非破坏式 `QueuedMessagesBar`、顶部思考/工具过程一键隐藏开关、内嵌代码编辑器、持久工作目录终端与带截图功能的内置浏览器。
3. OpenAI 兼容 `/v1` 网关（`app/routers/openai_compat.py`）：暴露 `GET /v1/models`、`POST /v1/chat/completions` 与 `GET /v1/artifacts`，提供 `dynopt-master`、`dynopt-solve`、`dynopt-fast`、`dynopt-deep` 四个虚拟模式，原生支持思考折叠、多模态读图与实验图内嵌展示。
4. 评测与回归体系（Eval Harness：`benchmark/`、`eval/`、`tests/`）：内置 DynOpt-Bench v1（L1–L7 与 OPEN 共 60 题 + 60 份权威验证锚点）、多模型横评与 4 组组件消融脚本，以及 171 项零 Token 自动化回归测试。

---

## 三、完整操作说明

### 3.1 环境前置与密钥配置

1. 本机推荐环境：
   - Python / CUDA 环境：`D:\anaconda3\envs\MyPytorch\python.exe`
   - LaTeX 编译环境：TeX Live 2026（`D:\texlive\2026\bin\windows`）
2. 密钥配置（`.env`）：
   - 系统默认自动复用上级目录共享 `.env`（`AGENT_ENV_FILE`），也可在本项目根目录 `.env` 中覆盖配置（参考 `.env.example`）；
   - 常用环境变量：`MINIMAX_API_KEY`（默认主模型）、`SILICONFLOW_API_KEY`（BGE-M3 向量与 Rerank）、`TAVILY_API_KEY` / `BOCHA_API_KEY` / `SERPER_API_KEY`（可选增强联网搜索，不填也会自动回退免 Key 源）、`DYNOPT_MAX_TURNS`（可选调整单轮最大步数，默认 200）、`DYNOPT_API_KEY`（可选保护 `/v1` 网关）。

### 3.2 四种接入与启动方式

#### 方式 A：一键启动 Web 科研工作台外壳（最推荐）

1. 双击根目录 `start.bat`，或在终端执行：
   ```powershell
   .\start.bat
   ```
2. 看到监听 `http://127.0.0.1:8002` 后，用浏览器打开该地址。
3. 首次使用会进入登录/注册页，点击「注册」创建本地账号（密码采用加盐 PBKDF2-SHA256 存入本地 `data/app.sqlite`），登录后即可进入工作台。

#### 方式 B：接入 Cherry Studio 等第三方客户端（OpenAI 兼容网关）

1. 先保持 `start.bat` 运行。
2. 在 Cherry Studio 中新增「自定义 OpenAI」服务商：
   - API 地址：`http://127.0.0.1:8002/v1`
   - API Key：若未设置 `DYNOPT_API_KEY`，任填一个本地占位符（例如 `sk-dynopt-local`）即可
3. 点击「拉取模型」，勾选以下 4 个虚拟模式按需切换：
   - `dynopt-master`：标准 7 人科研总控团队
   - `dynopt-solve`：五阶段端到端求解闭环
   - `dynopt-fast`：低思考强度快答模式
   - `dynopt-deep`：满血深度推理模式

#### 方式 C：命令行 CLI 终端（无头直驱 Harness 内核）

适合纯终端调试或自动化脚本：

```powershell
D:\anaconda3\envs\MyPytorch\python.exe main.py
```

可选启动参数：
- `--model <模型名>`：临时覆盖默认模型；
- `--no-mcp`：禁用外部 MCP 服务，纯离线快速启动。

#### 方式 D：作为标准 stdio MCP 科研底座接入外部主控代理

如需让 Antigravity 等外部前沿代理直接复用 DynOpt-Master 的确定性推导、CUDA 沙盒、六维校验、文献 RAG、绘图与 LaTeX 工具链，可在客户端 MCP 配置中托管：

```powershell
D:\anaconda3\envs\MyPytorch\python.exe -B -m dynopt.mcp_server
```

该模式与 Web 工作台外壳零侵入并行，共享同一份 WAL SQLite 文献库与长期记忆库。

### 3.3 Web 工作台日常操作指南

#### 1. 切换模型、思考强度、外部检索 MCP 与计划/目标模式

- 点击输入框左下角的 `+` 按钮，向上弹出 `Add Context` 液态玻璃菜单：
  - 顶部快捷操作：上传图片/截图、挂载项目目录、打开内置浏览器；
  - 外部科研检索（MCP）开关：可独立勾选开启 `arXiv MCP` 和 `Lacuna MCP`（右侧实时显示在线状态）。默认都不勾选，此时后端强制零外部 MCP 挂载并剥离外部学术检索工具，文献检索阶段严格只查本地数据库；勾选哪个就结合本地库与对应外部检索源联合检索；
  - 执行模式切换：可选「计划模式」（只读调研，硬屏蔽改文件/写终端/沙盒/编译工具，先输出结构化执行计划与任务清单待你确认后再动手）或「目标模式」（步数预算自动升至 320 步、排障上限升至 5 轮，持续迭代并通过确定性验收后再交付）；再次点击或点击输入框顶部状态胶囊的 `×` 即可随时退出。
- 点击 `+` 右侧的模型胶囊（默认显示 `.env` 内核模型），弹出双栏浮窗：左侧选模型，右侧按该模型官方规格选 `Thinking effort`（思考强度）与 `Context window`（K/M 单位上下文窗口）。
- 点击左侧导航栏「模型调配」可添加任意厂商的自定义模型（支持一键厂商预设、测试 1-token 连通性、设为默认模型）。

#### 2. 挂载项目工作区与设置本地权限

- 点击右侧边栏「项目工作区」顶部的文件夹图标，可以选择「接入本机已有目录」或「新建项目目录并打开」（支持可视化目录浏览器选路径）。
- 挂载外部项目目录后，智能体产出的所有源码、数据、实验图、框架图和 LaTeX 论文会自动落盘到该项目的 `code/`、`results/`、`figures/`、`diagrams/`、`manuscript/` 中。
- 在输入框左下角或右侧工作区顶部的权限盾牌按钮，可按项目单独切换四档本地权限（或继承全局默认）：
  - `Request Review`：最严格，所有写文件与终端命令逐条人工审批；
  - `Default`（推荐日常）：只读查询自动放行，修改文件、长耗时沙盒、删库弹窗审批；
  - `Auto`（推荐连续科研）：常规编写代码、跑仿真、编译论文自动放行，仅拦截删除与极端高危操作；
  - `Turbo`：全速无阻（仍保留不可逆系统破坏黑名单保护）。

#### 3. 思考中追加新问题（新老问题都不丢、不覆盖）

当智能体正在深度思考、查文献或跑工具时，输入框仍然可以随时输入新问题：

- 回车或点击「待后发送」：新问题进入输入框上方的排队条，等当前老问题完整答完后自动顺次发送，一条不落。
- 点击排队条中的「立即插入」：不会打断或覆盖正在执行的老问题！系统会等当前这一步思考或工具调用安全结束后，把新问题无损并入同一轮上下文，提示智能体把新老问题一并完整完成，并在对话流里渲染带「顺带追加 · 不打断原问题」标签的气泡。
- 点击「编辑」/「取消」：随时修改或撤回尚未发出的排队问题。
- 点击红色「Cancel」：只有这个按钮才会真正中止当前正在运行的任务。

#### 4. 界面效率技巧与文档侧边栏预览

- 隐藏/显示思考与工具过程：点击顶部状态栏右侧的「隐藏过程」开关，可以把冗长的工具调用和推理过程折叠隐藏，只留干净的科研结论与公式，且不影响人工审批与报错提示。
- 一键侧边预览文件与文献：在智能体回答中，直接点击任意中文书名号文献《论文标题》或 `.md` / `.pdf` / `.py` / `.png` / `.csv` / `.xlsx` 路径链接，右侧边栏会自动切换为多标签阅读器原地打开（支持 PDF 跳页、Markdown 公式渲染/源码切换、图片缩放与一键跳转代码编辑器）。
- 粘贴截图多模态提问：直接在输入框按 `Ctrl+V` 粘贴公式截图、审稿意见截图或报错截图，或点击输入框左下角 `+` 号上传图片。
- 全局快捷键：`Ctrl+K` 唤起全局命令面板；`Ctrl+B` 折叠/展开左侧会话栏；在输入框键入 `/` 弹出全部命令、170+ 本地技能与外接插件联想菜单（方向键选择、`Tab`/`Enter` 补全）。

#### 5. 本地文献入库与长期记忆管理

- 本地文献入库有两种方式：
  1. 直接把 PDF / `.tex` / `.md` 文件放进 `data/papers/`，再打开左侧导航栏「文献 RAG」点击「同步本地目录」（系统会自动按论文真实标题空格重命名、内容哈希去重并增量切块入库）；
  2. 直接在「文献 RAG」页面把 PDF 拖进上传区，实时入库并可直接做混合检索测试。
- 长期科研记忆管理：打开左侧导航栏「记忆·MCP·基准」，在「长期科研记忆」卡片中可按分类筛选、单条删除、勾选批量删除、一键清空，或用每条右侧的「暂停/启用」开关临时屏蔽与当前新课题无关的旧偏好，防止串味。

### 3.4 常用 `/` 斜杠命令速查表

| 命令 | 适用端 | 作用说明 |
| :--- | :---: | :--- |
| `/solve <题目>` | Web + CLI | 启动确定性五阶段科研闭环（理论推导 -> 路由 -> CUDA 沙盒 -> 六维硬校验与自修 -> 出图报告） |
| `/skill <技能名> [任务]` | Web + CLI | 加载 `~/.agents/skills` 中的指定专业技能规范并交给智能体按规范执行 |
| `/skills` | Web + CLI | 浏览或按关键词搜索全部 170+ 本地已导入技能 |
| `/plugin <插件名> <任务>` | Web + CLI | 将子任务委派给指定外接 Agent（如 `/plugin dsh 检查单元测试`、`/plugin claude 审查代码`） |
| `/plugins` | Web + CLI | 打开外接 Agent 插件中心查看本机 CLI 与 API 就绪状态 |
| `/models` | Web | 打开模型调配中心（添加/切换/测连通） |
| `/workspace` | Web | 切换至文件树与在线代码编辑器，管理挂载的项目目录 |
| `/terminal` | Web | 打开项目集成控制终端 |
| `/browser [URL]` | Web | 打开内置浏览器浏览、截图或一键将网页正文喂给智能体 |
| `/rag` | Web | 打开本地文献 RAG 上传、一键同步与检索面板 |
| `/papers` | Web | 打开学术框架图与编译论文 PDF 预览面板（含出版社快捷起稿） |
| `/runs` | Web + CLI | 查看沙盒实验产物目录与曲线图 |
| `/memory` | Web + CLI | 查看或管理跨会话长期科研记忆（CLI 支持 `add`/`search`/`del`） |
| `/mcp` | Web + CLI | 查看外部 arXiv / Lacuna MCP 在线状态与工具清单 |
| `/compact` | Web + CLI | 触发上下文整理与轮次级安全压缩 |
| `/sync` / `/ingest` | CLI | 增量同步 `data/papers/` 文献库，或单篇即时导入本地文献 |
| `/state` / `/traces` | CLI | 查看共享白板 `RunState` 摘要与当日 JSONL 追踪日志路径 |
| `/new` / `/reset` / `/help` | Web / CLI | 新建会话、重置当前上下文或显示全部命令帮助 |

---

### 3.5 六大高频科研场景实战范例

可以直接将以下提示词按需替换参数后发给 DynOpt-Master：

1. 纯理论符号推导：
   > 请推导带有执行器控制能量代价和脉冲燃料代价的 2D 航天器交会最优控制哈密顿量、协态方程以及脉冲跳变条件，并给出可直接放进论文的 LaTeX 公式。
2. 五阶段端到端数值求解与物理校验：
   > /solve 求解双人零和线性二次微分博弈（区间 [0, 2]，状态 2 维，控制权重 R=1，干扰惩罚 gamma=2.5），完成 SymPy 鞍点推导、Riccati 数值求解、六维确定性校验并绘制状态与控制策略轨迹图。
3. 绘制出版级控制实验图与可编辑方法框架图：
   > 请读取当前工作区 results/impulse_run.npz 中的状态与脉冲数据，按 IEEE 期刊风格绘制带局部放大的状态轨迹图、脉冲控制垂线与累计燃料阶梯图，并同步为我的脉冲博弈算法画一张带原生数学公式的可编辑 .pptx 方法框架图。
4. 撰写带引文配额硬门禁的投稿级 LaTeX 论文：
   > 请把当前项目已经验证的脉冲最优控制理论与数值实验写成一篇研究类论文，目标投稿期刊为 Automatica（Elsevier 官方模板）。要求：优先从本地文献库挑选高相关论文，不足的通过联网和 arXiv/Lacuna 补齐近 5 年文献；全部使用 BibTeX 管理；总引文控制在 35 到 50 篇之间，其中 Automatica 相关文献不少于 8 篇；完稿后通过写作规范体检、引文配额硬核验和四重 PDF 排版审计再交付。
5. 审阅与批量重构工作区代码或长文档：
   > 请先查看当前项目目录下 paper_notes.md 的结构大纲，再检查第 3 节到第 5 节中的符号与统一数学约定是否冲突，用 batch_replace 一次性修正所有不一致处，并运行 pytest 确认测试通过。
6. 调用本地技能或外接代理插件：
   > /skill nature-polishing 请帮我润色当前项目 manuscript/elsevier/sections/01_intro.tex 的英文学术表达，保持公式和引用键不变。

---

### 3.6 自动化回归、Eval Harness 评测与常见排障

#### 运行全库零 Token 自动化回归测试

每次修改代码后，在根目录执行：

```powershell
.\test.bat
```

或使用 pytest 运行指定模块：

```powershell
D:\anaconda3\envs\MyPytorch\python.exe -m pytest tests/test_paper.py -v
```

当前全套 171 项测试全部零 Token 离线可跑（包含真实本机 TeX Live 2026 编译 14 套出版社模板、Nature-Figure 技能渐进加载与确定性审计、标准 stdio MCP 服务端握手、真实本地 uvicorn SSE 并发审批与 `/inject` 无损注入测试、AST 架构解耦扫描等）。

#### 运行 DynOpt-Bench（Eval Harness）基准评测与生成报告

```powershell
# 离线仿真验证 60 题全流程与消融逻辑
D:\anaconda3\envs\MyPytorch\python.exe eval/run_benchmark.py --offline-sim
D:\anaconda3\envs\MyPytorch\python.exe eval/generate_report.py
```

#### 常见问题快速排查

| 现象 | 原因与解决方法 |
| :--- | :--- |
| 改完代码或前端构建后页面没变化 | 重启一次 `start.bat` 让后端重新加载 Python 模块，并在浏览器按 `Ctrl+Shift+R` 强制刷新缓存 |
| 修改了 `frontend/` 源码怎么生效 | 进入 `frontend/` 执行 `npm run build`（生成到 `static/dist/`），再强刷浏览器 |
| 启动提示 `8002` 端口被占用 | 关闭已有的 `start.bat` 窗口，或设置环境变量 `DYNOPT_WEB_PORT=8003` 后重启 |
| 往 `data/papers/` 放了新 PDF 但搜不到 | 在网页「文献 RAG」面板点击「同步本地目录」，或在 CLI 中输入 `/sync` |
| 切换课题后智能体还沿用旧论文偏好 | 打开「记忆·MCP·基准」面板，在「长期科研记忆」里暂停或删除旧课题条目 |
| 模型思考太久或出现截断 | 在输入框底部将思考强度切至 `medium` 或 `low`；若遇到超长任务触及步数上限，直接回复「继续」即可无损续跑 |
| Cherry Studio 点「检查」提示连接失败 | 确认 `start.bat` 正在运行、API 地址准确填写为 `http://127.0.0.1:8002/v1`（不要漏掉 `/v1`）且代理软件未拦截 `127.0.0.1` |
