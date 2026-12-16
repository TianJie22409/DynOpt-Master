<div align="center">
  <img src="static/logos/dynopt-master.png" alt="DynOpt-Master Logo" width="112" />
  <h1>DynOpt-Master</h1>
  <p><strong>面向动态优化、最优控制与前沿计算科学的垂直科研 Agent Harness（智能体驾驭框架）</strong></p>

  <p>
    <img src="https://img.shields.io/badge/Python-3.11+-0066CC?style=flat-square&logo=python&logoColor=white" alt="Python 3.11+" />
    <img src="https://img.shields.io/badge/PyTorch-CUDA-0066CC?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch CUDA" />
    <img src="https://img.shields.io/badge/SymPy_%26_SciPy-Symbolic_%26_Numeric-1D4ED8?style=flat-square" alt="SymPy and SciPy" />
    <img src="https://img.shields.io/badge/OpenAI_Agents_SDK-Harness-0F172A?style=flat-square" alt="OpenAI Agents SDK" />
    <img src="https://img.shields.io/badge/MCP-stdio_%26_HTTP-0284C7?style=flat-square" alt="MCP" />
    <img src="https://img.shields.io/badge/FastAPI-Backend-009688?style=flat-square&logo=fastapi&logoColor=white" alt="FastAPI" />
    <img src="https://img.shields.io/badge/React_19-TypeScript_%2B_Tailwind_v4-2563EB?style=flat-square&logo=react&logoColor=white" alt="React 19" />
    <img src="https://img.shields.io/badge/Electron-Windows_Desktop-1E3A8A?style=flat-square&logo=electron&logoColor=white" alt="Electron" />
    <img src="https://img.shields.io/badge/Tests-177_Passed-16A34A?style=flat-square" alt="177 Tests Passed" />
  </p>
</div>

**DynOpt-Master** 将大模型与科研运行循环、数学符号推导、受限算力沙盒、物理/博弈硬校验与学术成稿流水线结合，覆盖 **ODE 最优控制、脉冲/冲量控制、微分博弈（零和/非零和）、PDE 边界控制、随机 BSDE/SHJB、平均场博弈（MFG/MFC）、强化学习控制以及物理信息神经算子（PINN / FNO / DeepONet / PIOL）** 全链路科研任务。

### 科研工作台界面展示

<p align="center">
  <img src="docs/assets/showcase-workbench.png" alt="DynOpt-Master 科研工作台主界面" width="100%" />
  <br />
  <sub>主工作台：常用科研工作流、Harness 运行状态、8 角色专家协同与模型/权限快速切换</sub>
</p>

<p align="center">
  <img src="docs/assets/showcase-paper-templates.png" alt="学术框架图与 14 类国际出版商 LaTeX 模板面板" width="100%" />
  <br />
  <sub>学术框架图与论文面板：内置 14 类国际出版商 / 顶会官方原版 LaTeX 模板与四重确定性审计</sub>
</p>

<p align="center">
  <img src="docs/assets/showcase-rag.png" alt="本地科研文献库 Hybrid RAG 面板" width="100%" />
  <br />
  <sub>本地科研文献库 Hybrid RAG：双栏公式保护切块、BM25 + 向量 RRF 融合与零 Token 混合检索</sub>
</p>

---

## 一、核心架构与框架设计

整个项目采用**内核、交互外壳与评测体系三层强解耦**设计（`dynopt/` 内核严禁导入任何 FastAPI / Web 依赖，由 AST 自动化测试强制守护）：

```text
┏━━ 1. 交互外壳与协议层（独立可替换，消费统一 StreamEvent 流）
┃   ├── Web 科研工作台      ──▶ app/ (FastAPI + SSE) + frontend/ (React 19 + Vite + Tailwind v4)
┃   ├── Windows 桌面应用    ──▶ desktop/ (Electron 35 + 系统托盘 + 本地引擎生命周期管理)
┃   ├── 交互式终端 CLI      ──▶ main.py
┃   └── 外部协议桥接        ──▶ dynopt/mcp_server.py (stdio MCP) · /v1 (OpenAI 兼容网关)
┃
▼
┏━━ 2. 核心科研 Agent Harness 内核（dynopt/，纯 Python 零 Web 依赖）
┃   ├── 运行驾驭与上下文治理 ──▶ runner.py · context_compact/
┃   │     · 模型无关适配（Chat Completions / Responses 双协议，多厂商流式兼容）
┃   │     · Standard / Plan / Goal 三模式 · 分段续跑 · 思考失控/循环熔断 · 自动上下文压缩
┃   ├── 7 人多智能体编排团队 ──▶ agents/ (as_tool 确定性子任务 + handoff 多轮共创)
┃   │     · Coordinator · Formulator · Solver · Debugger · Analyst · Illustrator · PaperWriter
┃   ├── 权限治理与安全护栏   ──▶ hitl/ · guardrails/
┃   │     · 四档本地权限 (Request Review / Default / Auto / Turbo) · 异步 HITL 审批
┃   │     · 跨目录只读黑名单 · AST 白名单沙盒守卫 · 输出防数值编造护栏
┃   └── 确定性科学底座       ──▶ tools/ · sandbox/ · verifiers/ · knowledge/ · memory/ · tracing.py
┃         · SymPy 符号推导与范式路由 · 10 套白盒求解模板 + CUDA 沙盒
┃         · 六维物理/博弈硬校验（E0–E5 自动诊断自修）· 混合 RAG · 长期记忆 · 本地 JSONL 追踪
┃
▼
┏━━ 3. 评测与回归体系（Eval Harness）
┃   ├── 60 题多领域基准     ──▶ benchmark/ · eval/ (DynOpt-Bench v1 · E0–E6 归因 · 消融评测)
┃   └── 自动化回归套件      ──▶ tests/ (177 项零 Token 单元测试，含内核解耦与安全边界守卫)
```

### 六大 Harness 工程支柱

1. **模型无关适配（Model-Agnostic Adapter）**：统一屏蔽各厂商流式推理字段、JSON Schema 严格度与双协议差异，支持 MiniMax、DeepSeek、GLM、Gemini、Claude、OpenAI 及本地 Ollama。
2. **运行驾驭与上下文治理（Execution & Context Harness）**：支持 Standard / Plan / Goal 执行模式、按窗口自动压缩、单轮思考失控熔断、发散检索与重复调用拦截、运行中 `after_turn` 无损指令并入及随时中止。
3. **工具编排与渐进式技能（Tool & Skill Harness）**：按角色精准裁剪工具集，对 15 章数学约定、8 大类写作规范与 Nature-Figure 绘图指南采用按需渐进加载，并支持挂载本地 `.agents/skills` 与外接 Agent 插件。
4. **权限治理与科学护栏（Permission & Guardrail Harness）**：提供四档本地权限、跨目录只读敏感拦截（硬拦截 `.env`/私钥/数据库/系统凭据）、AST 白名单沙盒与输出数值溯源护栏。
5. **确定性科学校验与自修复（Verification & Self-Repair）**：脱离模型主观自评，由纯 Python 校验器核验动力学残差、博弈鞍点、Itô 项、质量守恒、图件排版与 LaTeX 引文配额，失败即触发定向自修复。
6. **可观测性与基准评测（Observability & Eval Harness）**：全程脱敏本地 JSONL 轨迹落盘，配套 60 题多领域科研基准与 177 项零 Token 自动化回归测试。

---

## 二、多智能体协同拓扑

| 图标与角色 | 职责定位 | 协作模式 | 核心确定性工具链 |
| :--- | :--- | :---: | :--- |
| <img src="static/logos/agent-coordinator.png" width="24" valign="middle" /> **Coordinator** | 科研总控与任务路由 | 主入口 | 混合 RAG、工作区读写/大纲/受控终端、跨目录只读、长期记忆、外部 MCP、交互式选项卡 |
| <img src="static/logos/agent-formulator.png" width="24" valign="middle" /> **Formulator** | 数学建模与理论推导 | `as_tool` | 15 章数学约定按需加载、SymPy 符号推导（Hamiltonian/伴随/Riccati/SHJB/FPK）、范式路由 |
| <img src="static/logos/agent-solver.png" width="24" valign="middle" /> **Solver** | 白盒数值求解与算力调度 | `as_tool` | 10 套白盒求解模板（`templates/tpl_*.py`）、AST 守卫 CUDA 沙盒、`solution_artifact.npz` 落盘 |
| <img src="static/logos/agent-verifier.png" width="24" valign="middle" /> **Verifier** | 六维物理与博弈硬校验 | 确定性门禁 | 动力学/边界/伴随/鞍点/Itô/质量守恒六维校验器与 `E0`–`E5` 精准错因诊断 |
| <img src="static/logos/agent-debugger.png" width="24" valign="middle" /> **Debugger** | 故障诊断与自动修复 | `handoff` | 按 `E0`–`E5` 报告定界修复参数与模板代码，将排障经验沉淀为 Pitfall Card |
| <img src="static/logos/agent-analyst.png" width="24" valign="middle" /> **Analyst** | 科学数据分析与报告 | `as_tool` | 确定性读取数值产物与指标 JSON，执行统计对比并生成带溯源的分析结论 |
| <img src="static/logos/agent-illustrator.png" width="24" valign="middle" /> **Illustrator** | 出版级绘图与方法框架图 | `handoff` | 内置渐进式 Nature-Figure 风格绘图、状态/脉冲/控制轨迹图、原生 OMML `.pptx` 框架图与审计 |
| <img src="static/logos/agent-paper-writer.png" width="24" valign="middle" /> **PaperWriter** | 学术论文排版与引文治理 | `handoff` | 14 类出版商官方 LaTeX 模板、8 类写作规范技能包、BibTeX 引文配额审计、离线编译与 arXiv 打包 |

---

## 三、核心技术栈

| 架构层级 | 核心技术与依赖 |
| :--- | :--- |
| **Harness 内核与编排** | `Python 3.11+` · `OpenAI Agents SDK` · `OpenAI API (Chat Completions / Responses)` · `Pydantic v2` · `pydantic-settings` · `MCP (stdio & Streamable HTTP)` |
| **符号推演与科学计算** | `SymPy` · `NumPy` · `SciPy` · `PyTorch (CUDA)` · `Gymnasium` |
| **文献检索与持久化** | `SQLite (WAL + FTS5/BM25)` · `Dense Embeddings + Rerank` · `PyMuPDF (fitz)` · `本地 JSONL Tracing` |
| **科研绘图与学术排版** | `Matplotlib` · `python-pptx` · `lxml` · `Pillow` · `LaTeX / TeX Live` · `BibTeX` |
| **Web 科研工作台** | `FastAPI` · `Uvicorn (SSE)` · `React 19` · `TypeScript 5.7` · `Vite 6` · `Tailwind CSS v4` · `Motion` · `KaTeX` · `CodeMirror 6` |
| **桌面端与评测回归** | `Electron 35` · `electron-builder` · `pytest`（177 项零 Token 自动化回归测试） |

---

## 四、核心研究内容与功能

### 1. 领域底座与白盒模板
- **统一数学约定（[`docs/MATH_CONVENTIONS.md`](docs/MATH_CONVENTIONS.md)）**：15 章完整覆盖连续最优控制 PMP、脉冲/混合切换与 QVI、零和/非零和微分博弈、PDE 边界控制与伴随、随机 Itô SHJB / FBSDE、平均场博弈 HJB-FPK、RL 控制、PINN/PIOL 神经算子与航天器轨道姿态动力学。
- **10 套白盒数值求解模板（[`templates/`](templates/)）**：
  - `tpl_lqr_riccati.py` · `tpl_bvp_pmp.py` · `tpl_direct_collocation.py` · `tpl_pde_boundary_control.py`
  - `tpl_deep_bsde_shjb.py` · `tpl_mfg_coupled_solver.py` · `tpl_pinn_hjb_hji.py` · `tpl_neural_operator_piol.py`
  - `tpl_rl_control_game.py` · `tpl_plot_report.py`

### 2. 五阶段科研闭环
```text
[Stage 1] 文献查证与记忆    ──▶ 本地混合 RAG (BM25+向量+精排) + 可选 arXiv / Lacuna MCP + 长期科研记忆
    │
[Stage 2] 理论推导与路由    ──▶ SymPy 确定性推导 Hamiltonian / 伴随 / SHJB / HJB-FPK + 规则路由
    │
[Stage 3] 白盒沙盒数值求解  ──▶ AST 白名单 + Path Jail 保护的本地 Python/CUDA 求解，落盘 npz & metrics
    │
[Stage 4] 六维校验与自修复  ──▶ 纯 Python 物理/博弈残差硬门禁 + E0–E5 诊断 + Debugger 闭环自修
    │
[Stage 5] 出版级成图与成稿  ──▶ Nature-Figure 曲线图 · 可编辑 OMML PPTX 框架图 · 14 类顶刊 LaTeX 与 BibTeX
```

### 3. 工作台与生态集成
- **科研工作台（Web / Electron 桌面端）**：多项目目录挂载、侧边栏多格式预览（Markdown / PDF / LaTeX / 代码 / 表格）、对话内文件与文献超链接跳转、离线 KaTeX 数学公式渲染、多模态图片输入、实时任务清单、中途无损追问（`Send after` / 立即插入）、随时中止、模型与思考强度切换、内置网页抓取浏览器与四档本地权限控制。
- **MCP 与外部生态**：通过 `dynopt/mcp_server.py` 以标准 `stdio` MCP 向外部主控 Agent 暴露全部科研底座工具；同时提供 OpenAI 兼容 `/v1` 接口，支持直连 Cherry Studio 等第三方客户端。

---

## 五、目录结构

```text
DynOpt-Master/
├── dynopt/                # 核心垂直科研 Agent Harness 内核（零 Web 依赖）
│   ├── agents/            # 7 人科研智能体编排与角色提示词
│   ├── context_compact/   # 按真实上下文窗口触发的轮次安全压缩
│   ├── guardrails/        # 工具输入与输出防编造护栏
│   ├── hitl/              # 四档本地权限与异步人工审批
│   ├── knowledge/         # 混合 RAG 文献解析、索引、分页与重排
│   ├── mcp_client/        # 外部 MCP 客户端与本地 arXiv stdio 服务
│   ├── memory/            # 跨会话长期科研记忆库
│   ├── plugins/           # 外接外部 Agent 工具插件管理
│   ├── sandbox/           # AST 白名单守卫与独立 Python/CUDA 沙盒
│   ├── schemas/           # Pydantic 结构化问题/校验/图表契约
│   ├── skills/            # 本地 .agents/skills 按需加载器
│   ├── tools/             # 符号推导、绘图、论文、文档、工作区与跨目录只读工具
│   ├── verifiers/         # 六维物理/博弈确定性校验引擎
│   ├── mcp_server.py      # 对外标准 stdio MCP 服务端
│   ├── runner.py          # 分段续跑、思考失控熔断、循环保护与事件流引擎
│   └── workflow.py        # 确定性科研状态机编排
├── app/                   # 独立 FastAPI Web 网关、SSE 流、工作区与持久化外壳
├── frontend/              # React 19 + TypeScript + Vite 科研工作台前端源码
├── desktop/               # Electron Windows 桌面应用打包工程
├── static/logos/          # 主品牌与 8 枚子智能体纯蓝镂空图标体系
├── templates/             # 10 套白盒数值求解模板 + 绘图规范 + 14 类 LaTeX 模板
├── docs/                  # 15 章统一数学约定（MATH_CONVENTIONS.md）
├── data/knowledge/        # 内置通用控制基准与排障知识卡（个人文献与库已 git 忽略）
├── benchmark/ & eval/     # 60 题 DynOpt-Bench v1 基准与消融评测脚本
├── tests/                 # 177 项零 Token 自动化回归测试套件
├── AGENT_GUIDE.md         # 详细模块搭建说明与操作手册
├── .env.example           # 环境变量公开配置模板
└── main.py                # 交互式 CLI 入口
```

---

## 六、快速开始

```bash
# 1. 安装依赖（推荐 Python 3.11+，可选装 sciml / web / dev 分组）
pip install -e ".[sciml,web,dev]"

# 2. 复制环境变量模板并填写 API Key（.env 与 data/papers/ 等私人目录默认 git 忽略）
cp .env.example .env

# 3. 启动 Web 科研工作台（默认 http://127.0.0.1:8002）
python -m uvicorn app.main:app --host 127.0.0.1 --port 8002

# 或启动交互式终端 CLI / 标准 stdio MCP 服务 / 跑全量零 Token 回归测试
python main.py
python -B -m dynopt.mcp_server
python -B -m pytest
```

Windows 桌面端打包详见 [`build_desktop.bat`](build_desktop.bat)，各模块详细使用说明可参考 [`AGENT_GUIDE.md`](AGENT_GUIDE.md)。

---

## 七、参考项目

- **[nature-skills](https://github.com/Yuan1z0825/nature-skills)**：本项目内置的 Nature-Figure 风格科研数据可视化规范、分层按需加载参考体系与出图质量校验脚本参考并致谢自该项目。
