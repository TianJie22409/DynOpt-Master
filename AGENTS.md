# DynOpt-Master Antigravity 工作区科研协同规则

当你在 Antigravity 中开展动态优化、最优控制、脉冲控制、微分博弈（零和/非零和）、PDE 边界控制、随机 BSDE/SHJB、平均场博弈（MFG/MFC）、RL 控制、PINN/PIOL 或科研论文撰写任务时，你作为**主力思考大脑**，应当优先调用本地 `dynopt-master` MCP 服务暴露的确定性科研工具链，严禁凭空编造实验数值、理论推导结论或参考文献。

## 1. 标准五阶段科研闭环（优先调用 `dynopt-master` MCP）

1. **文献查证与数学根基对齐**
   - 涉及专项数学约定（脉冲/QVI、非零和博弈、PDE 伴随、MFG/FPK、RL、PINN/PIOL、航天器轨道姿态等）时，先调用 `load_math_convention_section` 按章按需读取 `docs/MATH_CONVENTIONS.md`（先传 `"index"`，再按章号或关键词读取，不整篇灌入）。
   - 先查本地文献库 `search_research_literature` / `list_indexed_literature` 和长期记忆 `search_research_memory`；需要补充外部新文献或补齐期刊引文时，再调 `search_academic_papers` / `verify_citation_doi` / `download_and_ingest_arxiv`。
2. **理论推导与求解范式路由**
   - 调用 `derive_optimal_control_system` 用 SymPy 确定性推导 Hamiltonian、伴随方程、Riccati/Itô SHJB/耦合 HJB-FPK，该工具会自动同步 `RunState` 白板并自动运行范式路由器返回推荐 `routing_plan` 与白盒模板名。
   - 若核验手推或外部公式，调用 `verify_symbolic_equations`。
3. **白盒模板与受限 CUDA 沙盒求解**
   - 先调用 `list_solver_templates` 与 `read_solver_template` 获取对应白盒模板（`tpl_*.py`），优先仅修改 `# [AGENT_EDIT_ZONE]` 区域。
   - 调用 `run_in_cuda_sandbox` 执行数值求解（自动走算力硬上限 + AST 安检 + Path Jail，并落盘 `solution_artifact.npz` 与 `metrics.json`）。轻量统计/矩阵分析可调用 `run_python_analysis`。
4. **六维硬校验与排障闭环**
   - 每次求解完成后**必须**调用 `verify_solution_artifacts`（留空参数可自动复用白板当前的 `run_id`、`problem_spec` 与 `symbolic_derivation`）。
   - 若校验未通过，按 `error_category`（`E0`–`E5`）与 `actionable_fix_hints` 精准修复并重跑复检，**严禁通过放宽阈值或硬编码结果绕过校验**。攻克典型故障后，可用 `record_pitfall_card` 将排障经验沉淀回本地 RAG。
5. **出版级可视化、框架图与论文写作**
   - **控制曲线图**：用 `list_control_plot_catalog` + `plot_control_trajectories`（默认自动读取白板 `solution_artifact.npz`，同步导出 SVG/矢量 PDF/300 DPI PNG），并用 `audit_nature_figure` 做成图质量门禁。
   - **可编辑 PPTX 方法框架图**：`list_framework_templates` → `read_research_architecture` → `load_framework_spec` → `run_diagram_script` → `audit_framework_pptx` → `render_pptx_to_png`。
   - **LaTeX 论文与引文门禁**：先 `list_writing_norms` → `select_writing_norm` 锁定写作规范，分节写前 `load_writing_norm_section`；用 `list_latex_venues` → `init_latex_project` → `write_tex_section`；引文全部走 `export_rag_bibtex` / `verify_citation_doi` / `append_verified_bibtex`；最后依次跑 `compile_latex_pdf`、`audit_citation_portfolio`、`audit_writing_norm_compliance`、`audit_manuscript_pdf`，投稿 arXiv 时调 `package_arxiv_submission`。

## 2. 跨目录项目协同

- 若当前科研产物需要直接写入外部论文/课题目录，先调用 `set_project_workspace(workspace_dir="<绝对路径>")`，后续推导、求解、绘图与 LaTeX 工程将自动镜像写入该目录的 `code/`、`results/`、`figures/`、`diagrams/`、`manuscript/`。
- 开启全新课题前，调用 `reset_run_state` 清空上一题的共享白板。

## 3. 修改本仓库代码时的架构铁律

- **内核与外壳强解耦**：`dynopt/` 严禁导入 `fastapi`、`uvicorn`、`starlette`、`app`（由 `tests/test_shell.py` 的 AST 测试守护）。
- **不破坏 Web 前端工作台**：Web 工作台（`app/` + `frontend/` + `static/` + `start.bat`）与 `dynopt/mcp_server.py` 互相独立、共享 WAL 模式的 SQLite 知识库与长期记忆库。
- **变更后必跑回归测试**：使用 `D:\anaconda3\envs\MyPytorch\python.exe -B -m pytest` 运行零 Token 自动化测试套件确认全绿，并严禁污染真实 `data/knowledge.sqlite`、`data/memory.sqlite`、`data/app.sqlite`。
