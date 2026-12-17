"""DynOpt-Master 本地标准 stdio MCP 服务端（基于官方 mcp 2.x MCPServer）。

定位与架构解耦铁律：
    - 纯 Python 科研内核外接适配层，严禁导入任何 fastapi / uvicorn / starlette / app 依赖；
    - 零侵入 Web 前端工作台（`127.0.0.1:8002`）与 CLI（`main.py`），仅将 `dynopt/` 确定性科研底座
      以标准 MCP 工具形式暴露给 Antigravity 等原生客户端；
    - 内部维护会话级共享实验白板 `RunState` 与可选外部项目工作区挂载，保证跨工具调用时
      `problem_spec`、`symbolic_derivation`、`routing_plan`、`run_id`、`artifacts_dir`、
      `verification_report`、`figure_paths`、`diagram_paths`、`active_writing_norm` 连续衔接；
    - 所有可能阻塞的求解、编译、绘图与联网工具均通过 `anyio.to_thread.run_sync` 卸载到工作线程，
      避免阻塞 MCP stdio 事件循环，同时完整透传 `active_workspace_root` 上下文。

启动方式（默认由 Antigravity `mcp_config.json` 自动托管）：
    D:\\anaconda3\\envs\\MyPytorch\\python.exe -B -m dynopt.mcp_server
"""

from __future__ import annotations

import argparse
import asyncio
import json
import threading
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Optional

import anyio
from agents.tool import FunctionTool
from agents.tool_context import ToolContext
from mcp.server.mcpserver import MCPServer

from dynopt.agents.debugger import record_pitfall_card as _sdk_record_pitfall_card
from dynopt.context import RunState
from dynopt.guardrails.tool_guard import check_sandbox_tool_budget
from dynopt.knowledge.tools import (
    get_default_knowledge_base,
    list_indexed_literature as _sdk_list_indexed_literature,
    search_research_literature as _sdk_search_research_literature,
)
from dynopt.memory.store import MemoryCategory
from dynopt.memory.tools import (
    delete_research_memory as _sdk_delete_research_memory,
    save_research_memory as _sdk_save_research_memory,
    search_research_memory as _sdk_search_research_memory,
)
from dynopt.sandbox.tools import (
    get_default_sandbox,
    list_solver_templates as _sdk_list_solver_templates,
    read_solver_template as _sdk_read_solver_template,
)
from dynopt.schemas import ProblemSpec, VerificationReport
from dynopt.tools.academic import (
    download_and_ingest_arxiv as _sdk_download_and_ingest_arxiv,
    search_academic_papers as _sdk_search_academic_papers,
    verify_citation_doi as _sdk_verify_citation_doi,
)
from dynopt.tools.analysis import run_python_analysis as _sdk_run_python_analysis
from dynopt.tools.control_plots import (
    list_control_plot_catalog as _sdk_list_control_plot_catalog,
    plot_control_trajectories as _sdk_plot_control_trajectories,
)
from dynopt.tools.conventions import load_math_convention_section as _sdk_load_math_convention_section
from dynopt.tools.diagram import (
    audit_framework_pptx as _sdk_audit_framework_pptx,
    list_framework_templates as _sdk_list_framework_templates,
    load_framework_spec as _sdk_load_framework_spec,
    read_research_architecture as _sdk_read_research_architecture,
    render_pptx_to_png as _sdk_render_pptx_to_png,
    run_diagram_script as _sdk_run_diagram_script,
)
from dynopt.tools.local_files import resolve_local_readable_path
from dynopt.tools.nature_figure import (
    audit_nature_figure as _sdk_audit_nature_figure,
    list_nature_figure_resources as _sdk_list_nature_figure_resources,
    load_nature_figure_guide as _sdk_load_nature_figure_guide,
)
from dynopt.tools.paper import (
    DEFAULT_MIN_TARGET_JOURNAL_REFS,
    append_verified_bibtex as _sdk_append_verified_bibtex,
    audit_citation_portfolio as _sdk_audit_citation_portfolio,
    audit_manuscript_pdf as _sdk_audit_manuscript_pdf,
    audit_writing_norm_compliance as _sdk_audit_writing_norm_compliance,
    collect_verified_evidence as _sdk_collect_verified_evidence,
    compile_latex_pdf as _sdk_compile_latex_pdf,
    export_rag_bibtex as _sdk_export_rag_bibtex,
    init_latex_project as _sdk_init_latex_project,
    list_latex_venues as _sdk_list_latex_venues,
    list_writing_norms as _sdk_list_writing_norms,
    load_writing_norm_section as _sdk_load_writing_norm_section,
    package_arxiv_submission as _sdk_package_arxiv_submission,
    render_pdf_pages_preview as _sdk_render_pdf_pages_preview,
    select_writing_norm as _sdk_select_writing_norm,
    write_tex_section as _sdk_write_tex_section,
)
from dynopt.tools.code_library import (
    inspect_code_recipe as _sdk_inspect_code_recipe,
    list_code_recipes as _sdk_list_code_recipes,
    read_code_recipe_file as _sdk_read_code_recipe_file,
)
from dynopt.tools.review import (
    audit_manuscript_review_checks as _sdk_audit_manuscript_review_checks,
    list_review_rules as _sdk_list_review_rules,
    load_review_rule as _sdk_load_review_rule,
    save_review_report as _sdk_save_review_report,
)
from dynopt.tools.symbolic import (
    derive_optimal_control_system as _sdk_derive_optimal_control_system,
    verify_symbolic_equations as _sdk_verify_symbolic_equations,
)
from dynopt.tools.workspace import (
    reset_active_workspace_root,
    set_active_workspace_root,
)
from dynopt.verifiers.tools import verify_solution_artifacts as _sdk_verify_solution_artifacts
from dynopt.workflow import route_problem

mcp_server = MCPServer("dynopt-master")


@dataclass
class _McpSessionHolder:
    """进程级 MCP 会话状态容器（隔离白板状态与可选外部科研工作区挂载）。"""

    state: RunState = field(default_factory=RunState)
    workspace_root: Optional[Path] = None
    lock: threading.Lock = field(default_factory=threading.Lock)


_SESSION = _McpSessionHolder()


def get_mcp_session_state() -> RunState:
    """获取当前 MCP 会话共享白板（供工具与单元测试检查）。"""
    return _SESSION.state


def get_mcp_workspace_root() -> Optional[Path]:
    """获取当前 MCP 会话挂载的外部科研工作区路径（未挂载时为 None）。"""
    return _SESSION.workspace_root


def reset_mcp_session(
    *,
    user_prompt: str = "",
    clear_workspace: bool = False,
) -> RunState:
    """重置当前 MCP 会话白板（可选清除已挂载的外部项目工作区）。"""
    with _SESSION.lock:
        _SESSION.state.reset_for_new_problem(user_prompt)
        if clear_workspace:
            _SESSION.workspace_root = None
        return _SESSION.state


def _clean_payload(raw: dict[str, Any]) -> dict[str, Any]:
    """剔除值为 None 的可选字段，确保底层 FunctionTool 使用其原生默认值。"""
    return {k: v for k, v in raw.items() if v is not None}


def _invoke_sdk_tool_sync(
    tool: FunctionTool,
    payload: dict[str, Any],
    *,
    state: RunState,
    workspace_root: Optional[Path],
) -> str:
    """在独立工作线程内调用底层 OpenAI Agents SDK FunctionTool，确保不阻塞事件循环并透传工作区。"""
    args_json = json.dumps(payload, ensure_ascii=False)
    tctx = ToolContext(
        context=state,
        tool_name=tool.name,
        tool_call_id=f"mcp_{uuid.uuid4().hex[:10]}",
        tool_arguments=args_json,
    )
    tok = set_active_workspace_root(workspace_root)
    try:
        result = asyncio.run(tool.on_invoke_tool(tctx, args_json))
        return result if isinstance(result, str) else json.dumps(result, ensure_ascii=False, indent=2)
    finally:
        reset_active_workspace_root(tok)


async def _call_sdk_tool(tool: FunctionTool, payload: dict[str, Any]) -> str:
    """异步桥接调用任意 dynopt FunctionTool（自动卸载到工作线程并绑定会话白板与外部工作区）。"""
    return await anyio.to_thread.run_sync(
        lambda: _invoke_sdk_tool_sync(
            tool,
            payload,
            state=_SESSION.state,
            workspace_root=_SESSION.workspace_root,
        )
    )


# ============================================================================
# 1. 会话白板与外部项目工作区管理 (3 tools)
# ============================================================================


@mcp_server.tool()
async def get_run_state(include_full_specs: bool = False) -> str:
    """读取当前 DynOpt-Master 会话共享实验白板（RunState）摘要。

    Args:
        include_full_specs: 为 True 时同时返回完整的 problem_spec、symbolic_derivation、
            routing_plan 与 verification_report JSON（默认 False 仅返回紧凑摘要）。
    """
    state = _SESSION.state
    payload: dict[str, Any] = {
        "status": "ok",
        "workspace_root": str(_SESSION.workspace_root) if _SESSION.workspace_root else None,
        "summary": state.compact_summary(),
    }
    if include_full_specs:
        if state.problem_spec is not None:
            payload["problem_spec"] = state.problem_spec.model_dump(mode="json")
        if state.symbolic_derivation is not None:
            payload["symbolic_derivation"] = state.symbolic_derivation.model_dump(mode="json")
        if state.routing_plan is not None:
            payload["routing_plan"] = state.routing_plan.model_dump(mode="json")
        if state.verification_report is not None:
            payload["verification_report"] = state.verification_report.model_dump(mode="json")
    return json.dumps(payload, ensure_ascii=False, indent=2)


@mcp_server.tool()
async def reset_run_state(user_prompt: str = "", clear_workspace: bool = False) -> str:
    """开始一道全新动态优化科研课题前清空当前共享白板状态。

    Args:
        user_prompt: 新课题的简短描述（写入白板便于后续归档）。
        clear_workspace: 是否同时解除当前挂载的外部项目目录（默认 False 保留挂载）。
    """
    state = reset_mcp_session(user_prompt=user_prompt, clear_workspace=clear_workspace)
    return json.dumps(
        {
            "status": "ok",
            "workspace_root": str(_SESSION.workspace_root) if _SESSION.workspace_root else None,
            "summary": state.compact_summary(),
        },
        ensure_ascii=False,
        indent=2,
    )


@mcp_server.tool()
async def set_project_workspace(workspace_dir: str = "") -> str:
    """挂载或切换外部科研项目目录，使后续推导、求解、绘图与 LaTeX 产物自动镜像写入该项目目录。

    挂载后产物会镜像至 `<workspace_dir>/code/`、`results/`、`figures/`、`diagrams/`、`manuscript/`。
    传空字符串可解除外部挂载，恢复默认写入 `01DynOpt-Master/runs/`。

    Args:
        workspace_dir: 本机外部项目目录的绝对路径（留空表示解除挂载）。
    """
    raw = (workspace_dir or "").strip()
    if not raw:
        with _SESSION.lock:
            _SESSION.workspace_root = None
        return json.dumps(
            {"status": "ok", "workspace_root": None, "message": "已解除外部项目挂载，恢复默认 runs/ 目录。"},
            ensure_ascii=False,
            indent=2,
        )
    target = Path(raw).expanduser().resolve()
    if not target.is_dir():
        return json.dumps(
            {"status": "error", "message": f"目标目录不存在或不是文件夹: {target}"},
            ensure_ascii=False,
        )
    with _SESSION.lock:
        _SESSION.workspace_root = target
    return json.dumps(
        {
            "status": "ok",
            "workspace_root": str(target),
            "message": f"已挂载外部科研项目目录: {target}",
        },
        ensure_ascii=False,
        indent=2,
    )


# ============================================================================
# 2. 数学根基约定、SymPy 符号推导与确定性范式路由 (4 tools)
# ============================================================================


@mcp_server.tool()
async def load_math_convention_section(section: str = "index") -> str:
    """按需分章读取项目数学根基规范 docs/MATH_CONVENTIONS.md（0-14 章或关键词）。

    Args:
        section: 传 "index" 获取目录与第 0 章全局约定；或传 "0"-"14" 或关键词
            （如 "impulse" / "qvi" / "game" / "mfg" / "rl" / "pinn" / "piol" / "spacecraft" / "pde" / "verification" / "pitfalls"）。
    """
    return await _call_sdk_tool(_sdk_load_math_convention_section, {"section": section})


@mcp_server.tool()
async def derive_optimal_control_system(
    problem_type: Literal[
        "optimal_control",
        "zero_sum_game",
        "pde_control",
        "stochastic_control",
        "mean_field_game",
    ],
    state_vars: list[str],
    control_vars: list[str],
    dynamics_exprs: list[str],
    running_cost_expr: str,
    terminal_cost_expr: str = "0",
    horizon_type: Literal["finite", "infinite", "free_final_time"] = "finite",
    time_span: Optional[list[float]] = None,
    initial_state: Optional[list[float]] = None,
    disturbance_vars: Optional[list[str]] = None,
    diffusion_exprs: Optional[list[str]] = None,
    spatial_vars: Optional[list[str]] = None,
    boundary_conditions: Optional[list[str]] = None,
    mean_field_coupling_expr: Optional[str] = None,
    parameters: Optional[dict[str, float]] = None,
    control_bounds: Optional[list[dict[str, Any]]] = None,
    disturbance_bounds: Optional[list[dict[str, Any]]] = None,
    is_autonomous: bool = True,
    is_linear_quadratic: Optional[bool] = None,
    literature_citations: Optional[list[str]] = None,
    problem_id: str = "adhoc_problem",
    title: str = "Dynamical Optimization Problem",
) -> str:
    """使用 SymPy 确定性推导最优控制、零和微分博弈、PDE 控制、随机 HJB 或平均场博弈(MFG)的理论方程，并自动路由求解范式。

    推导成功后自动同步 `problem_spec`、`symbolic_derivation` 与推荐 `routing_plan` 到共享白板，
    后续调用 `verify_solution_artifacts` 时无需手工重复拼接 JSON。
    """
    payload = _clean_payload(
        {
            "problem_type": problem_type,
            "state_vars": state_vars,
            "control_vars": control_vars,
            "dynamics_exprs": dynamics_exprs,
            "running_cost_expr": running_cost_expr,
            "terminal_cost_expr": terminal_cost_expr,
            "horizon_type": horizon_type,
            "time_span": time_span,
            "initial_state": initial_state,
            "disturbance_vars": disturbance_vars,
            "diffusion_exprs": diffusion_exprs,
            "spatial_vars": spatial_vars,
            "boundary_conditions": boundary_conditions,
            "mean_field_coupling_expr": mean_field_coupling_expr,
            "parameters": parameters,
            "control_bounds": control_bounds,
            "disturbance_bounds": disturbance_bounds,
            "is_autonomous": is_autonomous,
            "is_linear_quadratic": is_linear_quadratic,
            "literature_citations": literature_citations,
            "problem_id": problem_id,
            "title": title,
        }
    )
    raw = await _call_sdk_tool(_sdk_derive_optimal_control_system, payload)
    try:
        parsed = json.loads(raw)
        if parsed.get("status") == "ok" and _SESSION.state.problem_spec is not None:
            rplan = route_problem(_SESSION.state.problem_spec)
            _SESSION.state.routing_plan = rplan
            _SESSION.state.record_stage("formulated_and_routed")
            parsed["routing_plan"] = rplan.model_dump(mode="json")
            return json.dumps(parsed, ensure_ascii=False, indent=2)
    except Exception:
        pass
    return raw


@mcp_server.tool()
async def verify_symbolic_equations(
    problem_spec_json: str = "",
    symbolic_derivation_json: str = "",
) -> str:
    """使用独立 SymPy 引擎反向核验 Hamiltonian、伴随正负号、Itô 扩散项与 MFG FPK 方程。

    Args:
        problem_spec_json: ProblemSpec JSON；留空时自动使用当前白板的 problem_spec。
        symbolic_derivation_json: SymbolicDerivation JSON；留空时自动使用当前白板的 symbolic_derivation。
    """
    spec_str = problem_spec_json.strip()
    deriv_str = symbolic_derivation_json.strip()
    if not spec_str and _SESSION.state.problem_spec is not None:
        spec_str = _SESSION.state.problem_spec.model_dump_json()
    if not deriv_str and _SESSION.state.symbolic_derivation is not None:
        deriv_str = _SESSION.state.symbolic_derivation.model_dump_json()
    if not spec_str or not deriv_str:
        return json.dumps(
            {
                "passed": False,
                "errors": ["缺少 problem_spec_json 或 symbolic_derivation_json，且当前白板尚未推导。"],
                "error_category": "E1_FORMULATION",
            },
            ensure_ascii=False,
        )
    return await _call_sdk_tool(
        _sdk_verify_symbolic_equations,
        {"problem_spec_json": spec_str, "symbolic_derivation_json": deriv_str},
    )


@mcp_server.tool()
async def route_optimization_problem(problem_spec_json: str = "") -> str:
    """对 ProblemSpec 运行确定性求解范式路由器，输出推荐范式、基线对比方法、降级序列与白盒模板列表。

    Args:
        problem_spec_json: 可选 ProblemSpec JSON；留空时自动读取当前白板的 problem_spec。
    """
    try:
        if problem_spec_json.strip():
            spec = ProblemSpec.model_validate_json(problem_spec_json)
        elif _SESSION.state.problem_spec is not None:
            spec = _SESSION.state.problem_spec
        else:
            return json.dumps(
                {"status": "error", "message": "请传入 problem_spec_json，或先调用 derive_optimal_control_system。"},
                ensure_ascii=False,
            )
        plan = route_problem(spec)
        _SESSION.state.problem_spec = spec
        _SESSION.state.routing_plan = plan
        return json.dumps({"status": "ok", "routing_plan": plan.model_dump(mode="json")}, ensure_ascii=False, indent=2)
    except Exception as exc:
        return json.dumps({"status": "error", "message": f"{type(exc).__name__}: {exc}"}, ensure_ascii=False)


# ============================================================================
# 3. 白盒求解模板、受限 CUDA 沙盒与轻量科学分析 (4 tools)
# ============================================================================


@mcp_server.tool()
async def list_solver_templates() -> str:
    """列出 templates/ 目录下全部 10 套白盒动态优化与前沿控制数值求解模板清单。"""
    return await _call_sdk_tool(_sdk_list_solver_templates, {})


@mcp_server.tool()
async def read_solver_template(template_name: str) -> str:
    """读取指定白盒求解模板完整源码（含 `# [AGENT_EDIT_ZONE]` 填空区与标准产物导出逻辑）。

    Args:
        template_name: 模板文件名（如 `tpl_lqr_riccati.py`、`tpl_bvp_pmp.py`、`tpl_pinn_hjb_hji.py`）。
    """
    return await _call_sdk_tool(_sdk_read_solver_template, {"template_name": template_name})


@mcp_server.tool()
async def run_in_cuda_sandbox(
    code: str,
    run_id: Optional[str] = None,
    timeout_seconds: float = 90.0,
) -> str:
    """将科学计算 Python 代码提交到受限 CUDA 沙盒执行（ToolGuardrail 算力上限 + AST 安检 + Path Jail）。

    产物自动保存至 `runs/<run_id>/artifacts/`（或外部挂载工作区的 `.dynopt_runs/<run_id>/artifacts/`），
    并自动将 `run_id`、`artifacts_dir`、`latest_metrics` 与 `figure_paths` 同步回共享白板。

    Args:
        code: 待执行的完整 Python 代码（建议先用 read_solver_template 读取白盒模板并改写编辑区）。
        run_id: 可选运行 ID；留空时自动生成唯一 ID。
        timeout_seconds: 最大超时秒数（上限 300s，默认 90s）。
    """
    verdict = check_sandbox_tool_budget(
        "run_in_cuda_sandbox",
        {"code": code, "timeout_seconds": timeout_seconds},
    )
    if not verdict.allowed:
        _SESSION.state.last_guardrail_event = verdict.reason
        return json.dumps(
            {
                "status": "rejected_by_tool_guardrail",
                "success": False,
                "blocked_by_security": True,
                "violations": verdict.violations,
                "message": verdict.reason,
            },
            ensure_ascii=False,
            indent=2,
        )

    def _run() -> str:
        tok = set_active_workspace_root(_SESSION.workspace_root)
        try:
            safe_timeout = max(2.0, min(300.0, float(timeout_seconds)))
            sandbox = get_default_sandbox()
            result = sandbox.execute(code, run_id=run_id, timeout_seconds=safe_timeout)
            with _SESSION.lock:
                _SESSION.state.run_id = result.run_id
                _SESSION.state.artifacts_dir = result.artifacts_dir
                _SESSION.state.latest_code = code
                _SESSION.state.latest_stderr = result.stderr_tail
                if result.metrics is not None:
                    _SESSION.state.latest_metrics = result.metrics
                if result.figure_files:
                    _SESSION.state.figure_paths = list(
                        dict.fromkeys(_SESSION.state.figure_paths + result.figure_files)
                    )
                _SESSION.state.record_stage("solved" if result.success else "solve_failed")
            return json.dumps(result.model_dump(mode="json"), ensure_ascii=False, indent=2)
        finally:
            reset_active_workspace_root(tok)

    return await anyio.to_thread.run_sync(_run)


@mcp_server.tool()
async def run_python_analysis(
    code: str,
    timeout_seconds: float = 30.0,
    save_script_name: Optional[str] = None,
) -> str:
    """运行轻量受控 Python 脚本完成科学数值计算、矩阵分析、数据统计或快速画图（支持 numpy/scipy/sympy/pandas/matplotlib/torch）。

    Args:
        code: 待执行的 Python 代码，可直接使用预注入变量 WORKSPACE_DIR 与 OUT_DIR。
        timeout_seconds: 超时上限（秒，默认 30，最高 90）。
        save_script_name: 可选脚本保存名（挂载外部工作区时自动镜像至 code/<name>.py）。
    """
    return await _call_sdk_tool(
        _sdk_run_python_analysis,
        _clean_payload(
            {
                "code": code,
                "timeout_seconds": timeout_seconds,
                "save_script_name": save_script_name,
            }
        ),
    )


# ============================================================================
# 4. 六维物理与博弈硬校验器 + 排障经验卡 (2 tools)
# ============================================================================


@mcp_server.tool()
async def verify_solution_artifacts(
    run_id: str = "",
    problem_spec_json: str = "",
    symbolic_derivation_json: str = "",
    baseline_value: Optional[float] = None,
) -> str:
    """对沙盒运行目录 `runs/<run_id>/artifacts/` 的求解产物执行确定性多维物理与博弈硬校验。

    若刚在同一会话中调用过 `derive_optimal_control_system` 与 `run_in_cuda_sandbox`，
    `run_id`、`problem_spec_json`、`symbolic_derivation_json` 均可留空自动从白板补全。

    Args:
        run_id: 沙盒运行 ID（留空则复用白板当前 run_id）。
        problem_spec_json: ProblemSpec JSON（留空则复用白板当前 problem_spec）。
        symbolic_derivation_json: 可选 SymbolicDerivation JSON（留空时自动复用白板推导）。
        baseline_value: 可选基准解析解或高精度经典参考总代价。
    """
    eff_run_id = run_id.strip() or (_SESSION.state.run_id or "")
    eff_spec = problem_spec_json.strip() or (
        _SESSION.state.problem_spec.model_dump_json() if _SESSION.state.problem_spec is not None else ""
    )
    eff_deriv = symbolic_derivation_json.strip() or (
        _SESSION.state.symbolic_derivation.model_dump_json()
        if _SESSION.state.symbolic_derivation is not None
        else ""
    )
    if not eff_run_id or not eff_spec:
        return json.dumps(
            {
                "passed": False,
                "failed_checks": ["missing_inputs"],
                "error_category": "E1_FORMULATION",
                "diagnostic_summary": "缺少 run_id 或 problem_spec_json，请显式传入或先完成推导与沙盒求解。",
            },
            ensure_ascii=False,
        )

    raw = await _call_sdk_tool(
        _sdk_verify_solution_artifacts,
        _clean_payload(
            {
                "run_id": eff_run_id,
                "problem_spec_json": eff_spec,
                "symbolic_derivation_json": eff_deriv or None,
                "baseline_value": baseline_value,
            }
        ),
    )
    try:
        parsed = json.loads(raw)
        if (
            isinstance(parsed, dict)
            and "passed" in parsed
            and "failed_checks" in parsed
            and "metrics" in parsed
        ):
            _SESSION.state.verification_report = VerificationReport.model_validate(parsed)
            _SESSION.state.record_stage("verified_pass" if parsed["passed"] else "verified_fail")
    except Exception:
        pass
    return raw


@mcp_server.tool()
async def record_pitfall_card(
    slug: str,
    error_category: str,
    symptom: str,
    root_cause: str,
    verified_fix: str,
    sync_to_kb: bool = True,
) -> str:
    """将已验证成功的物理/数值排障经验沉淀为结构化排障卡 Markdown，并可选同步进本地 RAG 知识库。

    Args:
        slug: 纯英文短标识（如 `mfg_mass_drift_fix`）。
        error_category: 错误归因标签（E0_RUNTIME_CRASH ~ E5_GAME_EQUILIBRIUM）。
        symptom: 失败时的现象与校验指标异常。
        root_cause: 定位出的物理、数学或数值根因。
        verified_fix: 经硬校验复检通过的具体修复动作。
        sync_to_kb: 是否同步入库本地 KnowledgeBase（默认 True）。
    """
    return await _call_sdk_tool(
        _sdk_record_pitfall_card,
        {
            "slug": slug,
            "error_category": error_category,
            "symptom": symptom,
            "root_cause": root_cause,
            "verified_fix": verified_fix,
            "sync_to_kb": sync_to_kb,
        },
    )


# ============================================================================
# 5. 本地科研文献 Hybrid RAG 与多源联网学术核验 (6 tools)
# ============================================================================


@mcp_server.tool()
async def list_indexed_literature(
    corpus_type: Optional[Literal["paper", "canonical_system", "pitfall_card"]] = None,
    query: Optional[str] = None,
    limit: int = 40,
    offset: int = 0,
) -> str:
    """分页/关键词查看本地科研文献库（data/knowledge.sqlite）已入库论文、经典算例卡与排障经验卡。

    Args:
        corpus_type: 可选语料分仓过滤（paper / canonical_system / pitfall_card），留空列出全库。
        query: 可选标题或 cite_key 关键词过滤。
        limit: 单次最多返回条数（默认 40，上限 120）。
        offset: 分页偏移量（默认 0）。
    """
    return await _call_sdk_tool(
        _sdk_list_indexed_literature,
        _clean_payload({"corpus_type": corpus_type, "query": query, "limit": limit, "offset": offset}),
    )


@mcp_server.tool()
async def search_research_literature(
    query: str,
    corpus_type: Optional[Literal["paper", "canonical_system", "pitfall_card"]] = None,
    top_k: int = 4,
    include_neighbors: bool = True,
) -> str:
    """在本地科研文献库中执行 Hybrid RAG 检索（BM25 + bge-m3 向量 + RRF + bge-reranker + 防幻觉硬闸门）。

    Args:
        query: 科研检索问题或专业术语（支持中英文与数学公式关键词）。
        corpus_type: 可选分仓过滤（paper / canonical_system / pitfall_card）。
        top_k: 返回的最相关证据条数（1-10，默认 4）。
        include_neighbors: 是否附带前后相邻切块以补全符号定义（默认 True）。
    """
    return await _call_sdk_tool(
        _sdk_search_research_literature,
        _clean_payload(
            {
                "query": query,
                "corpus_type": corpus_type,
                "top_k": top_k,
                "include_neighbors": include_neighbors,
            }
        ),
    )


@mcp_server.tool()
async def ingest_local_paper(
    file_path: str,
    corpus_type: Literal["paper", "canonical_system", "pitfall_card"] = "paper",
) -> str:
    """将本机 PDF / LaTeX(.tex) / Markdown(.md) 文献切块并入库本地 Hybrid RAG（与 Web 工作台共享同一知识库）。

    Args:
        file_path: 待入库文献的本机绝对路径或工作区相对路径。
        corpus_type: 语料分仓类型（paper / canonical_system / pitfall_card，默认 paper）。
    """

    def _run() -> str:
        tok = set_active_workspace_root(_SESSION.workspace_root)
        try:
            target = resolve_local_readable_path(file_path, allow_dir=False)
            kb = get_default_knowledge_base()
            summary = kb.ingest_file(target, corpus_type=corpus_type)
            data = summary.model_dump(mode="json") if hasattr(summary, "model_dump") else dict(summary)
            return json.dumps({"status": "ok", "ingested": data}, ensure_ascii=False, indent=2)
        except Exception as exc:
            return json.dumps(
                {"status": "error", "file_path": file_path, "message": f"{type(exc).__name__}: {exc}"},
                ensure_ascii=False,
            )
        finally:
            reset_active_workspace_root(tok)

    return await anyio.to_thread.run_sync(_run)


@mcp_server.tool()
async def search_academic_papers(
    query: str,
    journal_filter: str = "",
    min_year: Optional[int] = None,
    max_results: int = 10,
    sources: str = "all",
) -> str:
    """多源联网学术检索（CrossRef / OpenAlex / arXiv / Scholar），返回真实元数据与标准 BibTeX。

    Args:
        query: 研究主题或英文学术关键词。
        journal_filter: 可选目标期刊名称过滤（如 Automatica / IEEE Transactions on Automatic Control）。
        min_year: 可选起始发表年份。
        max_results: 最多返回篇数（1-25，默认 10）。
        sources: 检索源（all / crossref / openalex / arxiv / scholar）。
    """
    return await _call_sdk_tool(
        _sdk_search_academic_papers,
        _clean_payload(
            {
                "query": query,
                "journal_filter": journal_filter,
                "min_year": min_year,
                "max_results": max_results,
                "sources": sources,
            }
        ),
    )


@mcp_server.tool()
async def verify_citation_doi(query_or_doi: str, max_results: int = 3) -> str:
    """联网核验 DOI、arXiv 编号或论文标题的真实作者、年份、期刊并生成官方可信 BibTeX（防幽灵引用）。"""
    return await _call_sdk_tool(
        _sdk_verify_citation_doi,
        {"query_or_doi": query_or_doi, "max_results": max_results},
    )


@mcp_server.tool()
async def download_and_ingest_arxiv(arxiv_id: str, ingest_to_rag: bool = True) -> str:
    """按 arXiv 编号下载官方 PDF 至本地 `data/papers/`，并可选增量入库本地 Hybrid RAG。"""
    return await _call_sdk_tool(
        _sdk_download_and_ingest_arxiv,
        {"arxiv_id": arxiv_id, "ingest_to_rag": ingest_to_rag},
    )


# ============================================================================
# 6. 长期科研记忆库 (3 tools)
# ============================================================================


@mcp_server.tool()
async def save_research_memory(
    key: str,
    content: str,
    category: MemoryCategory = "preference",
    importance: int = 3,
) -> str:
    """将用户的长期科研习惯、数学符号约定、课题背景或排障经验持久化写入本地 SQLite 记忆库。"""
    return await _call_sdk_tool(
        _sdk_save_research_memory,
        {"key": key, "content": content, "category": category, "importance": importance},
    )


@mcp_server.tool()
async def search_research_memory(
    query: str = "",
    category: Optional[MemoryCategory] = None,
    limit: int = 10,
) -> str:
    """从本地 SQLite 长期科研记忆库中检索偏好、数学约定或历史课题事实。"""
    return await _call_sdk_tool(
        _sdk_search_research_memory,
        _clean_payload({"query": query, "category": category, "limit": limit}),
    )


@mcp_server.tool()
async def delete_research_memory(key: str) -> str:
    """按唯一 key 从本地 SQLite 长期记忆库删除过时记忆条目。"""
    return await _call_sdk_tool(_sdk_delete_research_memory, {"key": key})


# ============================================================================
# 7. 出版级控制曲线图、Nature-Figure 质检与可编辑 PPTX 框架图 (11 tools)
# ============================================================================


@mcp_server.tool()
async def list_control_plot_catalog() -> str:
    """列出出版级控制科研曲线图类型、期刊风格预设（nature/ieee/elsevier/springer）与数据格式规范。"""
    return await _call_sdk_tool(_sdk_list_control_plot_catalog, {})


@mcp_server.tool()
async def plot_control_trajectories(
    plot_type: str = "combined_control",
    out_name: str = "",
    data_path: str = "",
    data_json: str = "",
    title: str = "",
    journal_style: str = "nature",
    control_mode: str = "continuous",
    layout: str = "auto",
    state_labels_json: str = "",
    control_labels_json: str = "",
    impulse_labels_json: str = "",
    time_label: str = r"Time $t$",
    include_phase: bool = False,
    show_cumulative: bool = True,
    show_energy: bool = False,
    annotate_impulses: bool = True,
    zoom_window_json: str = "",
    run_id: str = "",
) -> str:
    """生成出版级状态轨迹图、脉冲控制图、控制轨迹图或综合多面板控制图（同步导出 SVG / 矢量 PDF / 300 DPI PNG）。

    若 data_path 与 data_json 均留空，将自动读取当前白板 `artifacts_dir/solution_artifact.npz`。
    """
    return await _call_sdk_tool(
        _sdk_plot_control_trajectories,
        {
            "plot_type": plot_type,
            "out_name": out_name,
            "data_path": data_path,
            "data_json": data_json,
            "title": title,
            "journal_style": journal_style,
            "control_mode": control_mode,
            "layout": layout,
            "state_labels_json": state_labels_json,
            "control_labels_json": control_labels_json,
            "impulse_labels_json": impulse_labels_json,
            "time_label": time_label,
            "include_phase": include_phase,
            "show_cumulative": show_cumulative,
            "show_energy": show_energy,
            "annotate_impulses": annotate_impulses,
            "zoom_window_json": zoom_window_json,
            "run_id": run_id,
        },
    )


@mcp_server.tool()
async def list_nature_figure_resources() -> str:
    """列出内置 Nature-Figure 科研可视化规范参考文档与可执行校验脚本清单。"""
    return await _call_sdk_tool(_sdk_list_nature_figure_resources, {})


@mcp_server.tool()
async def load_nature_figure_guide(
    section: str = "skill",
    start_line: int = 1,
    end_line: Optional[int] = None,
) -> str:
    """按需读取内置 Nature-Figure 绘图指南正文或指定参考细则（如 api / multipanel / qa-contract）。"""
    return await _call_sdk_tool(
        _sdk_load_nature_figure_guide,
        _clean_payload({"section": section, "start_line": start_line, "end_line": end_line}),
    )


@mcp_server.tool()
async def audit_nature_figure(
    pdf_path: str = "",
    source_py_path: str = "",
    minimum_pt: float = 5.0,
    strict_collisions: bool = False,
) -> str:
    """运行 Nature-Figure 四道确定性成图质量门禁（源码预检 + PDF 字号底线 >= 5pt + PyMuPDF 几何碰撞）。"""
    return await _call_sdk_tool(
        _sdk_audit_nature_figure,
        {
            "pdf_path": pdf_path,
            "source_py_path": source_py_path,
            "minimum_pt": minimum_pt,
            "strict_collisions": strict_collisions,
        },
    )


@mcp_server.tool()
async def list_framework_templates() -> str:
    """动态读取只读挂载的 dl_framework 技能库目录，返回全部可用可编辑 PPTX 方法框架图模板清单。"""
    return await _call_sdk_tool(_sdk_list_framework_templates, {})


@mcp_server.tool()
async def load_framework_spec(template_id: str) -> str:
    """读取指定框架图模板的 reference/<id>.md 设计规范、骨架代码与 framework_primitives API 速查表。"""
    return await _call_sdk_tool(_sdk_load_framework_spec, {"template_id": template_id})


@mcp_server.tool()
async def read_research_architecture(description: str = "") -> str:
    """结合当前白板方程/求解范式或自定义描述，运行确定性路由器生成推荐 PPTX 框架图 DiagramPlan。"""
    return await _call_sdk_tool(_sdk_read_research_architecture, {"description": description})


@mcp_server.tool()
async def run_diagram_script(
    code: str,
    out_name: str = "framework_diagram",
    run_id: Optional[str] = None,
) -> str:
    """在隔离目录运行可编辑 PPTX 框架图构造脚本（只读注入 framework_primitives，严禁改写源模板目录）。"""
    return await _call_sdk_tool(
        _sdk_run_diagram_script,
        _clean_payload({"code": code, "out_name": out_name, "run_id": run_id}),
    )


@mcp_server.tool()
async def audit_framework_pptx(pptx_path: str, require_omml: bool = False) -> str:
    """对生成的 .pptx 执行 OOXML 深度静态体检（4 级线宽、字体族、原生 OMML 公式、画布越界、文本框重叠）。"""
    return await _call_sdk_tool(
        _sdk_audit_framework_pptx,
        {"pptx_path": pptx_path, "require_omml": require_omml},
    )


@mcp_server.tool()
async def render_pptx_to_png(pptx_path: str, export_pdf: bool = False) -> str:
    """将可编辑 .pptx 渲染为高分 PNG 预览图（可选同步导出矢量 PDF 供 LaTeX 嵌入）。"""
    return await _call_sdk_tool(
        _sdk_render_pptx_to_png,
        {"pptx_path": pptx_path, "export_pdf": export_pdf},
    )


# ============================================================================
# 8. 14 出版社 LaTeX 论文工程、8 大类写作规范与引文硬门禁 (15 tools)
# ============================================================================


@mcp_server.tool()
async def list_latex_venues() -> str:
    """列出全部 14 套官方国际出版商、顶会与预印本 LaTeX 投稿模板及别名。"""
    return await _call_sdk_tool(_sdk_list_latex_venues, {})


@mcp_server.tool()
async def collect_verified_evidence() -> str:
    """从当前共享白板与挂载工作区聚合已通过校验的方程、实验指标、图件路径与文献引用。"""
    return await _call_sdk_tool(_sdk_collect_verified_evidence, {})


@mcp_server.tool()
async def list_writing_norms() -> str:
    """L1 工具：列出内置的全部 8 大类论文写作规范技能包目录、主贡献判据、适用期刊与分节索引。"""
    return await _call_sdk_tool(_sdk_list_writing_norms, {})


@mcp_server.tool()
async def select_writing_norm(norm_id: str, secondary_norm_id: str = "") -> str:
    """L2 工具：选定并锁定本次论文使用的主/副写作规范技能包，返回 NORM.md 总架构与分节索引。"""
    return await _call_sdk_tool(
        _sdk_select_writing_norm,
        {"norm_id": norm_id, "secondary_norm_id": secondary_norm_id},
    )


@mcp_server.tool()
async def load_writing_norm_section(section: str, norm_id: str = "") -> str:
    """L3 工具：按需加载当前写作规范单个章节的详细写作要求、句式模板或检查表。"""
    return await _call_sdk_tool(
        _sdk_load_writing_norm_section,
        {"section": section, "norm_id": norm_id},
    )


@mcp_server.tool()
async def audit_writing_norm_compliance(project_dir: str, norm_id: str = "") -> str:
    """L4 工具：依据写作规范 `scripts/rule_spec.json` 对 LaTeX 工程执行零 Token 合规硬体检。"""
    return await _call_sdk_tool(
        _sdk_audit_writing_norm_compliance,
        {"project_dir": project_dir, "norm_id": norm_id},
    )


@mcp_server.tool()
async def init_latex_project(
    venue_type: str,
    title: str,
    abstract: str = "We present a verified optimal control framework.",
    project_name: str = "paper_draft",
    run_id: Optional[str] = None,
    figure_paths: Optional[list[str]] = None,
) -> str:
    """按 14 类国际出版商/顶会官方模板初始化模块化 LaTeX 论文工程（自动拷贝官方 .cls/.sty/.bst）。"""
    return await _call_sdk_tool(
        _sdk_init_latex_project,
        _clean_payload(
            {
                "venue_type": venue_type,
                "title": title,
                "abstract": abstract,
                "project_name": project_name,
                "run_id": run_id,
                "figure_paths": figure_paths,
            }
        ),
    )


@mcp_server.tool()
async def write_tex_section(project_dir: str, section_name: str, content: str) -> str:
    """分节写入或修订 LaTeX 工程的 `sections/<section_name>.tex`。"""
    return await _call_sdk_tool(
        _sdk_write_tex_section,
        {"project_dir": project_dir, "section_name": section_name, "content": content},
    )


@mcp_server.tool()
async def export_rag_bibtex(
    cite_keys: list[str],
    project_dir: Optional[str] = None,
    append: bool = True,
    enrich_metadata: bool = True,
) -> str:
    """从本地 RAG 知识库导出经核验的真实 BibTeX，并可选去重追加写入工程 `refs.bib`。"""
    return await _call_sdk_tool(
        _sdk_export_rag_bibtex,
        _clean_payload(
            {
                "cite_keys": cite_keys,
                "project_dir": project_dir,
                "append": append,
                "enrich_metadata": enrich_metadata,
            }
        ),
    )


@mcp_server.tool()
async def append_verified_bibtex(project_dir: str, bibtex_entries: str) -> str:
    """将已核验的 BibTeX 条目去重追加写入 LaTeX 工程的 `refs.bib`。"""
    return await _call_sdk_tool(
        _sdk_append_verified_bibtex,
        {"project_dir": project_dir, "bibtex_entries": bibtex_entries},
    )


@mcp_server.tool()
async def compile_latex_pdf(project_dir: str) -> str:
    """调用本机 TeX Live 2026（禁用 -shell-escape）安全编译 `main.tex` 为 PDF 并返回日志摘要。"""
    return await _call_sdk_tool(_sdk_compile_latex_pdf, {"project_dir": project_dir})


@mcp_server.tool()
async def audit_citation_portfolio(
    project_dir: str,
    paper_type: str = "research",
    target_journal: str = "",
    venue_type: str = "",
    min_target_journal_refs: int = DEFAULT_MIN_TARGET_JOURNAL_REFS,
) -> str:
    """确定性核验论文引文体系与 BibTeX 配额硬门禁（总量区间、目标投稿期刊最低引用篇数、幽灵引用检查）。"""
    return await _call_sdk_tool(
        _sdk_audit_citation_portfolio,
        {
            "project_dir": project_dir,
            "paper_type": paper_type,
            "target_journal": target_journal,
            "venue_type": venue_type,
            "min_target_journal_refs": min_target_journal_refs,
        },
    )


@mcp_server.tool()
async def audit_manuscript_pdf(
    project_dir: str,
    venue_type: str,
    refs_count_in_page_limit: bool = True,
    paper_type: str = "research",
    target_journal: str = "",
) -> str:
    """执行四重确定性成稿审计（源码体裁与声明 + 编译日志 + PyMuPDF 几何越界与页限 + 引文真值与配额）。"""
    return await _call_sdk_tool(
        _sdk_audit_manuscript_pdf,
        {
            "project_dir": project_dir,
            "venue_type": venue_type,
            "refs_count_in_page_limit": refs_count_in_page_limit,
            "paper_type": paper_type,
            "target_journal": target_journal,
        },
    )


@mcp_server.tool()
async def package_arxiv_submission(project_dir: str) -> str:
    """将已编译通过的 LaTeX 工程打包为符合 arXiv.org 规范的 `arxiv_submission.tar.gz`。"""
    return await _call_sdk_tool(_sdk_package_arxiv_submission, {"project_dir": project_dir})


@mcp_server.tool()
async def render_pdf_pages_preview(pdf_path: str, pages: Optional[list[int]] = None) -> str:
    """使用 PyMuPDF 将编译好的论文 PDF 渲染为高分 PNG 逐页预览图。"""
    return await _call_sdk_tool(
        _sdk_render_pdf_pages_preview,
        _clean_payload({"pdf_path": pdf_path, "pages": pages}),
    )


# ============================================================================
# 阶段 7：学术审查员（Reviewer）四层渐进规则与 L4 机械体检工具
# ============================================================================


@mcp_server.tool()
async def list_review_rules() -> str:
    """L1 工具：列出学术审查员内置的全部 L2/L3 审稿规则模块与科研审稿经验卡目录。"""
    return await _call_sdk_tool(_sdk_list_review_rules, {})


@mcp_server.tool()
async def load_review_rule(rule_id: str) -> str:
    """L2/L3 工具：按需加载指定审稿规则模块正文（self_audit / peer_review / domain_tracks / macro_logic_and_evidence / grammar_and_latex / experience_cards）。"""
    return await _call_sdk_tool(_sdk_load_review_rule, {"rule_id": rule_id})


@mcp_server.tool()
async def audit_manuscript_review_checks(
    target_path: str,
    mode: str = "self_audit",
) -> str:
    """L4 确定性审稿机械体检：对 .tex / LaTeX 目录 / .pdf / .docx / .md 执行全文 AI 腔、破折号、LaTeX L1–L12、未引用公式与统计规范快筛。"""
    return await _call_sdk_tool(
        _sdk_audit_manuscript_review_checks,
        {"target_path": target_path, "mode": mode},
    )


@mcp_server.tool()
async def save_review_report(
    report_markdown: str,
    filename: Optional[str] = None,
    mode: str = "self_audit",
) -> str:
    """将完整 Markdown 审稿报告落盘至隔离目录 `results/reviews/`（严禁修改稿件或源码）。"""
    return await _call_sdk_tool(
        _sdk_save_review_report,
        _clean_payload(
            {
                "report_markdown": report_markdown,
                "filename": filename,
                "mode": mode,
            }
        ),
    )


# ============================================================================
# 阶段 8：科研编程专员（Coder）本地私有代码库三层只读工具
# ============================================================================


@mcp_server.tool()
async def list_code_recipes(
    category: str = "",
    query: str = "",
    limit: int = 20,
) -> str:
    """L1 工具：按分类或关键词检索本地私有科研代码库清单（pinn / rl / parameterized_rl / optimal_control / ode_pde_fem / deep_learning / custom）。"""
    return await _call_sdk_tool(
        _sdk_list_code_recipes,
        {"category": category, "query": query, "limit": limit},
    )


@mcp_server.tool()
async def inspect_code_recipe(
    recipe_id: str,
    include_tree: bool = True,
) -> str:
    """L2 工具：查看指定代码配方的 recipe.md 改参指南与目录文件树。"""
    return await _call_sdk_tool(
        _sdk_inspect_code_recipe,
        {"recipe_id": recipe_id, "include_tree": include_tree},
    )


@mcp_server.tool()
async def read_code_recipe_file(
    recipe_id: str,
    relative_path: str,
    start_line: int = 1,
    end_line: int = 240,
) -> str:
    """L3 工具：按精确行号只读查看本地代码库中的目标源码片段。"""
    return await _call_sdk_tool(
        _sdk_read_code_recipe_file,
        {
            "recipe_id": recipe_id,
            "relative_path": relative_path,
            "start_line": start_line,
            "end_line": end_line,
        },
    )


def list_registered_tool_names() -> list[str]:
    """返回本 MCP Server 已注册的全部工具名称列表（用于自检与单元测试）。"""
    return sorted(mcp_server._tool_manager._tools.keys())


def main() -> None:
    parser = argparse.ArgumentParser(description="DynOpt-Master local deterministic research MCP server")
    parser.add_argument(
        "--transport",
        choices=("stdio", "sse", "streamable-http"),
        default="stdio",
        help="MCP transport mode (default: stdio)",
    )
    args = parser.parse_args()
    mcp_server.run(transport=args.transport)


if __name__ == "__main__":
    main()
