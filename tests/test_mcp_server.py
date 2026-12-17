"""DynOpt-Master 本地 stdio MCP 服务端零 Token 自动化测试套件（真实数据零污染守卫）。"""

from __future__ import annotations

import ast
import asyncio
import json
import os
import sys
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

import dynopt.mcp_server as mcp_mod
from dynopt.knowledge import (
    KnowledgeBase,
    KnowledgeStore,
    LocalLexicalReranker,
    set_default_knowledge_base,
)
from dynopt.memory import ResearchMemoryStore, set_default_memory_store
from dynopt.sandbox.runner import LocalCudaSandbox
from dynopt.sandbox.tools import set_default_sandbox
from dynopt.verifiers.tools import set_default_verifier_runs_dir

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _snapshot_real_data() -> dict[str, tuple[int, int]]:
    snap: dict[str, tuple[int, int]] = {}
    for rel in ("data/knowledge.sqlite", "data/memory.sqlite", "data/research_memory.sqlite", "data/app.sqlite"):
        p = PROJECT_ROOT / rel
        if p.is_file():
            st = p.stat()
            snap[rel] = (st.st_size, st.st_mtime_ns)
    return snap


def test_mcp_server_tool_registry_and_decoupling() -> None:
    """确认全部核心科研工具已注册且 mcp_server.py 严格零 Web 框架依赖。"""
    names = set(mcp_mod.list_registered_tool_names())
    expected_core = {
        "get_run_state",
        "reset_run_state",
        "set_project_workspace",
        "load_math_convention_section",
        "derive_optimal_control_system",
        "verify_symbolic_equations",
        "route_optimization_problem",
        "list_solver_templates",
        "read_solver_template",
        "run_in_cuda_sandbox",
        "run_python_analysis",
        "verify_solution_artifacts",
        "record_pitfall_card",
        "list_indexed_literature",
        "search_research_literature",
        "ingest_local_paper",
        "search_academic_papers",
        "verify_citation_doi",
        "download_and_ingest_arxiv",
        "save_research_memory",
        "search_research_memory",
        "delete_research_memory",
        "list_control_plot_catalog",
        "plot_control_trajectories",
        "list_nature_figure_resources",
        "load_nature_figure_guide",
        "audit_nature_figure",
        "list_framework_templates",
        "load_framework_spec",
        "read_research_architecture",
        "run_diagram_script",
        "audit_framework_pptx",
        "render_pptx_to_png",
        "list_latex_venues",
        "collect_verified_evidence",
        "list_writing_norms",
        "select_writing_norm",
        "load_writing_norm_section",
        "audit_writing_norm_compliance",
        "init_latex_project",
        "write_tex_section",
        "export_rag_bibtex",
        "append_verified_bibtex",
        "compile_latex_pdf",
        "audit_citation_portfolio",
        "audit_manuscript_pdf",
        "package_arxiv_submission",
        "render_pdf_pages_preview",
        "list_review_rules",
        "load_review_rule",
        "audit_manuscript_review_checks",
        "save_review_report",
    }
    missing = expected_core - names
    assert not missing, f"MCP Server 缺少核心工具: {sorted(missing)}"

    src = (PROJECT_ROOT / "dynopt" / "mcp_server.py").read_text(encoding="utf-8")
    tree = ast.parse(src, filename="dynopt/mcp_server.py")
    forbidden = {"fastapi", "uvicorn", "starlette", "app"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] not in forbidden
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.split(".")[0] not in forbidden


def test_mcp_server_derive_guardrail_sandbox_and_verify(tmp_path: Path) -> None:
    """端到端测试：推导 + 自动路由 -> 白板零参数符号核验 -> 算力/AST 护栏拦截 -> 沙盒求解 -> 零参数硬校验。"""
    before_real = _snapshot_real_data()
    iso_runs = tmp_path / "runs"
    iso_runs.mkdir(parents=True, exist_ok=True)
    set_default_sandbox(LocalCudaSandbox(science_python=Path(sys.executable), runs_dir=iso_runs))
    set_default_verifier_runs_dir(iso_runs)
    mcp_mod.reset_mcp_session(clear_workspace=True)

    try:
        async def _scenario() -> None:
            reset_res = json.loads(await mcp_mod.reset_run_state(user_prompt="1D LQR MCP test", clear_workspace=True))
            assert reset_res["status"] == "ok"

            derive_res = json.loads(
                await mcp_mod.derive_optimal_control_system(
                    problem_type="optimal_control",
                    state_vars=["x1", "x2"],
                    control_vars=["u"],
                    dynamics_exprs=["x2", "-x1 - 0.2*x2 + u"],
                    running_cost_expr="0.5*(x1**2 + x2**2 + u**2)",
                    terminal_cost_expr="0.5*(x1**2 + x2**2)",
                    horizon_type="finite",
                    time_span=[0.0, 5.0],
                    initial_state=[1.0, 0.0],
                    problem_id="mcp_lqr_2d",
                    title="2D LQR MCP Test",
                )
            )
            assert derive_res["status"] == "ok"
            assert derive_res["routing_plan"]["primary_paradigm"] == "lqr_riccati"
            assert "tpl_lqr_riccati.py" in derive_res["routing_plan"]["template_ids"]

            # 零参数符号反向核验（自动读取白板）
            sym_ver = json.loads(await mcp_mod.verify_symbolic_equations())
            assert sym_ver["passed"] is True

            # 算力与安全护栏拦截测试
            blocked_ast = json.loads(await mcp_mod.run_in_cuda_sandbox(code="import os\nprint(os.getcwd())"))
            assert blocked_ast["blocked_by_security"] is True
            assert blocked_ast["success"] is False

            blocked_budget = json.loads(
                await mcp_mod.run_in_cuda_sandbox(code="EPOCHS = 99999\nx = 1", timeout_seconds=30.0)
            )
            assert blocked_budget["status"] == "rejected_by_tool_guardrail"
            assert blocked_budget["success"] is False

            # 直接通过 MCP 读取真实白盒模板并在隔离沙盒执行，验收完整三件套产物与零参数硬校验
            lqr_code = await mcp_mod.read_solver_template("tpl_lqr_riccati.py")
            assert "# [AGENT_EDIT_ZONE]" in lqr_code
            run_res = json.loads(
                await mcp_mod.run_in_cuda_sandbox(code=lqr_code, run_id="mcp_lqr_run", timeout_seconds=30.0)
            )
            assert run_res["success"] is True, run_res
            assert run_res["run_id"] == "mcp_lqr_run"

            # 零参数硬校验（自动从白板补全 run_id + problem_spec + symbolic_derivation）
            ver_res = json.loads(await mcp_mod.verify_solution_artifacts())
            assert ver_res["passed"] is True, ver_res

            state_res = json.loads(await mcp_mod.get_run_state(include_full_specs=True))
            assert state_res["summary"]["run_id"] == "mcp_lqr_run"
            assert state_res["summary"]["verification_passed"] is True
            assert "problem_spec" in state_res and "verification_report" in state_res

        asyncio.run(_scenario())
    finally:
        set_default_sandbox(None)
        set_default_verifier_runs_dir(None)
        mcp_mod.reset_mcp_session(clear_workspace=True)

    assert _snapshot_real_data() == before_real


def test_mcp_server_isolated_memory_rag_and_workspace(tmp_path: Path) -> None:
    """验证长期记忆、本地论文入库检索与外部工作区挂载/解除在隔离环境中完全正常且零污染真实数据。"""
    before_real = _snapshot_real_data()
    iso_kb = KnowledgeBase(
        store=KnowledgeStore(tmp_path / "knowledge.sqlite"),
        embedding_client=None,
        rerank_client=LocalLexicalReranker(),
    )
    iso_mem = ResearchMemoryStore(tmp_path / "memory.sqlite")
    set_default_knowledge_base(iso_kb)
    set_default_memory_store(iso_mem)
    mcp_mod.reset_mcp_session(clear_workspace=True)

    try:
        async def _scenario() -> None:
            # 长期记忆 CRUD
            saved = json.loads(
                await mcp_mod.save_research_memory(
                    key="mcp_pref_journal",
                    content="Prefer Automatica Elsevier template",
                    category="preference",
                    importance=4,
                )
            )
            assert saved["status"] == "ok"
            found = json.loads(await mcp_mod.search_research_memory(query="Automatica"))
            assert found["count"] >= 1
            deleted = json.loads(await mcp_mod.delete_research_memory(key="mcp_pref_journal"))
            assert deleted["deleted"] is True

            # 外部工作区挂载与本地文献入库检索
            ws_dir = tmp_path / "paper_ws"
            ws_dir.mkdir(parents=True, exist_ok=True)
            mount_res = json.loads(await mcp_mod.set_project_workspace(str(ws_dir)))
            assert mount_res["status"] == "ok"
            assert mcp_mod.get_mcp_workspace_root() == ws_dir.resolve()

            bad_mount = json.loads(await mcp_mod.set_project_workspace(str(tmp_path / "nonexistent_dir")))
            assert bad_mount["status"] == "error"

            sample_md = ws_dir / "impulsive_qvi_note.md"
            sample_md.write_text(
                "# Impulsive Control QVI Note\n\n"
                "For hybrid impulsive optimal control, the quasi-variational inequality (QVI) couples "
                "continuous HJB evolution with the impulse intervention operator M V(x).\n",
                encoding="utf-8",
            )
            ing_res = json.loads(await mcp_mod.ingest_local_paper(str(sample_md), corpus_type="paper"))
            assert ing_res["status"] == "ok"

            listed = json.loads(await mcp_mod.list_indexed_literature())
            assert listed["total_documents"] == 1

            searched = json.loads(await mcp_mod.search_research_literature(query="quasi-variational inequality impulse"))
            assert searched["grounded"] is True
            assert len(searched["hits"]) >= 1

            unmount_res = json.loads(await mcp_mod.set_project_workspace(""))
            assert unmount_res["status"] == "ok"
            assert mcp_mod.get_mcp_workspace_root() is None

        asyncio.run(_scenario())
    finally:
        set_default_knowledge_base(None)
        set_default_memory_store(None)
        mcp_mod.reset_mcp_session(clear_workspace=True)

    assert _snapshot_real_data() == before_real


def test_mcp_server_stdio_subprocess_handshake() -> None:
    """通过真实子进程 + MCP stdio 客户端验证 JSON-RPC 握手、工具发现与目录查询零 stdout 污染。"""
    before_real = _snapshot_real_data()

    async def _run_stdio() -> None:
        env = dict(os.environ)
        env["PYTHONPATH"] = str(PROJECT_ROOT)
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONUTF8"] = "1"
        params = StdioServerParameters(
            command=sys.executable,
            args=["-B", "-m", "dynopt.mcp_server"],
            env=env,
        )
        async with stdio_client(params) as (read_stream, write_stream):
            async with ClientSession(read_stream, write_stream) as session:
                init = await session.initialize()
                assert init.server_info.name == "dynopt-master"

                tools_resp = await session.list_tools()
                tool_names = {t.name for t in tools_resp.tools}
                assert len(tool_names) >= 48
                assert "derive_optimal_control_system" in tool_names
                assert "verify_solution_artifacts" in tool_names

                conv = await session.call_tool("load_math_convention_section", {"section": "index"})
                conv_data = json.loads(conv.content[0].text)
                assert conv_data["status"] == "ok"
                assert len(conv_data["sections"]) >= 15

                venues = await session.call_tool("list_latex_venues", {})
                venues_data = json.loads(venues.content[0].text)
                assert venues_data["status"] == "ok"
                assert venues_data["total_venues"] >= 14

                norms = await session.call_tool("list_writing_norms", {})
                norms_data = json.loads(norms.content[0].text)
                assert norms_data["status"] == "ok"
                assert norms_data["total"] >= 8

    asyncio.run(_run_stdio())
    assert _snapshot_real_data() == before_real
