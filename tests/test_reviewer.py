"""学术审查员（Reviewer）零 Token 自动化单元测试套件（隔离 tmp_path，真实数据零污染）。"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import fitz
import numpy as np
from agents import FunctionTool, ModelSettings
from openai.types.shared import Reasoning
from PIL import Image

import dynopt.mcp_server as mcp_mod
from dynopt.agents import build_research_team
from dynopt.agents.common import normalize_target_agent
from dynopt.agents.reviewer import build_reviewer_instructions
from dynopt.context import RunState
from dynopt.tools.review import (
    list_review_rules_catalog,
    load_review_rule_content,
    run_manuscript_review_checks,
    write_isolated_review_report,
)
from dynopt.tools.workspace import reset_active_workspace_root, set_active_workspace_root

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_reviewer_agent_read_only_boundary_routing_and_budget() -> None:
    """验证 Reviewer 审写分离只读边界、直连别名路由、检索/计划模式隔离与完整思考预算。"""
    team = build_research_team(
        model="dummy-model",
        model_settings=ModelSettings(reasoning=Reasoning(effort="high")),
    )
    rev = team.reviewer
    rev_tools = {t.name for t in rev.tools if isinstance(t, FunctionTool)}

    # 1. 审写分离铁律：绝对不能挂载任何修改稿件、源码或运行终端/写沙盒的工具
    forbidden_write_tools = {
        "edit_workspace_file",
        "write_tex_section",
        "init_latex_project",
        "compile_latex_pdf",
        "run_workspace_command",
        "run_in_cuda_sandbox",
        "delete_indexed_literature",
        "package_arxiv_submission",
    }
    assert forbidden_write_tools.isdisjoint(rev_tools), f"Reviewer 违规挂载写工具: {forbidden_write_tools & rev_tools}"

    # 2. 核心审稿与确定性核验工具齐备
    expected_review_tools = {
        "list_review_rules",
        "load_review_rule",
        "audit_manuscript_review_checks",
        "save_review_report",
        "read_local_file",
        "read_document_file",
        "inspect_file_outline",
        "verify_symbolic_equations",
        "run_python_analysis",
        "verify_solution_artifacts",
        "audit_manuscript_pdf",
        "audit_citation_portfolio",
        "audit_writing_norm_compliance",
        "audit_nature_figure",
        "audit_framework_pptx",
        "verify_citation_doi",
        "render_pdf_pages_preview",
    }
    assert expected_review_tools.issubset(rev_tools)

    # 3. 完整思考预算与防幻觉输出护栏
    assert rev.model_settings is not None
    assert rev.model_settings.reasoning is not None
    assert rev.model_settings.reasoning.effort == "high"
    assert rev.model_settings.max_tokens == 16384
    assert len(rev.output_guardrails) >= 1

    # 4. 轻量 L1 提示词防 Token 爆炸
    l1_prompt = build_reviewer_instructions()
    assert len(l1_prompt) < 6500, f"Reviewer L1 prompt too heavy: {len(l1_prompt)}"
    assert "self_audit" in l1_prompt and "peer_review" in l1_prompt

    # 5. 中文/英文直连别名与续接路由
    for alias in ("Reviewer", "reviewer", "referee", "审查员", "审稿人", "内审", "外审"):
        assert normalize_target_agent(alias) == "Reviewer"
    assert team.resolve_starting_agent("Reviewer").name == "Reviewer"
    assert team.resolve_starting_agent("auto", active_agent_name="Reviewer", has_history=True).name == "Reviewer"

    # 6. Plan Mode 与仅本地文献库硬隔离
    plan_team = build_research_team(model="dummy-model", execution_mode="plan", local_literature_only=True)
    plan_tools = {t.name for t in plan_team.reviewer.tools if isinstance(t, FunctionTool)}
    assert "save_review_report" not in plan_tools
    assert "run_python_analysis" not in plan_tools
    assert "search_academic_papers" not in plan_tools
    assert "search_elsevier_literature" not in plan_tools


def test_review_rules_four_layer_catalog_and_run_state_roundtrip() -> None:
    """验证 templates/review_rules/ 六大模块全就绪、别名加载及 RunState 持久化往返。"""
    cat = list_review_rules_catalog()
    assert cat["status"] == "ok"
    assert cat["count"] == 6
    assert all(item["exists"] for item in cat["rules"])

    # 按标准 ID 与中文别名加载
    r_self = load_review_rule_content("自稿")
    assert r_self["status"] == "ok" and r_self["rule_id"] == "self_audit"
    assert "审写分离" in r_self["content"]

    r_peer = load_review_rule_content("外审")
    assert r_peer["status"] == "ok" and r_peer["rule_id"] == "peer_review"
    assert "Referee Report" in r_peer["content"]

    r_logic = load_review_rule_content("e05")
    assert r_logic["status"] == "ok" and r_logic["rule_id"] == "macro_logic_and_evidence"
    assert "E05" in r_logic["content"] and "R02" in r_logic["content"]

    # RunState 记录与恢复
    st = RunState()
    st.active_review_mode = "self_audit"
    st.loaded_review_rules = ["self_audit", "domain_tracks"]
    st.review_report_paths = ["results/reviews/2026-12-17_self_audit_report.md"]
    snap = st.compact_summary()
    st2 = RunState()
    st2.restore_from_summary(snap)
    assert st2.active_review_mode == "self_audit"
    assert st2.loaded_review_rules == ["self_audit", "domain_tracks"]
    assert st2.review_report_paths == ["results/reviews/2026-12-17_self_audit_report.md"]

    # L1 提示词自动标 [已读]
    prompt_with_read = build_reviewer_instructions(
        active_review_mode="self_audit",
        loaded_review_rules=["self_audit", "domain_tracks"],
    )
    assert "`self_audit` (L2_mode) [已读]" in prompt_with_read
    assert "`domain_tracks` (L3_reference) [已读]" in prompt_with_read


def test_deterministic_review_checks_tex_and_pdf_modes(tmp_path: Path) -> None:
    """验证 L4 确定性机械体检：Mode A 严查 AI 腔/破折号/LaTeX L1–L12，Mode B 降级风格项不教条扣分。"""
    proj = tmp_path / "manuscript"
    proj.mkdir()
    tex = proj / "main.tex"
    tex.write_text(
        r"""
\section{Introduction}
Our innovative and pioneering method achieves unprecedented breakthrough performance — far better than prior works — in all cases — without fail.
As shown in Figure \ref{fig:1} and Smith \cite{smith2024}, we use "straight quotes" and achieve p = 0.000 with score 84.2 ± 1.3.
TODO: add ablation table here. See Fig. ?? for details.
\begin{equation}\label{eq:unused_eq}
  \dot{x} = f(x, u)
\end{equation}
\includegraphics[width=0.9\linewidth]{fig1.png}
""",
        encoding="utf-8",
    )

    # Mode A（自稿内审）：严查 AI 腔、破折号、LaTeX、占位符与统计异常
    res_a = run_manuscript_review_checks(str(proj), mode="self_audit")
    assert res_a["status"] == "ok"
    rule_ids_a = {f["rule_id"] for f in res_a["findings"]}
    assert "CONSISTENCY_PLACEHOLDER" in rule_ids_a
    assert "LATEX_L3_BROKEN_REF" in rule_ids_a
    assert "STATS_IMPOSSIBLE_P" in rule_ids_a
    assert "STATS_UNDEFINED_PM" in rule_ids_a
    assert "LATEX_L10_UNREF_EQ" in rule_ids_a
    assert "LATEX_L8_RASTER_FIG" in rule_ids_a
    assert "LATEX_L4_TILDE_CITE" in rule_ids_a
    assert "LATEX_L5_TILDE_REF" in rule_ids_a
    assert "STYLE_AI_TONE_VOCAB" in rule_ids_a
    assert "STYLE_EM_DASH" in rule_ids_a
    assert res_a["ai_tone_scan"]["severity"] == "MAJOR"
    assert res_a["em_dash_scan"]["severity"] == "MAJOR"

    # Mode B（外部审稿）：保留硬缺陷，AI 腔与破折号降级为 INFO 不扣分
    res_b = run_manuscript_review_checks(str(proj), mode="peer_review")
    assert res_b["status"] == "ok"
    rule_ids_b = {f["rule_id"] for f in res_b["findings"]}
    assert "CONSISTENCY_PLACEHOLDER" in rule_ids_b
    assert "STATS_IMPOSSIBLE_P" in rule_ids_b
    assert "STYLE_AI_TONE_VOCAB" not in rule_ids_b
    assert "STYLE_EM_DASH" not in rule_ids_b
    assert res_b["ai_tone_scan"]["severity"] == "INFO"
    assert res_b["em_dash_scan"]["severity"] == "INFO"

    # PDF 全量扫描测试
    pdf_path = tmp_path / "draft.pdf"
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), "We are the first to get p = 0.000 with 91.2 +/- 0.5 and TODO check.")
    doc.save(str(pdf_path))
    doc.close()
    res_pdf = run_manuscript_review_checks(str(pdf_path), mode="self_audit")
    assert res_pdf["status"] == "ok"
    assert any(f["rule_id"] == "CONSISTENCY_PLACEHOLDER" for f in res_pdf["findings"])
    assert any(f["rule_id"] == "STATS_IMPOSSIBLE_P" for f in res_pdf["findings"])


def test_isolated_review_report_save_and_mcp_tools(tmp_path: Path) -> None:
    """验证报告只允许写入 results/reviews/ 隔离目录（防穿越），以及 MCP 工具端到端调用。"""
    tok = set_active_workspace_root(tmp_path)
    try:
        # 即使传入路径穿越文件名，也会被剥离到 results/reviews/ 内，绝不污染 manuscript/
        res = write_isolated_review_report(
            "# Self Audit Report\n\n- CRITICAL: 0\n",
            filename="../../manuscript/main.tex",
            mode="self_audit",
        )
        assert res["status"] == "ok"
        saved = Path(res["report_path"])
        assert saved.is_file()
        assert (tmp_path / "results" / "reviews").resolve() in saved.parents
        assert not (tmp_path / "manuscript" / "main.tex").exists()
    finally:
        reset_active_workspace_root(tok)

    # MCP Server 端到端调用
    async def _run_mcp() -> None:
        mcp_mod.reset_mcp_session(clear_workspace=True)
        await mcp_mod.set_project_workspace(str(tmp_path))
        listed = json.loads(await mcp_mod.list_review_rules())
        assert listed["count"] == 6
        loaded = json.loads(await mcp_mod.load_review_rule("peer_review"))
        assert loaded["status"] == "ok" and loaded["rule_id"] == "peer_review"
        state_snap = json.loads(await mcp_mod.get_run_state())
        assert state_snap["summary"]["active_review_mode"] == "peer_review"
        assert "peer_review" in state_snap["summary"]["loaded_review_rules"]
        saved_mcp = json.loads(await mcp_mod.save_review_report("# Peer Review\n", mode="peer_review"))
        assert saved_mcp["status"] == "ok"
        assert (tmp_path / "results" / "reviews").resolve() in Path(saved_mcp["report_path"]).resolve().parents
        mcp_mod.reset_mcp_session(clear_workspace=True)

    asyncio.run(_run_mcp())


def test_reviewer_logos_and_frontend_dist_assets() -> None:
    """验证 Reviewer 4 套候选 Logo + 激活默认图标均满足 512x512 RGBA #0066CC 规范，且前端产物包含 Reviewer。"""
    logos_dir = PROJECT_ROOT / "static" / "logos"
    required = [
        logos_dir / "agent-reviewer.png",
        logos_dir / "agent-reviewer.webp",
        logos_dir / "reviewer-candidates" / "reviewer-A_eye.png",
        logos_dir / "reviewer-candidates" / "reviewer-B_scales.png",
        logos_dir / "reviewer-candidates" / "reviewer-C_manuscript.png",
        logos_dir / "reviewer-candidates" / "reviewer-D_diamond.png",
        logos_dir / "reviewer-candidates" / "preview_sheet.png",
    ]
    for p in required:
        assert p.is_file(), f"缺少图标资产: {p}"
        if p.name.startswith(("agent-reviewer", "reviewer-")) and p.suffix == ".png":
            im = Image.open(p)
            assert im.size == (512, 512) and im.mode == "RGBA"
            arr = np.array(im)
            mask = arr[..., 3] > 240
            rgb = np.median(arr[mask][..., :3], axis=0).astype(int)
            assert tuple(rgb.tolist()) == (0, 102, 204), f"{p.name} 颜色偏离 #0066CC: {rgb}"

    dist_assets = list((PROJECT_ROOT / "static" / "dist" / "assets").glob("index-*.js"))
    assert dist_assets, "缺少编译后的前端主产物 index-*.js"
    bundle_text = "\n".join(f.read_text(encoding="utf-8", errors="ignore") for f in dist_assets)
    assert "agent-reviewer.webp" in bundle_text
    assert "学术审查" in bundle_text
