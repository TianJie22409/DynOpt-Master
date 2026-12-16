"""第 6 关 + 阶段二专员工具链零 Token 单元测试：三层护栏、HITL 审批、本地 JSONL 追踪、Illustrator 与 PaperWriter。"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

from agents import RunContextWrapper, ToolInputGuardrailData
from agents.tool_context import ToolContext
from pptx import Presentation
from pptx.util import Inches, Pt

from dynopt.agents import build_research_team
from dynopt.config import get_settings
from dynopt.context import RunState
from dynopt.guardrails import (
    audit_report_numerical_fidelity,
    check_sandbox_tool_budget,
    compute_budget_tool_guardrail,
    numerical_fidelity_output_guardrail,
)
from dynopt.hitl import HitlPolicy, evaluate_hitl_approval, make_sdk_needs_approval_hook
from dynopt.schemas import ProblemSpec, ResearchReport, VerificationMetrics, VerificationReport
from dynopt.tools.diagram import (
    audit_pptx_deterministic,
    check_script_protects_dl_framework,
    parse_dl_framework_catalog,
)
from dynopt.tools.paper import (
    create_modular_latex_project,
    run_four_layer_manuscript_audit,
    set_default_manuscripts_root,
)
from dynopt.tracing import enable_local_jsonl_tracing, reset_local_tracing


# ============================================================================
# 1. 确认已移除过严正则 InputGuardrail（改入 README 待做，避免误拦自由探索/读图）
# ============================================================================


def test_coordinator_has_no_overly_strict_input_guardrail() -> None:
    """验证 Coordinator 已移除强拦截式 InputGuardrail，而 Tool/Output 护栏保持生效。"""
    team = build_research_team(model="fake-zero-token")
    assert len(team.coordinator.input_guardrails) == 0
    assert len(team.coordinator.output_guardrails) >= 1


# ============================================================================
# 2. 第二层护栏：ToolGuardrail（算力硬上限 + AST 安全边界）
# ============================================================================


def test_tool_guardrail_rejects_excessive_budget_and_unsafe_code() -> None:
    """超限 EPOCHS / N_COLLOC / timeout / 非法 import 必须被 ToolGuardrail 拦截。"""
    v_ep = check_sandbox_tool_budget(
        "run_in_cuda_sandbox",
        {"code": "EPOCHS = 50000\nprint('hi')", "timeout_seconds": 60},
    )
    assert v_ep.allowed is False
    assert any("EPOCHS=50000" in item for item in v_ep.violations)

    v_col = check_sandbox_tool_budget(
        "run_in_cuda_sandbox",
        {"code": "N_COLLOC = 200000\nprint('hi')", "timeout_seconds": 60},
    )
    assert v_col.allowed is False
    assert any("N_COLLOC=200000" in item for item in v_col.violations)

    v_time = check_sandbox_tool_budget(
        "run_in_cuda_sandbox",
        {"code": "EPOCHS = 500\n", "timeout_seconds": 600},
    )
    assert v_time.allowed is False

    v_ast = check_sandbox_tool_budget(
        "run_in_cuda_sandbox",
        {"code": "import os\nprint(os.listdir('.'))", "timeout_seconds": 30},
    )
    assert v_ast.allowed is False

    v_ok = check_sandbox_tool_budget(
        "run_in_cuda_sandbox",
        {"code": "import numpy as np\nEPOCHS = 1000\nN_COLLOC = 2000\n", "timeout_seconds": 90},
    )
    assert v_ok.allowed is True

    # 验证 SDK @tool_input_guardrail 包装器返回 reject_content 行为
    tctx = ToolContext(
        context=RunState(),
        tool_name="run_in_cuda_sandbox",
        tool_call_id="call_guard_1",
        tool_arguments=json.dumps({"code": "EPOCHS = 99999\n", "timeout_seconds": 60}),
    )
    guard_out = compute_budget_tool_guardrail.guardrail_function(
        ToolInputGuardrailData(context=tctx, agent=None)  # type: ignore[arg-type]
    )
    assert guard_out.behavior["type"] == "reject_content"


# ============================================================================
# 3. 第三层护栏：OutputGuardrail（数值防幻觉 E6 审计）
# ============================================================================


def test_output_guardrail_detects_e6_tampered_metrics_and_false_pass() -> None:
    """篡改数值或把 FAIL 说成 PASS 必须抓出 E6_INTERPRETATION_HALLUCINATION，诚实报告放行。"""
    pass_vrep = VerificationReport(
        passed=True,
        failed_checks=[],
        metrics=VerificationMetrics(ode_rollout_max_error=1.2e-5, pde_residual_l2=3.0e-3),
        diagnostic_summary="PASS",
        actionable_fix_hints=[],
    )
    latest_metrics = {"J_total": 1.648, "wall_time_sec": 0.5}

    # 诚实报告 -> 通过
    honest = audit_report_numerical_fidelity(
        claimed_metrics={"J_total": 1.65, "ode_rollout_max_error": 1.2e-5},
        verification_report=pass_vrep,
        latest_metrics=latest_metrics,
        report_verification_passed=True,
        text_body="本次实验测得 J_total = 1.648，校验通过。",
    )
    assert honest.passed is True

    # 篡改 J_total（偏差远超 5%）-> E6 拦截
    tampered = audit_report_numerical_fidelity(
        claimed_metrics={"J_total": 0.123},
        verification_report=pass_vrep,
        latest_metrics=latest_metrics,
        report_verification_passed=True,
        text_body="本次实验测得 J_total = 0.123，校验通过。",
    )
    assert tampered.passed is False
    assert tampered.error_category == "E6_INTERPRETATION_HALLUCINATION"

    # 真实校验为 FAIL，但正文宣称“校验通过” -> E6 拦截
    fail_vrep = VerificationReport(
        passed=False,
        failed_checks=["ode_rollout_consistency"],
        metrics=VerificationMetrics(ode_rollout_max_error=0.95),
        error_category="E3_NUMERICAL_BC",
        diagnostic_summary="FAIL",
        actionable_fix_hints=["检查数值步长与控制律符号"],
    )
    false_pass = audit_report_numerical_fidelity(
        verification_report=fail_vrep,
        latest_metrics=latest_metrics,
        text_body="好消息，本次求解校验全部通过，误差极小。",
    )
    assert false_pass.passed is False
    assert false_pass.error_category == "E6_INTERPRETATION_HALLUCINATION"

    # 真实校验为 FAIL，但正文诚实说明“未通过校验” -> 放行
    honest_fail = audit_report_numerical_fidelity(
        verification_report=fail_vrep,
        latest_metrics=latest_metrics,
        report_verification_passed=False,
        text_body="本次求解未通过校验，归因为 E3_NUMERICAL_BC。",
    )
    assert honest_fail.passed is True

    # 验证 SDK @output_guardrail 装饰器返回 tripwire_triggered=True
    state = RunState(verification_report=fail_vrep, latest_metrics=latest_metrics)
    fake_report = ResearchReport(
        problem_id="p1",
        verification_passed=True,
        claimed_metrics={"J_total": 1.648},
        verified_conclusions=["假装通过"],
        empirical_observations=[],
        limitations_and_failure_modes=[],
        citations=[],
        figure_paths=[],
        markdown_body="校验通过。",
    )
    sdk_out = asyncio.run(
        numerical_fidelity_output_guardrail.guardrail_function(
            RunContextWrapper(state), None, fake_report
        )
    )
    assert sdk_out.tripwire_triggered is True


# ============================================================================
# 4. 分级人工审批（HITL Policy 与 SDK needs_approval 钩子）
# ============================================================================


def test_hitl_policy_and_sdk_approval_hook() -> None:
    """高危删除与长耗时重训练触发 HITL 审批，低风险常规任务自动放行。"""
    pol = HitlPolicy()

    req_del = evaluate_hitl_approval("delete_indexed_literature", {"cite_key": "lasry2007"}, policy=pol)
    assert req_del is not None and req_del.risk_level == "high"

    req_timeout = evaluate_hitl_approval(
        "run_in_cuda_sandbox", {"code": "print(1)", "timeout_seconds": 180}, policy=pol
    )
    assert req_timeout is not None and req_timeout.risk_level == "medium"

    req_epochs = evaluate_hitl_approval(
        "run_in_cuda_sandbox", {"code": "EPOCHS = 5000\n", "timeout_seconds": 90}, policy=pol
    )
    assert req_epochs is not None and req_epochs.risk_level == "medium"

    req_sp = evaluate_hitl_approval(
        "run_in_cuda_sandbox", {"code": "SELF_PLAY_ROUNDS = 12\n", "timeout_seconds": 90}, policy=pol
    )
    assert req_sp is not None and req_sp.risk_level == "medium"

    # 常规低风险沙盒运行 -> 自动放行（None）
    req_normal = evaluate_hitl_approval(
        "run_in_cuda_sandbox", {"code": "EPOCHS = 1000\n", "timeout_seconds": 60}, policy=pol
    )
    assert req_normal is None

    # 验证异步 SDK needs_approval 钩子
    hook = make_sdk_needs_approval_hook("run_in_cuda_sandbox", pol)
    assert asyncio.run(hook(None, {"code": "EPOCHS = 6000", "timeout_seconds": 60}, "c1")) is True
    assert asyncio.run(hook(None, {"code": "EPOCHS = 500", "timeout_seconds": 60}, "c2")) is False


# ============================================================================
# 5. 纯本地 JSONL 轨迹落盘器（含密钥脱敏，隔离 tmp_path 并完整清理状态）
# ============================================================================


def test_local_jsonl_tracing_writes_records_and_redacts_secrets(tmp_path: Path) -> None:
    """验证 LocalJsonlTracingProcessor 写盘与密钥脱敏，并在 finally 重置全局状态不污染其他测试。"""
    try:
        proc = enable_local_jsonl_tracing(traces_dir=tmp_path / "traces")
        fake_trace = SimpleNamespace(trace_id="tr_001", name="dynopt_unit_test", group_id="grp_1")
        fake_span = SimpleNamespace(
            trace_id="tr_001",
            span_id="sp_001",
            parent_id=None,
            started_at="2026-12-14T00:00:00Z",
            ended_at="2026-12-14T00:00:01Z",
            error=None,
            span_data={"type": "function", "name": "demo_tool", "MINIMAX_API_KEY": "sk-secret-12345"},
        )
        proc.on_trace_start(fake_trace)  # type: ignore[arg-type]
        proc.on_span_start(fake_span)  # type: ignore[arg-type]
        proc.on_span_end(fake_span)  # type: ignore[arg-type]
        proc.log_custom_event("hitl_decision", {"approved": True, "user_token": "tok-abc"})
        proc.on_trace_end(fake_trace)  # type: ignore[arg-type]

        log_file = proc.current_log_path
        assert log_file.is_file()
        lines = [json.loads(line) for line in log_file.read_text(encoding="utf-8").splitlines() if line.strip()]
        assert len(lines) == 5
        raw_text = log_file.read_text(encoding="utf-8")
        assert "sk-secret-12345" not in raw_text
        assert "tok-abc" not in raw_text
        assert "***REDACTED***" in raw_text
    finally:
        reset_local_tracing()


# ============================================================================
# 6. Illustrator 框架图工具链确定性单元测试（零拷贝保护 + OOXML 体检）
# ============================================================================


def test_illustrator_catalog_write_guard_and_pptx_audit(tmp_path: Path) -> None:
    """验证 dl_framework 动态发现、只读防改写护栏，以及 .pptx 线宽与画布越界体检。"""
    dl_dir = get_settings().dl_framework_dir
    if (dl_dir / "SKILL.md").is_file():
        catalog = parse_dl_framework_catalog(dl_dir)
        assert len(catalog) >= 11
        assert all(item["has_reference_md"] for item in catalog)

    # 只读防改写护栏：禁止写原目录或 *_skeleton.pptx
    bad_code_1 = f"prs.save(r'{dl_dir}\\script\\demo_skeleton.pptx')"
    assert len(check_script_protects_dl_framework(bad_code_1, dl_dir)) >= 1
    bad_code_2 = "prs.save('parallel_pinn_adaptive_loss_skeleton.pptx')"
    assert len(check_script_protects_dl_framework(bad_code_2, dl_dir)) >= 1
    good_code = "prs.save('framework_diagram.pptx')"
    assert check_script_protects_dl_framework(good_code, dl_dir) == []

    # 构造一份合规 .pptx -> PASS
    good_pptx = tmp_path / "good.pptx"
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    shp = slide.shapes.add_shape(1, Inches(1.0), Inches(1.0), Inches(3.0), Inches(1.5))
    shp.line.width = Pt(1.0)
    shp.text_frame.paragraphs[0].add_run().text = "PINN Solver"
    prs.save(str(good_pptx))

    good_rep = audit_pptx_deterministic(good_pptx)
    assert good_rep.xml_audit_passed is True
    assert good_rep.out_of_bounds_shapes == []

    # 构造一份越界且超粗线宽(4.0pt)的 .pptx -> FAIL
    bad_pptx = tmp_path / "bad.pptx"
    prs2 = Presentation()
    prs2.slide_width = Inches(13.333)
    prs2.slide_height = Inches(7.5)
    slide2 = prs2.slides.add_slide(prs2.slide_layouts[6])
    shp2 = slide2.shapes.add_shape(1, Inches(12.5), Inches(1.0), Inches(3.0), Inches(1.5))
    shp2.line.width = Pt(4.0)
    prs2.save(str(bad_pptx))

    bad_rep = audit_pptx_deterministic(bad_pptx)
    assert bad_rep.xml_audit_passed is False
    assert len(bad_rep.out_of_bounds_shapes) >= 1


# ============================================================================
# 7. PaperWriter 三体裁初始化与四重论文审计单元测试（隔离 tmp_path）
# ============================================================================


def test_paper_writer_init_three_venues_and_four_layer_audit_catches_defects(tmp_path: Path) -> None:
    """验证 3 套投稿骨架均可初始化，且四重审计能一次性抓出竖线、表题错位、压页作弊与幽灵引用。"""
    try:
        set_default_manuscripts_root(tmp_path / "manuscripts")

        for venue in ("elsevier", "ieee_journal", "conference"):
            proj_dir = create_modular_latex_project(
                venue,  # type: ignore[arg-type]
                title=f"Test {venue} Manuscript",
                project_name="unit_demo",
            )
            assert (proj_dir / "main.tex").is_file()
            assert (proj_dir / "sections" / "01_intro.tex").is_file()
            assert (proj_dir / "refs.bib").is_file()

        # 在 ieee_journal 工程中同时注入 4 类典型违例，验证审计器精准抓全
        ieee_dir = tmp_path / "manuscripts" / "unit_demo" / "ieee_journal"
        bad_sec = (
            r"\section{Numerical Experiments}" + "\n"
            r"We follow \cite{ghost_paper_2099}." + "\n"
            r"\vspace{-12pt}" + "\n"
            r"\begin{table}[t]" + "\n"
            r"\centering" + "\n"
            r"\begin{tabular}{|l|c|}" + "\n"
            r"\hline Method & Error \\ \hline" + "\n"
            r"\end{tabular}" + "\n"
            r"\caption{Caption mistakenly placed below table in IEEE}" + "\n"
            r"\end{table}" + "\n"
        )
        (ieee_dir / "sections" / "04_experiments.tex").write_text(bad_sec, encoding="utf-8")

        report = run_four_layer_manuscript_audit(ieee_dir, "ieee_journal")
        assert any("竖线" in s for s in report.style_violations)
        assert any("表题" in s for s in report.style_violations)
        assert any("vspace" in t for t in report.format_tampering_detected)
        assert any("ghost_paper_2099" in u for u in report.unverified_claims)
    finally:
        set_default_manuscripts_root(None)
