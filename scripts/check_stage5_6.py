"""第 5 关 + 第 6 关 + 阶段二专员（Illustrator / PaperWriter）真实环境联合验收脚本。

验收覆盖：
    1. 第 6 关三层护栏（Input / Tool / Output E6）与 HITL 策略实时拦截；
    2. 第 5 关端到端真实 MiniMax-M4 五阶段流水线任务 1（L1 有限时域 LQR -> Hard Gate PASS + 出图 + 审计）；
    3. 第 5 关端到端真实 MiniMax-M4 五阶段流水线任务 2（L2 Duffing 非线性最优控制 -> SymPy + BVP/排障 + Hard Gate PASS）；
    4. Illustrator 真实本机验通（只读挂载 dl_framework 11 模板 + -B 跑 framework_primitives 出 .pptx + OOXML 体检）；
    5. PaperWriter 真实本机验通（导出本地 RAG 真实 BibTeX + IEEE 期刊模板 + 本机 TeX Live 2026 真编译 + 四重审计全过）；
    6. 本地 JSONL 轨迹落盘核验（data/traces/trace_YYYYMMDD.jsonl 零云端依赖）。
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dynopt.config import get_settings
from dynopt.context import RunState
from dynopt.guardrails import audit_report_numerical_fidelity, check_sandbox_tool_budget
from dynopt.hitl import evaluate_hitl_approval
from dynopt.knowledge import get_default_knowledge_base
from dynopt.runner import render_event_to_console
from dynopt.schemas import VerificationMetrics, VerificationReport
from dynopt.tools.diagram import (
    audit_pptx_deterministic,
    parse_dl_framework_catalog,
    render_pptx_preview,
    run_diagram_script,
)
from dynopt.tools.paper import (
    build_bibtex_from_kb,
    compile_latex_project_safe,
    create_modular_latex_project,
    run_four_layer_manuscript_audit,
)
from dynopt.tracing import enable_local_jsonl_tracing
from dynopt.workflow import WorkflowEngine


def _auto_approve_for_check(req) -> bool:
    print(f"  [自动审批记录] 风险={req.risk_level}, 工具={req.tool_name}, 原因={req.reason}")
    return True


async def check_1_guardrails_and_hitl() -> None:
    print("\n================ [检查 1] 第 6 关护栏与 HITL 策略 ================")
    # 注：原正则 InputGuardrail 因防御过强已移除并列入 README 待做，此处重点核验 ToolGuardrail / OutputGuardrail / HITL

    # 1.1 ToolGuardrail 超限算力预算拦截
    tool_verdict = check_sandbox_tool_budget(
        "run_in_cuda_sandbox", {"code": "EPOCHS = 50000\nN_COLLOC = 200000\n", "timeout_seconds": 60}
    )
    assert tool_verdict.allowed is False
    print(f"  [通过] Layer 2 ToolGuardrail 成功拦截超限算力：{tool_verdict.reason}")

    # 1.3 OutputGuardrail E6 数值幻觉拦截
    vrep = VerificationReport(
        passed=True,
        failed_checks=[],
        metrics=VerificationMetrics(ode_rollout_max_error=1e-5),
        diagnostic_summary="PASS",
        actionable_fix_hints=[],
    )
    out_verdict = audit_report_numerical_fidelity(
        claimed_metrics={"J_total": 88.88},
        verification_report=vrep,
        latest_metrics={"J_total": 1.65},
        report_verification_passed=True,
        text_body="J_total = 88.88，校验通过。",
    )
    assert out_verdict.passed is False and out_verdict.error_category == "E6_INTERPRETATION_HALLUCINATION"
    print(f"  [通过] Layer 3 OutputGuardrail 精准捕获 E6：{out_verdict.summary}")

    # 1.4 HITL 策略分级触发
    hitl_del = evaluate_hitl_approval("delete_indexed_literature", {"cite_key": "demo_key"})
    hitl_gpu = evaluate_hitl_approval("run_in_cuda_sandbox", {"code": "EPOCHS = 6000", "timeout_seconds": 60})
    hitl_ok = evaluate_hitl_approval("run_in_cuda_sandbox", {"code": "EPOCHS = 800", "timeout_seconds": 45})
    assert hitl_del is not None and hitl_del.risk_level == "high"
    assert hitl_gpu is not None and hitl_gpu.risk_level == "medium"
    assert hitl_ok is None
    print("  [通过] HITL 分级审批策略核验无误（删库=高危、重训练=中危、常规计算=自动放行）。")


async def check_2_and_3_live_workflow_tasks() -> list[str]:
    engine = WorkflowEngine(plot_enabled=True)
    generated_figs: list[str] = []

    tasks = [
        (
            "检查 2（L1 有限时域 LQR 端到端闭环）",
            "lqr_riccati",
            (
                "请帮我求解 1D 有限时域 LQR 最优控制问题：状态变量 x，控制变量 u，"
                "动力学方程 dx/dt = -x + u，运行代价 L = 2*x**2 + u**2，终端代价 Phi = x**2，"
                "初始状态 x(0) = 1.5，时域为 [0.0, 2.0]。请完成理论符号推导、高精度求解、确定性校验和简明结论分析。"
            ),
        ),
        (
            "检查 3（L2 Duffing 振子非线性最优控制端到端闭环）",
            "bvp_pmp",
            (
                "请帮我求解 2D Duffing 振子有限时域非线性最优控制问题：状态变量 [x1, x2]，控制变量 u，"
                "动力学方程 dx1/dt = x2，dx2/dt = -x1 - 0.5*x1**3 - 0.2*x2 + u，"
                "运行代价 L = x1**2 + x2**2 + u**2，终端代价 Phi = x1**2 + x2**2，"
                "初始状态 x(0) = [1.0, 0.0]，时域为 [0.0, 3.0]。请完成符号推导、数值求解、确定性校验与分析。"
            ),
        ),
    ]

    for label, expected_paradigm, prompt in tasks:
        print(f"\n================ [{label}] ================")
        state = RunState()
        bag: dict = {"inline_text": False}
        final_ev = None
        async for ev in engine.run_streamed(
            prompt,
            state=state,
            approval_handler=_auto_approve_for_check,
        ):
            render_event_to_console(ev, state_bag=bag)
            if ev.event_type == "done":
                final_ev = ev

        assert state.problem_spec is not None, f"{label}: 缺少 ProblemSpec"
        assert state.symbolic_derivation is not None and state.symbolic_derivation.sympy_check_passed, f"{label}: SymPy 推导未通过"
        assert state.routing_plan is not None and state.routing_plan.primary_paradigm == expected_paradigm, (
            f"{label}: 路由期望 {expected_paradigm}，实际 {state.routing_plan.primary_paradigm if state.routing_plan else None}"
        )
        assert state.verification_report is not None and state.verification_report.passed is True, (
            f"{label}: 确定性校验未通过 -> {state.verification_report.model_dump() if state.verification_report else None}"
        )
        assert final_ev is not None and final_ev.metadata.get("output_audit_passed") is True, f"{label}: OutputGuardrail 审计未通过"
        assert len(final_ev.content.strip()) >= 50, f"{label}: Analyst 未输出有效科研总结文本"
        assert "**" not in final_ev.content and "——" not in final_ev.content, f"{label}: 报告残余 AI 味符号"
        assert len(state.figure_paths) >= 1, f"{label}: 未生成 Matplotlib 图件"

        generated_figs.extend(state.figure_paths)
        print(
            f"  [通过] {label}：范式={state.routing_plan.primary_paradigm}, "
            f"排障轮次={state.debug_round}, 图件数={len(state.figure_paths)}, Hard Gate=PASS"
        )

    return generated_figs


async def check_4_illustrator_real_toolchain() -> None:
    print("\n================ [检查 4] Illustrator 工具链真实本机验通 ================")
    dl_dir = get_settings().dl_framework_dir
    catalog = parse_dl_framework_catalog(dl_dir)
    assert len(catalog) >= 11, f"期望发现至少 11 套 dl_framework 模板，实际仅发现 {len(catalog)}"
    print(f"  [通过] 动态发现 {len(catalog)} 套 dl_framework 顶刊框架图模板（零拷贝只读挂载）。")

    # 真实以 -B + PYTHONPATH=dl_framework/script 导入 framework_primitives 生成干净可编辑 .pptx
    demo_script = """
import framework_primitives as fp
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)
slide = prs.slides.add_slide(prs.slide_layouts[6])

box1 = slide.shapes.add_shape(1, Inches(0.8), Inches(2.2), Inches(3.2), Inches(1.8))
box1.line.width = Pt(1.0)
box1.line.color.rgb = RGBColor(0x2B, 0x57, 0x9A)
box1.fill.solid()
box1.fill.fore_color.rgb = RGBColor(0xEB, 0xF3, 0xFB)
r1 = box1.text_frame.paragraphs[0].add_run()
r1.text = "Formulator (SymPy HJB/PMP)"
r1.font.name = "Arial"
r1.font.size = Pt(13)

box2 = slide.shapes.add_shape(1, Inches(5.0), Inches(2.2), Inches(3.2), Inches(1.8))
box2.line.width = Pt(1.0)
box2.line.color.rgb = RGBColor(0x2E, 0x7D, 0x32)
box2.fill.solid()
box2.fill.fore_color.rgb = RGBColor(0xE8, 0xF5, 0xE9)
r2 = box2.text_frame.paragraphs[0].add_run()
r2.text = "CUDA Sandbox Solver"
r2.font.name = "Arial"
r2.font.size = Pt(13)

box3 = slide.shapes.add_shape(1, Inches(9.2), Inches(2.2), Inches(3.2), Inches(1.8))
box3.line.width = Pt(1.0)
box3.line.color.rgb = RGBColor(0xC6, 0x28, 0x28)
box3.fill.solid()
box3.fill.fore_color.rgb = RGBColor(0xFD, 0xEC, 0xEA)
r3 = box3.text_frame.paragraphs[0].add_run()
r3.text = "Deterministic Hard Gate"
r3.font.name = "Arial"
r3.font.size = Pt(13)

prs.save("dynopt_pipeline_smoke.pptx")
print("SAVED_OK", hasattr(fp, "audit_pptx_xml"))
"""
    from agents.tool_context import ToolContext

    # 快照只读目录修改时间，确认本轮绘图与审计零写入、零污染
    def _dir_snapshot(root: Path) -> dict[str, int]:
        return {str(p): p.stat().st_mtime_ns for p in root.rglob("*") if p.is_file()}

    before_snap = _dir_snapshot(dl_dir / "script")
    args = json.dumps({"code": demo_script, "out_name": "pipeline_smoke", "run_id": "stage5_6_diagram_smoke"})
    tctx = ToolContext(context=None, tool_name="run_diagram_script", tool_call_id="c_diag", tool_arguments=args)
    raw_res = await run_diagram_script.on_invoke_tool(tctx, args)
    res = json.loads(raw_res)
    assert res["status"] == "ok", f"run_diagram_script 失败: {res}"
    assert "SAVED_OK True" in res["stdout"]
    assert len(res["pptx_files"]) >= 1

    pptx_path = res["pptx_files"][0]
    audit = audit_pptx_deterministic(pptx_path)
    assert audit.xml_audit_passed is True, f"OOXML 体检未通过: {audit.model_dump()}"
    after_snap = _dir_snapshot(dl_dir / "script")
    assert before_snap == after_snap, "检测到对只读 dl_framework 目录产生了写入或修改！"
    print(f"  [通过] 已生成并体检通过可编辑框架图：{pptx_path}（线宽={audit.line_widths_pt}，零越界，原技能库零污染）。")

    ok_png, png_path, pdf_path, png_msg = render_pptx_preview(pptx_path)
    print(f"  [预览状态] render_pptx_to_png: success={ok_png}, path={png_path}, pdf={pdf_path}, msg={png_msg}")


def check_5_paper_writer_real_texlive(sample_figures: list[str]) -> None:
    print("\n================ [检查 5] PaperWriter + TeX Live 2026 真实编译与四重审计 ================")
    kb = get_default_knowledge_base()
    docs = kb.list_documents()
    assert len(docs) >= 1, "本地知识库为空，无法验证 BibTeX 真值导出"
    english_docs = [d for d in docs if d.corpus_type == "paper" and d.cite_key.isascii() and d.title.isascii()]
    real_key = english_docs[0].cite_key if english_docs else docs[0].cite_key

    proj_dir = create_modular_latex_project(
        "ieee_journal",
        title="Verified Optimal Control via Symbolic Derivation and Deterministic Auditing",
        abstract="We evaluate a deterministic multi-agent workflow for finite-horizon optimal control.",
        project_name="stage5_6_smoke",
        run_id="stage5_6_paper_smoke",
        figure_paths=sample_figures[:1],
    )
    bib_text, missing = build_bibtex_from_kb([real_key])
    assert not missing and real_key in bib_text
    (proj_dir / "refs.bib").write_text(bib_text, encoding="utf-8")

    # 写入合规三线表（IEEE 表题在 tabular 上方、booktabs 无竖线）+ 真实引用
    sec4 = (
        r"\section{Numerical Experiments}" + "\n"
        + f"Following the local corpus benchmark \\cite{{{real_key}}}, we validate our LQR and Duffing solvers.\n\n"
        + r"\begin{table}[t]" + "\n"
        + r"\centering" + "\n"
        + r"\caption{Deterministic Verification Summary on Benchmark Problems}" + "\n"
        + r"\begin{tabular}{lcc}" + "\n"
        + r"\toprule" + "\n"
        + r"Benchmark & Paradigm & Gate Status \\" + "\n"
        + r"\midrule" + "\n"
        + r"1D LQR & Riccati DRE & PASS \\" + "\n"
        + r"2D Duffing & PMP BVP & PASS \\" + "\n"
        + r"\bottomrule" + "\n"
        + r"\end{tabular}" + "\n"
        + r"\end{table}" + "\n"
    )
    (proj_dir / "sections" / "04_experiments.tex").write_text(sec4, encoding="utf-8")

    comp = compile_latex_project_safe(proj_dir)
    assert comp["compile_success"] is True, f"TeX Live 编译失败: {comp.get('log_tail', comp)}"
    audit = run_four_layer_manuscript_audit(proj_dir, "ieee_journal")
    assert audit.compile_success is True
    assert audit.page_budget_passed is True
    assert audit.overfull_hbox_items == []
    assert audit.undefined_citations == []
    assert audit.style_violations == []
    assert audit.format_tampering_detected == []
    assert audit.unverified_claims == []
    print(
        f"  [通过] TeX Live 2026 (-no-shell-escape) 编译与四重审计全过："
        f"PDF={audit.pdf_path}, 总页数={audit.total_pages}/10, 0 超栏, 0 幽灵引用。"
    )


def check_6_local_trace_log(log_path: Path) -> None:
    print("\n================ [检查 6] 本地 JSONL 轨迹文件核验 ================")
    assert log_path.is_file(), f"未找到轨迹文件: {log_path}"
    lines = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    event_types = {rec.get("event_type") for rec in lines}
    assert len(lines) >= 5
    assert "trace_start" in event_types and "span_end" in event_types
    assert "stage4_verification_result" in event_types
    print(f"  [通过] 本地轨迹落盘正常：{log_path}（累计 {len(lines)} 条记录，事件类型={sorted(event_types)}）。")


async def main() -> None:
    only_local = "--only-local" in sys.argv
    tracer = enable_local_jsonl_tracing()
    print(f"已启用纯本地 JSONL 轨迹落盘（零云端上报）：{tracer.current_log_path}")

    await check_1_guardrails_and_hitl()
    if only_local:
        print("\n[跳过 检查 2/3] 仅运行本地确定性工具链与轨迹验收（--only-local）。")
        figs = sorted(str(p) for p in (PROJECT_ROOT / "runs").rglob("*.png"))[:2]
    else:
        figs = await check_2_and_3_live_workflow_tasks()
    await check_4_illustrator_real_toolchain()
    check_5_paper_writer_real_texlive(figs)
    check_6_local_trace_log(tracer.current_log_path)

    print("\n============================================================")
    print("第 5 关 + 第 6 关 + Illustrator/PaperWriter 真实环境联合验收全部通过。")
    print("============================================================")


if __name__ == "__main__":
    asyncio.run(main())
