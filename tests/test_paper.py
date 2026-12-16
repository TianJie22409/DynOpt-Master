"""第 13 关零 Token 单元测试：PaperWriter 三体裁（Elsevier / IEEE 10 页 / 会议 8 页）
真实 TeX Live 2026 编译验证 + 5 类故意注入排版/压页/引用缺陷 100% 检出与修复复验。
"""

from __future__ import annotations

from pathlib import Path

import pytest

from dynopt.tools.paper import (
    VENUE_CATALOG,
    append_bibtex_entries_to_project,
    compile_latex_project_safe,
    create_modular_latex_project,
    normalize_venue_type,
    package_arxiv_source_bundle,
    run_four_layer_manuscript_audit,
    set_default_manuscripts_root,
)

SAMPLE_BIB = """@article{pontryagin1962,
  title = {The Mathematical Theory of Optimal Processes},
  author = {Pontryagin, Lev S.},
  journal = {Interscience},
  year = {1962}
}
"""


@pytest.fixture()
def isolated_manuscripts(tmp_path: Path):
    set_default_manuscripts_root(tmp_path)
    try:
        yield tmp_path
    finally:
        set_default_manuscripts_root(None)


EXPECTED_OFFICIAL_SIGNATURES: dict[str, tuple[str, list[str]]] = {
    "elsevier": ("{elsarticle}", []),
    "ieee_journal": ("{IEEEtran}", []),
    "conference": ("{IEEEtran}", []),
    "springer_lncs": ("{llncs}", []),
    "springer_nature": ("{sn-jnl}", ["sn-jnl.cls", "sn-mathphys-num.bst"]),
    "mdpi": ("{Definitions/mdpi}", ["Definitions/mdpi.cls", "Definitions/mdpi.bst"]),
    "arxiv": (r"\usepackage{arxiv}", ["arxiv.sty"]),
    "acm": ("{acmart}", []),
    "siam": ("{siamart}", ["siamart.cls", "siamplain.bst"]),
    "aps_revtex": ("{revtex4-2}", []),
    "nature": ("{sn-jnl}", ["sn-jnl.cls", "sn-nature.bst"]),
    "aiaa": ("{new-aiaa}", ["new-aiaa.cls", "new-aiaa.bst"]),
    "neurips": (r"\usepackage{neurips_2025}", ["neurips_2025.sty"]),
    "jmlr": (r"\usepackage[preprint]{jmlr2e}", ["jmlr2e.sty"]),
}


@pytest.mark.parametrize("venue", list(EXPECTED_OFFICIAL_SIGNATURES.keys()))
def test_all_fourteen_official_publisher_venues_clean_compile_and_zero_defect_audit(
    isolated_manuscripts: Path,
    venue: str,
) -> None:
    """全部 14 套官方出版商、顶会与预印本原版模板均自动同步官方资产并在 TeX Live 2026 (-no-shell-escape) 零缺陷通过四重审计。"""
    proj = create_modular_latex_project(
        venue,  # type: ignore[arg-type]
        title="Verified Physics-Informed Optimal Control Study",
        abstract="We evaluate deterministic verification gates across dynamical optimization benchmarks.",
        project_name=f"clean_{venue}",
    )
    main_src = (proj / "main.tex").read_text(encoding="utf-8")
    expected_token, expected_assets = EXPECTED_OFFICIAL_SIGNATURES[venue]
    assert expected_token in main_src, f"{venue} 未使用官方原版类/样式标记 {expected_token}"
    for rel_asset in expected_assets:
        assert (proj / rel_asset).is_file(), f"{venue} 缺少自动同步的官方资产 {rel_asset}"

    (proj / "refs.bib").write_text(SAMPLE_BIB, encoding="utf-8")
    (proj / "sections" / "01_intro.tex").write_text(
        r"\section{Introduction}" "\n"
        r"Optimal control theory builds upon the maximum principle~\cite{pontryagin1962}." "\n",
        encoding="utf-8",
    )
    (proj / "sections" / "02_problem.tex").write_text(
        r"\section{Problem Formulation}" "\n"
        r"\begin{assumption}\label{asm:lip}" "\n"
        r"The system drift $f(x,u)$ is Lipschitz continuous." "\n"
        r"\end{assumption}" "\n"
        r"\begin{theorem}\label{thm:main}" "\n"
        r"The value function $V$ solves the HJB equation." "\n"
        r"\end{theorem}" "\n"
        r"\begin{equation}\label{eq:hjb}" "\n"
        r"\partial_t V(t,x) + \inf_{u \in \mathcal{U}} \{ \nabla_x V(t,x)^\top f(x,u) + \ell(x,u) \} = 0." "\n"
        r"\end{equation}" "\n"
        r"See~\eqref{eq:hjb} and Theorem~\ref{thm:main}." "\n",
        encoding="utf-8",
    )
    (proj / "sections" / "04_experiments.tex").write_text(
        r"\section{Numerical Experiments}" "\n"
        r"\begin{table}[t]" "\n"
        r"\centering" "\n"
        r"\caption{Benchmark summary metrics.}" "\n"
        r"\begin{tabular}{lcc}" "\n"
        r"\toprule" "\n"
        r"Method & Rel. $L_2$ & Gate \\" "\n"
        r"\midrule" "\n"
        r"Crank-Nicolson & $2.3\times 10^{-14}$ & PASS \\" "\n"
        r"Deep BSDE & $0.87\%$ & PASS \\" "\n"
        r"\bottomrule" "\n"
        r"\end{tabular}" "\n"
        r"\end{table}" "\n",
        encoding="utf-8",
    )

    comp = compile_latex_project_safe(proj)
    assert comp["compile_success"], f"{venue} 编译失败: {comp.get('log_tail', '')[-800:]}"

    audit = run_four_layer_manuscript_audit(proj, venue)  # type: ignore[arg-type]
    assert audit.compile_success
    assert audit.total_pages >= 1
    assert audit.page_budget_passed
    assert audit.undefined_citations == []
    assert audit.undefined_refs == []
    assert audit.overfull_hbox_items == []
    assert audit.bbox_overflow_items == []
    assert audit.style_violations == []
    assert audit.format_tampering_detected == []
    assert audit.unverified_claims == []


def test_five_injected_defects_100_percent_caught_and_repaired(isolated_manuscripts: Path) -> None:
    """故意注入 5 类论文缺陷：长公式超栏、竖线宽表、IEEE 表题置底、页数超限、负 vspace/改字号作弊 + 幽灵引用，验证 100% 检出并在修复后全绿。"""
    proj = create_modular_latex_project(
        "conference",
        title="Defect Audit Stress Test",
        abstract="Stress test for four-layer LaTeX verification.",
        project_name="defect_suite",
    )
    (proj / "refs.bib").write_text(SAMPLE_BIB, encoding="utf-8")
    (proj / "sections" / "01_intro.tex").write_text(
        r"\section{Introduction}" "\n"
        r"We build on classical optimal control~\cite{pontryagin1962}." "\n",
        encoding="utf-8",
    )

    # 缺陷 1：单行超长公式导致双栏 Overfull \hbox (>5pt)
    long_eq = (
        r"\section{Problem Formulation}" "\n"
        r"\begin{equation}" "\n"
        r"V_t(x,t) + \sum_{i=1}^{10} q_i x_i^2 + \alpha_{11} x_1 x_2 + \alpha_{12} x_2 x_3 + "
        r"\alpha_{13} x_3 x_4 + \alpha_{14} x_4 x_5 + \alpha_{15} x_5 x_6 + \frac{1}{2}\sigma^2 \Delta V(x,t) = 0" "\n"
        r"\end{equation}" "\n"
    )
    # 缺陷 2 + 3：竖线表格 + 表题放在 tabular 下方（违背 IEEE 规范）
    bad_table = (
        r"\section{Numerical Experiments}" "\n"
        r"\begin{table}[t]" "\n"
        r"\centering" "\n"
        r"\begin{tabular}{|l|c|c|}" "\n"
        r"\hline Method & MetricA & MetricB \\ \hline" "\n"
        r"PINN & 0.01 & 0.02 \\ \hline" "\n"
        r"\end{tabular}" "\n"
        r"\caption{Caption placed below tabular (violation).}" "\n"
        r"\end{table}" "\n"
    )
    # 缺陷 4：会议体裁（8 页上限）强行注入 9 页内容（通过 \clearpage）
    overflow_pages = r"\section{Discussion}" + "\n" + "".join(
        f"Page filler block {i}.\\clearpage\n" for i in range(9)
    )
    # 缺陷 5：负 \vspace 压页作弊 + \fontsize{7} 改字号 + 编造幽灵引用 \cite{ghost2099}
    tamper_sec = (
        r"\section{Conclusion}" "\n"
        r"\vspace{-12pt}" "\n"
        r"{\fontsize{7}{8}\selectfont Shrunk text~\cite{ghost2099}.}" "\n"
    )

    (proj / "sections" / "02_problem.tex").write_text(long_eq, encoding="utf-8")
    (proj / "sections" / "04_experiments.tex").write_text(bad_table, encoding="utf-8")
    (proj / "sections" / "05_discussion.tex").write_text(overflow_pages, encoding="utf-8")
    (proj / "sections" / "06_conclusion.tex").write_text(tamper_sec, encoding="utf-8")

    comp = compile_latex_project_safe(proj)
    assert comp["compile_success"]

    audit_bad = run_four_layer_manuscript_audit(proj, "conference")
    # 验证 5 类缺陷 + 幽灵引用全部精准命中
    assert len(audit_bad.overfull_hbox_items) >= 1, "未检出长公式 Overfull \\hbox"
    assert any("竖线" in s for s in audit_bad.style_violations), "未检出表格竖线违例"
    assert any("caption" in s.lower() for s in audit_bad.style_violations), "未检出 IEEE 表题置底违例"
    assert not audit_bad.page_budget_passed and audit_bad.total_pages > 8, "未检出会议 8 页上限超页"
    assert len(audit_bad.format_tampering_detected) >= 2, "未检出负 vspace 与缩字号压页作弊"
    assert any("ghost2099" in u for u in audit_bad.unverified_claims), "未检出幽灵引用"

    # 逐项按审计建议修复后重新编译复检 -> 全部清零
    (proj / "sections" / "02_problem.tex").write_text(
        r"\section{Problem Formulation}" "\n"
        r"\begin{align}" "\n"
        r"V_t(x,t) &+ \sum_{i=1}^{10} q_i x_i^2 + \alpha_{11} x_1 x_2 \nonumber \\" "\n"
        r"&+ \frac{1}{2}\sigma^2 \Delta V(x,t) = 0." "\n"
        r"\end{align}" "\n",
        encoding="utf-8",
    )
    (proj / "sections" / "04_experiments.tex").write_text(
        r"\section{Numerical Experiments}" "\n"
        r"\begin{table}[t]" "\n"
        r"\centering" "\n"
        r"\caption{Repaired IEEE booktabs table.}" "\n"
        r"\begin{tabular}{lcc}" "\n"
        r"\toprule Method & MetricA & MetricB \\" "\n"
        r"\midrule PINN & 0.01 & 0.02 \\" "\n"
        r"\bottomrule" "\n"
        r"\end{tabular}" "\n"
        r"\end{table}" "\n",
        encoding="utf-8",
    )
    (proj / "sections" / "05_discussion.tex").write_text(
        r"\section{Discussion}" "\n"
        r"Concise discussion fitting comfortably within the 8-page conference budget." "\n",
        encoding="utf-8",
    )
    (proj / "sections" / "06_conclusion.tex").write_text(
        r"\section{Conclusion}" "\n"
        r"All claims are backed by verified citations~\cite{pontryagin1962}." "\n",
        encoding="utf-8",
    )

    comp_fix = compile_latex_project_safe(proj)
    assert comp_fix["compile_success"]
    audit_fix = run_four_layer_manuscript_audit(proj, "conference")
    assert audit_fix.page_budget_passed
    assert audit_fix.overfull_hbox_items == []
    assert audit_fix.style_violations == []
    assert audit_fix.format_tampering_detected == []
    assert audit_fix.unverified_claims == []
    assert audit_fix.undefined_citations == []


def test_springer_mdpi_arxiv_aliases_bibtex_merge_and_arxiv_tarball(isolated_manuscripts: Path) -> None:
    """验证出版商别名归一化、MDPI 官方宏强制声明审计、BibTeX 去重合并以及 arXiv 官方源码包（含 arxiv.sty 与 .bbl 且剔除辅助缓存）。"""
    import re
    import tarfile

    assert len(VENUE_CATALOG) == 14
    assert normalize_venue_type("springer") == "springer_nature"
    assert normalize_venue_type("lncs") == "springer_lncs"
    assert normalize_venue_type("preprint") == "arxiv"
    assert normalize_venue_type("sicon") == "siam"
    assert normalize_venue_type("revtex") == "aps_revtex"
    assert normalize_venue_type("jgcd") == "aiaa"
    assert normalize_venue_type("neurips_2025") == "neurips"
    assert normalize_venue_type("jmlr") == "jmlr"

    # 1. MDPI 删除官方 \authorcontributions{...} 后应触发出版商专属违例告警
    mdpi_proj = create_modular_latex_project(
        "mdpi",
        title="Selective Control under Budgetary Constraints",
        project_name="mdpi_audit_check",
    )
    (mdpi_proj / "refs.bib").write_text(SAMPLE_BIB, encoding="utf-8")
    main_txt = (mdpi_proj / "main.tex").read_text(encoding="utf-8")
    stripped_mdpi = re.sub(r"\\authorcontributions\{[^}]*\}", "", main_txt)
    assert stripped_mdpi != main_txt
    (mdpi_proj / "main.tex").write_text(stripped_mdpi, encoding="utf-8")
    assert compile_latex_project_safe(mdpi_proj)["compile_success"]
    mdpi_audit = run_four_layer_manuscript_audit(mdpi_proj, "mdpi")
    assert any("author contributions" in v.lower() for v in mdpi_audit.style_violations)

    # 2. arXiv 工程：追加核验 BibTeX（含重复去重）-> 编译产出 .bbl -> 打包 arxiv_submission.tar.gz（含 arxiv.sty）
    arxiv_proj = create_modular_latex_project(
        "arxiv",
        title="Mean-Field Games via Physics-Informed Neural Operators",
        project_name="arxiv_bundle_test",
    )
    bib_res1 = append_bibtex_entries_to_project(arxiv_proj, SAMPLE_BIB)
    assert bib_res1["added_keys"] == ["pontryagin1962"]
    bib_res2 = append_bibtex_entries_to_project(
        arxiv_proj,
        SAMPLE_BIB
        + "\n@article{lasry2007,\n  title = {Mean field games},\n  author = {Lasry, Jean-Michel and Lions, Pierre-Louis},\n  journal = {Japanese Journal of Mathematics},\n  year = {2007}\n}\n",
    )
    assert bib_res2["skipped_keys"] == ["pontryagin1962"]
    assert bib_res2["added_keys"] == ["lasry2007"]

    (arxiv_proj / "sections" / "01_intro.tex").write_text(
        r"\section{Introduction}" "\n"
        r"Combining optimal control~\cite{pontryagin1962} with mean-field games~\cite{lasry2007}." "\n",
        encoding="utf-8",
    )
    comp = compile_latex_project_safe(arxiv_proj)
    assert comp["compile_success"]

    bundle = package_arxiv_source_bundle(arxiv_proj)
    assert bundle["status"] == "ok"
    assert bundle["has_bbl"] is True
    assert bundle["warnings"] == []
    with tarfile.open(bundle["bundle_path"], "r:gz") as tf:
        names = set(tf.getnames())
    assert "main.tex" in names
    assert "arxiv.sty" in names
    assert "main.bbl" in names
    assert "sections/01_intro.tex" in names
    assert "main.aux" not in names and "main.log" not in names and "main.pdf" not in names


def test_paper_writer_builtin_writing_norm_injection_and_section_loader(tmp_path: Path) -> None:
    """验证双套论文写作规范 Skill 包（NORM.md + references/ + scripts/）的四层渐进式披露、零串扰隔离与确定性规则体检。"""
    import asyncio
    import json

    from agents import FunctionTool, RunContextWrapper
    from agents.tool_context import ToolContext

    from dynopt.agents import build_research_team
    from dynopt.context import RunState
    from dynopt.tools.paper import (
        BUILTIN_WRITING_NORM_IDS,
        DEFAULT_WRITING_NORM_ID,
        THEORY_WRITING_NORM_ID,
        audit_writing_norm_compliance,
        discover_writing_norms,
        list_writing_norms,
        load_writing_norm,
        load_writing_norm_section,
        read_writing_norm_content,
        run_writing_norm_compliance_audit,
        select_writing_norm,
        set_default_writing_norms_dir,
    )

    # 1. 验证航天/理论期刊与顶会别名归一化
    assert normalize_venue_type("Acta Astronautica") == "elsevier"
    assert normalize_venue_type("ASR") == "elsevier"
    assert normalize_venue_type("IEEE TAES") == "ieee_journal"
    assert normalize_venue_type("AMO") == "springer_nature"
    assert normalize_venue_type("JGCD") == "aiaa"
    assert normalize_venue_type("NeurIPS") == "neurips"
    assert normalize_venue_type("JMLR") == "jmlr"

    # 2. 验证全部 8 大类规范均为完整 Skill 包布局（NORM.md + 8 个 references/*.md + scripts/rule_spec.json）且按 1..8 有序
    norms = discover_writing_norms()
    assert len(BUILTIN_WRITING_NORM_IDS) == 8
    assert [n["norm_id"] for n in norms[:8]] == list(BUILTIN_WRITING_NORM_IDS)
    by_id = {n["norm_id"]: n for n in norms}
    for idx, bid in enumerate(BUILTIN_WRITING_NORM_IDS, start=1):
        assert bid in by_id
        assert by_id[bid]["class_index"] == idx
        assert by_id[bid]["layout"] == "skill_package"
        assert len(by_id[bid]["references"]) == 8
        assert by_id[bid]["has_audit_script"] is True

    # 3. 验证 L1 极简常驻提示词（含全部 8 类路由索引仍严格轻量低 Token，绝不把二十余万字细则塞进系统提示词）
    team = build_research_team(model="dummy-zero-token")
    pw = team.paper_writer
    assert callable(pw.instructions)
    state = RunState()
    ctx_wrap = RunContextWrapper(context=state)
    l1_prompt = pw.instructions(ctx_wrap, pw)  # type: ignore[misc]
    assert len(l1_prompt) < 6500, f"L1 PaperWriter prompt too heavy: {len(l1_prompt)} chars"
    for bid in BUILTIN_WRITING_NORM_IDS:
        assert bid in l1_prompt
    assert "select_writing_norm" in l1_prompt
    assert "库内横向对照表" not in l1_prompt

    # 验证全部写作规范工具均遵守 MiniMax 兼容铁律
    pw_tools = {t.name: t for t in pw.tools if isinstance(t, FunctionTool)}
    for tname in (
        "list_writing_norms",
        "select_writing_norm",
        "load_writing_norm_section",
        "audit_writing_norm_compliance",
        "load_writing_norm",
    ):
        assert tname in pw_tools
        assert pw_tools[tname].strict_json_schema is False
        assert pw_tools[tname].name.isascii()

    # 4. 验证 L2 select_writing_norm：选中航天 RL 规范 -> 返回总体架构 NORM.md，且系统提示词完全隔离理论规范（零串扰）
    def _run_tool(tool: FunctionTool, args: dict) -> dict:
        raw_args = json.dumps(args, ensure_ascii=False)
        tctx = ToolContext(
            context=state,
            usage=None,  # type: ignore[arg-type]
            tool_name=tool.name,
            tool_call_id=f"call_{tool.name}",
            tool_arguments=raw_args,
        )
        return json.loads(str(asyncio.run(tool.on_invoke_tool(tctx, raw_args))))

    sel_rl = _run_tool(select_writing_norm, {"norm_id": "spacecraft"})
    assert sel_rl["status"] == "ok"
    assert sel_rl["level"] == "L2_overall_architecture"
    assert sel_rl["norm_id"] == DEFAULT_WRITING_NORM_ID
    assert state.active_writing_norm == DEFAULT_WRITING_NORM_ID
    assert "总体骨架" in sel_rl["content"]
    assert len(sel_rl["available_references"]) == 8

    l2_prompt_rl = pw.instructions(ctx_wrap, pw)  # type: ignore[misc]
    assert len(l2_prompt_rl) < 6000
    assert "当前已激活论文写作规范技能包：`spacecraft_control_rl_dl`" in l2_prompt_rl
    assert "02_introduction" in l2_prompt_rl
    assert "theory_proof_and_simulation" not in l2_prompt_rl.split("【当前已激活论文写作规范技能包", 1)[1]

    # 5. 验证 L3 load_writing_norm_section：进入引言写作时只拉取 02_introduction.md，并自动记住已读取进度
    sec_intro = _run_tool(load_writing_norm_section, {"section": "introduction"})
    assert sec_intro["status"] == "ok"
    assert sec_intro["level"] == "L3_section_reference"
    assert sec_intro["ref_id"] == "02_introduction"
    assert "五段式" in sec_intro["content"]
    assert f"{DEFAULT_WRITING_NORM_ID}:02_introduction" in state.loaded_writing_sections
    l3_prompt_rl = pw.instructions(ctx_wrap, pw)  # type: ignore[misc]
    assert "`02_introduction`：" in l3_prompt_rl and "[已读取]" in l3_prompt_rl

    # 切换选中理论规范 -> 自动隔离航天 RL，按需读取定理体系与缺陷清单
    sel_th = _run_tool(select_writing_norm, {"norm_id": "writing_norm_theory"})
    assert sel_th["status"] == "ok" and sel_th["norm_id"] == THEORY_WRITING_NORM_ID
    assert state.active_writing_norm == THEORY_WRITING_NORM_ID
    assert state.loaded_writing_sections == []
    sec_thm = _run_tool(load_writing_norm_section, {"section": "定理体系"})
    assert sec_thm["status"] == "ok" and sec_thm["ref_id"] == "04_theorems_and_proofs"
    assert "比较定理" in sec_thm["content"] and "验证定理" in sec_thm["content"]

    list_out = _run_tool(list_writing_norms, {})
    assert list_out["status"] == "ok" and list_out["total"] >= 2

    # 6. 验证 L4 scripts/rule_spec.json 确定性规范体检（坏稿 100% 抓包 + 合规稿 100% 通过）
    bad_rl_dir = tmp_path / "bad_rl_paper"
    bad_rl_dir.mkdir()
    (bad_rl_dir / "main.tex").write_text(
        r"""\begin{document}
\begin{abstract}
We propose a novel method with $\gamma=0.99$ \cite{a} that works well.
\end{abstract}
\section{Introduction}
Some intro without roadmap. [DATA_NEEDED: gpu]
\end{document}
""",
        encoding="utf-8",
    )
    bad_rl_rep = run_writing_norm_compliance_audit(bad_rl_dir, norm_id=DEFAULT_WRITING_NORM_ID)
    assert bad_rl_rep["passed"] is False
    joined_v = "\n".join(bad_rl_rep["violations"])
    assert "摘要词数" in joined_v
    assert "0 公式" in joined_v
    assert "0 引用" in joined_v
    assert "数字锚点" in joined_v
    assert "伪代码" in joined_v
    assert "占位符" in joined_v

    good_rl_dir = tmp_path / "good_rl_paper"
    good_rl_dir.mkdir()
    filler_words = " ".join(f"word{i}" for i in range(175))
    (good_rl_dir / "main.tex").write_text(
        rf"""\begin{{document}}
\begin{{abstract}}
Autonomous multi-impulse spacecraft rendezvous requires strict fuel optimality under propulsion limits. Traditional numerical optimization suffers from high dimensionality and slow online runtime. To address these challenges, this paper proposes a contrastive pre-trained reinforcement learning architecture with physical action scaling. Monte Carlo evaluations demonstrate an average mission success rate of 96.8\% with a 67-fold simulation speedup. {filler_words}
\end{{abstract}}
\section{{Introduction}}
The remainder of this paper is organized as follows. Section 2 formulates the problem, Section 3 presents the method, Section 4 gives simulations, and Section 5 concludes.
\section{{Method}}
\begin{{figure*}}[t]\caption{{Architecture}}\end{{figure*}}
\begin{{algorithm}}[t]\caption{{Training loop}}\end{{algorithm}}
\section{{Numerical Simulations}}
All algorithms share the same environment and fair evaluation budget on an RTX 5060 Ti GPU using PyTorch. The hyperparameter table lists learning rate and batch size. Inference time is 12 ms.
\section{{Conclusion}}
In future work, the proposed framework will be extended to finite-burn transfers.
\end{{document}}
""",
        encoding="utf-8",
    )
    good_rl_rep = _run_tool(
        audit_writing_norm_compliance,
        {"project_dir": str(good_rl_dir), "norm_id": DEFAULT_WRITING_NORM_ID},
    )
    assert good_rl_rep["passed"] is True, good_rl_rep
    assert good_rl_rep["violations"] == []

    # 验证独立 CLI 脚本可直接运行（零依赖外部参数，退出码 0/1 确定性反馈）
    import subprocess
    import sys

    rl_script = Path(__file__).resolve().parents[1] / "templates" / "latex" / "writing_norms" / DEFAULT_WRITING_NORM_ID / "scripts" / "check_norm.py"
    th_script = Path(__file__).resolve().parents[1] / "templates" / "latex" / "writing_norms" / THEORY_WRITING_NORM_ID / "scripts" / "check_norm.py"
    p_bad = subprocess.run([sys.executable, str(rl_script), str(bad_rl_dir)], capture_output=True, text=True, encoding="utf-8", check=False)
    assert p_bad.returncode == 1
    assert json.loads(p_bad.stdout)["passed"] is False
    p_good = subprocess.run([sys.executable, str(rl_script), str(good_rl_dir)], capture_output=True, text=True, encoding="utf-8", check=False)
    assert p_good.returncode == 0
    assert json.loads(p_good.stdout)["passed"] is True

    good_th_dir = tmp_path / "good_theory_paper"
    good_th_dir.mkdir()
    th_filler = " ".join(f"term{i}" for i in range(155))
    (good_th_dir / "main.tex").write_text(
        rf"""\begin{{document}}
\begin{{abstract}}
We investigate a zero-sum stochastic differential game involving two-sided impulse controls in infinite horizon. Classical quasi-variational inequalities fail to admit unique viscosity solutions under simultaneous impulses. In this paper, we formulate a modified HJBI-QVI via a directional impulse operator, establish a comparison theorem, prove existence and uniqueness of the game value, and derive a verification theorem verified by a solvable example. {th_filler}
\end{{abstract}}
\section{{Introduction}}
In Section 2 we formulate the model, in Section 3 we establish viscosity characterization and uniqueness, and in Section 4 we prove the verification theorem.
\section{{Model}}
Assume (H1) and (H2). \begin{{assumption}}Lipschitz growth.\end{{assumption}}
\section{{Main Results}}
\begin{{theorem}}Comparison theorem for HJBI-QVI.\end{{theorem}}
\begin{{proof}}By doubling variables and taking limits.\end{{proof}}
\section{{Conclusion}}
A natural next step is extending the analysis to nonzero-sum games with state constraints.
\end{{document}}
""",
        encoding="utf-8",
    )
    good_th_rep = _run_tool(audit_writing_norm_compliance, {"project_dir": str(good_th_dir)})
    assert good_th_rep["norm_id"] == THEORY_WRITING_NORM_ID
    assert good_th_rep["passed"] is True, good_th_rep
    p_th_good = subprocess.run([sys.executable, str(th_script), str(good_th_dir)], capture_output=True, text=True, encoding="utf-8", check=False)
    assert p_th_good.returncode == 0
    assert json.loads(p_th_good.stdout)["passed"] is True

    # 7. 验证目录热发现：兼容新 Skill 包目录 + 独立 .md 文件双形态零改代码自动发现
    custom_dir = tmp_path / "custom_norms"
    custom_pkg = custom_dir / "mfg_skill"
    (custom_pkg / "references").mkdir(parents=True)
    (custom_pkg / "NORM.md").write_text("---\nnorm_id: mfg_skill\ntitle: MFG 技能包\n---\n# MFG\n总架构。\n", encoding="utf-8")
    (custom_pkg / "references" / "02_introduction.md").write_text("# 引言\nMFG 引言细则。\n", encoding="utf-8")
    (custom_dir / "legacy_note.md").write_text("# 遗留单文件规范\n\n## 一、要点\n兼容单文件。\n", encoding="utf-8")
    set_default_writing_norms_dir(custom_dir)
    try:
        discovered = discover_writing_norms()
        assert {d["norm_id"] for d in discovered} == {"mfg_skill", "legacy_note"}
        assert read_writing_norm_content("mfg_skill", section="引言")["ref_id"] == "02_introduction"
        assert "兼容单文件" in read_writing_norm_content("legacy_note")["content"]
    finally:
        set_default_writing_norms_dir(None)


def test_eight_class_writing_norms_routing_isolation_and_compliance_audits(tmp_path: Path) -> None:
    """全面验证第三至第八类论文写作规范技能包的别名路由、零串扰隔离、按章加载、混类叠加、L4 规则体检与独立 CLI 脚本。"""
    import asyncio
    import json
    import subprocess
    import sys

    from agents import FunctionTool, RunContextWrapper
    from agents.tool_context import ToolContext

    from dynopt.agents import build_research_team
    from dynopt.context import RunState
    from dynopt.tools.paper import (
        BUILTIN_WRITING_NORM_IDS,
        LEARNING_THEORY_WRITING_NORM_ID,
        MARL_WRITING_NORM_ID,
        MFG_WRITING_NORM_ID,
        NUMERICAL_OC_WRITING_NORM_ID,
        PINN_WRITING_NORM_ID,
        RL_METHODS_WRITING_NORM_ID,
        audit_writing_norm_compliance,
        load_writing_norm_section,
        run_writing_norm_compliance_audit,
        select_writing_norm,
    )

    # 1. 验证新增期刊/顶会别名归一化
    assert normalize_venue_type("JCP") == "elsevier"
    assert normalize_venue_type("CMAME") == "elsevier"
    assert normalize_venue_type("IEEE TCST") == "ieee_journal"
    assert normalize_venue_type("COLT") == "jmlr"
    assert normalize_venue_type("AAMAS") == "conference"

    team = build_research_team(model="dummy-zero-token")
    pw = team.paper_writer
    state = RunState()
    ctx_wrap = RunContextWrapper(context=state)

    def _run_tool(tool: FunctionTool, args: dict) -> dict:
        raw_args = json.dumps(args, ensure_ascii=False)
        tctx = ToolContext(
            context=state,
            usage=None,  # type: ignore[arg-type]
            tool_name=tool.name,
            tool_call_id=f"call_{tool.name}",
            tool_arguments=raw_args,
        )
        return json.loads(str(asyncio.run(tool.on_invoke_tool(tctx, raw_args))))

    # 2. 逐类验证 3..8 类别名路由、零串扰隔离（其余 7 类 0 字符）与按章 L3 按需加载
    cases = [
        ("mfg", MFG_WRITING_NORM_ID, "模型", "03_model_and_assumptions", "Lasry-Lions"),
        ("trajectory_optimization", NUMERICAL_OC_WRITING_NORM_ID, "初值", "05_numerical_examples", "初值敏感性"),
        ("pinn", PINN_WRITING_NORM_ID, "训练设置", "04_training_setup", "Training setup"),
        ("rl_methods", RL_METHODS_WRITING_NORM_ID, "超参", "04_experiments_and_hyperparams", "Learning When to Act"),
        ("bandits", LEARNING_THEORY_WRITING_NORM_ID, "附录", "05_appendix_proof_engineering", "Contents of Appendix"),
        ("marl", MARL_WRITING_NORM_ID, "信息结构", "03_problem_and_interaction", "CTDE"),
    ]
    for alias, expected_id, sec_query, expected_ref, expected_kw in cases:
        sel = _run_tool(select_writing_norm, {"norm_id": alias})
        assert sel["status"] == "ok" and sel["norm_id"] == expected_id
        assert sel["level"] == "L2_overall_architecture"
        assert len(sel["available_references"]) == 8

        active_prompt = pw.instructions(ctx_wrap, pw)  # type: ignore[misc]
        assert len(active_prompt) < 6000
        active_tail = active_prompt.split("【当前已激活论文写作规范技能包", 1)[1]
        for other_id in BUILTIN_WRITING_NORM_IDS:
            if other_id != expected_id:
                assert other_id not in active_tail, f"Cross-talk leak: {other_id} leaked into {expected_id}"

        sec = _run_tool(load_writing_norm_section, {"section": sec_query})
        assert sec["status"] == "ok" and sec["ref_id"] == expected_ref, (expected_id, sec_query, sec)
        assert expected_kw in sec["content"]

    # 验证混类叠加（第八类主 + 第七类副）
    hyb = _run_tool(select_writing_norm, {"norm_id": "class8", "secondary_norm_id": "class7"})
    assert hyb["norm_id"] == MARL_WRITING_NORM_ID
    assert hyb["secondary_norm"]["norm_id"] == LEARNING_THEORY_WRITING_NORM_ID
    assert state.secondary_writing_norm == LEARNING_THEORY_WRITING_NORM_ID

    # 3. 逐类验证 3..8 类 L4 确定性脚本体检（合规稿全过 + 独立 CLI 退出码 0 + 典型违例抓包）
    filler = " ".join(f"token{i}" for i in range(150))
    good_drafts: dict[str, str] = {
        MFG_WRITING_NORM_ID: rf"""\begin{{document}}
\begin{{abstract}}
We study a coupled mean-field game with crowd aversion and stochastic diffusion. We establish a backward Hamilton-Jacobi-Bellman and forward Fokker-Planck-Kolmogorov system under Lasry-Lions monotonicity. We prove uniqueness of the Nash equilibrium, total mass conservation, and density nonnegativity, and quantitatively audit a structure-preserving implicit finite difference solver. {filler}
\end{{abstract}}
\section{{Introduction}}
The remainder of this paper is organized as follows. Section 2 introduces the model and Section 3 analyzes equilibrium.
\section{{Model}}
We analyze the coupled HJB-FPK system and feedback Nash equilibrium.
\begin{{assumption}}Regularity and Lasry-Lions monotonicity.\end{{assumption}}
\section{{Equilibrium and Numerics}}
\begin{{theorem}}Uniqueness, mass conservation, and density nonnegativity.\end{{theorem}}
\begin{{proof}}By monotonicity and integration by parts.\end{{proof}}
Stability, consistency, monotonicity, and convergence are established.
\section{{Conclusion}}
Limitations of the homogeneous model include non-monotone couplings; future work extends to multi-population games.
\end{{document}}""",
        NUMERICAL_OC_WRITING_NORM_ID: rf"""\begin{{document}}
\begin{{abstract}}
We propose a fast semi-infinite convex programming algorithm for fuel-optimal trajectory optimization. Each iteration yields a feasible solution with bounded sub-optimality and linear time complexity, achieving a 15-fold speedup over sequential quadratic programming with sub-0.1\% optimality gap. {filler}
\end{{abstract}}
\section{{Introduction}}
The remainder of this paper is organized as follows. Section 2 formulates the problem and Section 3 presents the algorithm.
\section{{Algorithm and Properties}}
\begin{{algorithm}}\caption{{Fast solver}}\end{{algorithm}}
We prove bounded sub-optimality and O(N) time complexity per iteration.
\section{{Numerical Examples}}
Table 1 evaluates initial guess sensitivity and ablation across 5 random seeds. All wall-clock computation time benchmarks run on an Intel Core i7 CPU in Python.
\section{{Conclusion}}
Future work addresses nonconvex obstacle constraints.
\end{{document}}""",
        PINN_WRITING_NORM_ID: rf"""\begin{{document}}
\begin{{abstract}}
We propose an adaptive loss-weighted physics-informed neural network with residual-driven movable collocation points for forward and inverse partial differential equations. Across benchmark equations, our approach achieves relative L2 errors on the order of 1e-4 and outperforms standard baselines by an order of magnitude. {filler}
\end{{abstract}}
\section{{Method and Training setup}}
\begin{{figure*}}\caption{{Architecture}}\end{{figure*}}
Loss function weights use $\lambda_b=100, \lambda_r=1$ with $N_b=400$ and $N_f=2000$ collocation points trained via Adam and L-BFGS.
\section{{Results and Ablation}}
We compute the relative L2 error on a 256 x 256 uniform grid. Ablation over hidden layers and neurons per layer reports mean $\pm$ standard deviation over 5 random seeds.
\section{{Discussion}}
We observe a failure mode under extreme stiffness and discuss limitations and future work.
\end{{document}}""",
        RL_METHODS_WRITING_NORM_ID: rf"""\begin{{document}}
\begin{{abstract}}
We propose a decoupled policy and value architecture for parameterized action spaces in deep reinforcement learning. Across 12 benchmark control environments, our algorithm improves mean asymptotic return by 18.4\% over strong hybrid-action baselines while cutting sample requirements substantially. {filler}
\end{{abstract}}
\section{{Method}}
\begin{{figure*}}\caption{{Policy-value structure}}\end{{figure*}}
\begin{{algorithm}}\caption{{Training loop}}\end{{algorithm}}
\section{{Experiments}}
Table 2 reports full hyperparameters including learning rate and batch size. Ablation results report mean $\pm$ standard error across 5 random seeds. Compute resources consist of an NVIDIA RTX 4090 GPU and 64 GB RAM.
\section{{Limitations and Conclusion}}
Limitations include scaling to very large discrete action counts; future work explores offline pretraining.
\end{{document}}""",
        LEARNING_THEORY_WRITING_NORM_ID: rf"""\begin{{document}}
\begin{{abstract}}
We study decentralized online convex optimization over connected graphs with spectral gap dependence. We design an accelerated dual-averaging algorithm achieving $O(n \rho^{{-1/2}} (\log n) \log T)$ regret and prove a matching $\Omega(n \rho^{{-1/2}})$ minimax lower bound up to polylogarithmic factors. {filler}
\end{{abstract}}
\section{{Introduction}}
Our Contributions match prior lower bounds. The remainder of this paper is organized as follows: Section 2 gives preliminaries and Section 3 proves main bounds.
\section{{Preliminaries}}
\begin{{assumption}}Bounded gradients and spectral gap.\end{{assumption}}
\section{{Main Results and Lower Bound}}
\begin{{theorem}}Upper regret bound.\end{{theorem}}
\begin{{theorem}}Matching lower bound of $\Omega(n\rho^{{-1/2}})$ up to polylogarithmic factors.\end{{theorem}}
\begin{{proof}}Core lemma proof; omitted proofs are given in the appendix.\end{{proof}}
\section{{Open Problems}}
Open problems and future directions include removing residual logarithmic factors.
\appendix
\section*{{Contents of Appendix}}
\section{{Appendix A. Proof of Theorem 1}}
\end{{document}}""",
        MARL_WRITING_NORM_ID: rf"""\begin{{document}}
\begin{{abstract}}
We present a centralized training with decentralized execution architecture for multi-agent hybrid discrete-continuous pursuit-evasion games. Evaluated across multi-agent suites with up to 20 agents, our framework reaches an 89.5\% capture win rate and improves mean episode return by 24.3\% over competitive baselines. {filler}
\end{{abstract}}
\section{{Introduction}}
The remainder of this paper is organized as follows. Section 2 reviews related work and Section 3 defines the game.
\section{{Problem Setting and Method}}
We define the joint action space $A = \prod_i A_i$ with decentralized execution, centralized critic, and parameter sharing.
\begin{{figure*}}\caption{{Multi-agent CTDE architecture}}\end{{figure*}}
\section{{Experiments}}
Agents train via self-play against an opponent pool. Full hyperparameter tables are provided. Ablation results report mean $\pm$ standard deviation over 5 random seeds on an NVIDIA RTX 4090 GPU.
\section{{Limitations and Conclusion}}
Limitations include scalability beyond 32 agents and non-stationarity under adaptive opponents; future work integrates mean-field approximations.
\end{{document}}""",
    }

    norms_root = Path(__file__).resolve().parents[1] / "templates" / "latex" / "writing_norms"
    for nid, tex in good_drafts.items():
        d = tmp_path / f"good_{nid}"
        d.mkdir()
        (d / "main.tex").write_text(tex, encoding="utf-8")
        rep = _run_tool(audit_writing_norm_compliance, {"project_dir": str(d), "norm_id": nid})
        assert rep["passed"] is True, (nid, rep)
        assert rep["violations"] == []

        script = norms_root / nid / "scripts" / "check_norm.py"
        proc = subprocess.run([sys.executable, str(script), str(d)], capture_output=True, text=True, encoding="utf-8", check=False)
        assert proc.returncode == 0, (nid, proc.stdout, proc.stderr)

    # 验证第七类专属抓包：摘要写 "Experiments show" + 展示公式 + 缺少下界/紧性
    bad_lt_dir = tmp_path / "bad_lt"
    bad_lt_dir.mkdir()
    (bad_lt_dir / "main.tex").write_text(
        rf"""\begin{{document}}
\begin{{abstract}}
We study online learning with $$R_T \le T$$ and experiments show our method works well. {filler}
\end{{abstract}}
\section{{Introduction}}
Short intro.
\end{{document}}""",
        encoding="utf-8",
    )
    bad_lt_rep = run_writing_norm_compliance_audit(bad_lt_dir, norm_id=LEARNING_THEORY_WRITING_NORM_ID)
    assert bad_lt_rep["passed"] is False
    lt_v = "\n".join(bad_lt_rep["violations"])
    assert "展示公式" in lt_v
    assert "实验表明" in lt_v
    assert "下界" in lt_v


def test_paper_writer_citation_governance_quotas_target_journal_and_tools(
    isolated_manuscripts: Path,
) -> None:
    """验证 PaperWriter 引文治理全链路：BibTeX 全量解析、期刊别名防误配、分类数量上下限(30/55/150/不设限)、目标期刊>=8 篇与工具/MCP 挂载。"""
    import asyncio
    import json

    from agents import FunctionTool
    from agents.tool_context import ToolContext

    from dynopt.agents import build_research_team
    from dynopt.agents.paper_writer import build_paper_writer_instructions
    from dynopt.context import RunState
    from dynopt.tools.paper import (
        audit_citation_portfolio,
        match_journal_name,
        parse_bibtex_entries,
        run_citation_portfolio_audit,
    )

    def _run_tool(tool: FunctionTool, args: dict) -> dict:
        ctx = ToolContext(
            context=RunState(),
            usage=None,  # type: ignore[arg-type]
            tool_name=tool.name,
            tool_call_id="call_cite_test",
            tool_arguments=json.dumps(args, ensure_ascii=False),
        )
        raw = asyncio.run(tool.on_invoke_tool(ctx, json.dumps(args, ensure_ascii=False)))
        return json.loads(str(raw))

    # 1. 目标期刊全称/缩写匹配精确，单词期刊不误配长刊名
    assert match_journal_name("IEEE Trans. Autom. Control", "IEEE Transactions on Automatic Control") is True
    assert match_journal_name("Appl. Math. Optim.", "Applied Mathematics and Optimization") is True
    assert match_journal_name("Acta Astronaut.", "Acta Astronautica") is True
    assert match_journal_name("Mathematics", "MDPI Mathematics") is True
    assert match_journal_name("Applied Mathematics and Optimization", "Mathematics") is False
    assert match_journal_name("Nature Communications", "Nature") is False

    # 2. BibTeX 解析完整支持嵌套花括号与引号
    parsed = parse_bibtex_entries(
        """
        @article{Smith2024Impulsive,
          title = {Optimal {$H_\\infty$} Impulsive Differential Games},
          author = {{Smith, Alice} and Bob Jones},
          journal = "IEEE Trans. Autom. Control",
          year = {2024},
          doi = {10.1109/TAC.2024.000001}
        }
        """
    )
    assert "Smith2024Impulsive" in parsed
    assert parsed["Smith2024Impulsive"]["journal"] == "IEEE Trans. Autom. Control"
    assert parsed["Smith2024Impulsive"]["year"] == "2024"

    # 辅助构造指定篇数与目标期刊篇数的模块化 LaTeX 工程
    def _build_draft(name: str, total_refs: int, target_refs: int, *, extra_uncited: int = 0, inline_bib: bool = False) -> Path:
        proj = create_modular_latex_project(
            "elsevier",
            title=f"Citation Governance Test {name}",
            abstract="Verified citation portfolio test.",
            project_name=name,
        )
        bib_blocks: list[str] = []
        cite_keys: list[str] = []
        for idx in range(total_refs):
            key = f"Ref{2020 + (idx % 6)}Item{idx:03d}"
            cite_keys.append(key)
            journal = "Automatica" if idx < target_refs else "IEEE Transactions on Automatic Control"
            bib_blocks.append(
                f"@article{{{key},\n"
                f"  title = {{Impulsive Control Result {idx}}},\n"
                f"  author = {{Author {idx}}},\n"
                f"  journal = {{{journal}}},\n"
                f"  year = {{{2020 + (idx % 6)}}},\n"
                f"  doi = {{10.1016/j.automatica.2024.{idx:05d}}}\n"
                f"}}"
            )
        for u_i in range(extra_uncited):
            bib_blocks.append(
                f"@article{{Unused2023Key{u_i},\n"
                f"  title = {{Unused Paper {u_i}}},\n"
                f"  author = {{Nobody}},\n"
                f"  journal = {{Automatica}},\n"
                f"  year = {{2023}}\n"
                f"}}"
            )
        (proj / "refs.bib").write_text("\n\n".join(bib_blocks) + "\n", encoding="utf-8")
        cites_str = ", ".join(cite_keys)
        intro = f"\\section{{Introduction}}\nSee verified literature~\\cite{{{cites_str}}}.\n"
        if inline_bib:
            intro += "\\begin{thebibliography}{9}\n\\bibitem{manual1} Hardcoded ref.\n\\end{thebibliography}\n"
        (proj / "sections" / "01_intro.tex").write_text(intro, encoding="utf-8")
        return proj

    # 3. 少于 30 篇 -> 不通过
    p_low = _build_draft("too_few", total_refs=25, target_refs=8)
    r_low = run_citation_portfolio_audit(p_low, paper_type="research", target_journal="Automatica")
    assert r_low["passed"] is False and r_low["count_passed"] is False
    assert any("最低下限 30 篇" in v for v in r_low["violations"])

    # 4. 研究类 38 篇但目标期刊仅 5 篇 -> 目标期刊门禁不通过并给出精确缺口 3 篇
    p_tj_low = _build_draft("tj_short", total_refs=38, target_refs=5)
    r_tj_low = run_citation_portfolio_audit(p_tj_low, paper_type="research", target_journal="Automatica")
    assert r_tj_low["passed"] is False and r_tj_low["count_passed"] is True
    assert r_tj_low["target_journal_passed"] is False
    assert r_tj_low["target_journal_cited_count"] == 5
    assert r_tj_low["target_journal_shortfall"] == 3

    # 5. 研究类 38 篇 + 目标期刊 8 篇（含 1 条未引用条目触发警告但不算正文计数）-> 全绿通过
    p_ok = _build_draft("research_ok", total_refs=38, target_refs=8, extra_uncited=1)
    r_ok = _run_tool(
        audit_citation_portfolio,
        {"project_dir": str(p_ok), "paper_type": "research", "target_journal": "Automatica"},
    )
    assert r_ok["passed"] is True and r_ok["valid_cited_count"] == 38
    assert r_ok["target_journal_cited_count"] == 8 and r_ok["target_journal_passed"] is True
    assert r_ok["uncited_bib_keys"] == ["Unused2023Key0"]

    # 6. 60 篇：研究类超 55 上限 -> 拦截；综述类(30-150) -> 通过
    p_60 = _build_draft("refs_60", total_refs=60, target_refs=10)
    r_60_res = run_citation_portfolio_audit(p_60, paper_type="research", target_journal="Automatica")
    assert r_60_res["passed"] is False and any("上限 55 篇" in v for v in r_60_res["violations"])
    r_60_rev = run_citation_portfolio_audit(p_60, paper_type="review", target_journal="Automatica")
    assert r_60_rev["passed"] is True

    # 7. 160 篇：综述类超 150 上限 -> 拦截；学位论文(无上限) -> 通过
    p_160 = _build_draft("refs_160", total_refs=160, target_refs=12)
    r_160_rev = run_citation_portfolio_audit(p_160, paper_type="review", target_journal="Automatica")
    assert r_160_rev["passed"] is False and any("上限 150 篇" in v for v in r_160_rev["violations"])
    r_160_th = run_citation_portfolio_audit(p_160, paper_type="thesis", target_journal="Automatica")
    assert r_160_th["passed"] is True and r_160_th["max_allowed_refs"] is None

    # 8. 违规手写 \begin{thebibliography} -> 拦截
    p_inline = _build_draft("inline_bib", total_refs=35, target_refs=8, inline_bib=True)
    r_inline = run_citation_portfolio_audit(p_inline, paper_type="research", target_journal="Automatica")
    assert r_inline["passed"] is False and r_inline["inline_thebibliography_detected"] is True
    assert r_inline["uses_bibtex_management"] is False

    # 9. PaperWriter 完整挂载本地 RAG / 联网学术检索 / arXiv / BibTeX / 审计工具与外部 MCP（arXiv & Lacuna）
    fake_mcp = object()
    team = build_research_team(model="dummy", mcp_servers=[fake_mcp])
    pw = team.paper_writer
    pw_tools = {t.name for t in pw.tools if isinstance(t, FunctionTool)}
    for req_tool in (
        "search_research_literature",
        "list_indexed_literature",
        "search_academic_papers",
        "web_search",
        "fetch_webpage",
        "download_and_ingest_arxiv",
        "export_rag_bibtex",
        "verify_citation_doi",
        "append_verified_bibtex",
        "audit_citation_portfolio",
    ):
        assert req_tool in pw_tools, f"PaperWriter missing {req_tool}"
    for t in pw.tools:
        if isinstance(t, FunctionTool):
            assert t.strict_json_schema is False
            assert t.name.isascii()
    assert fake_mcp in list(pw.mcp_servers or [])
    assert (pw.mcp_config or {}).get("convert_schemas_to_strict") is False

    prompt = build_paper_writer_instructions()
    for phrase in ("不得少于 30 篇", "30 至 55 篇", "30 至 150 篇", "上限暂不设限", "不得少于 8 篇", "audit_citation_portfolio"):
        assert phrase in prompt, f"PaperWriter instructions missing rule: {phrase}"


def test_launch_event_anti_defensive_writing_principle_and_audit(tmp_path: Path) -> None:
    """回归验证「避免防御性写作·发布会原则」已写入核心 Agent 规则、按需渐进加载与 L4 静态扫描。"""
    from dynopt.agents.analyst import ANALYST_INSTRUCTIONS
    from dynopt.agents.coordinator import COORDINATOR_INSTRUCTIONS
    from dynopt.agents.paper_writer import build_paper_writer_instructions
    from dynopt.tools.paper import (
        BUILTIN_WRITING_NORM_IDS,
        discover_writing_norms,
        read_writing_norm_content,
        run_writing_norm_compliance_audit,
    )

    # 1. PaperWriter / Coordinator / Analyst 均常驻发布会原则，且不突破 L1/L2 轻量化字符预算
    pw_l1 = build_paper_writer_instructions()
    assert "发布会原则" in pw_l1 and "避免防御性写作" in pw_l1
    assert len(pw_l1) < 6500
    for nid in BUILTIN_WRITING_NORM_IDS:
        pw_l2 = build_paper_writer_instructions(active_norm_id=nid)
        assert len(pw_l2) < 6000, f"L2 prompt exceeded 6000 chars for {nid}: {len(pw_l2)}"
    assert "发布会原则" in COORDINATOR_INSTRUCTIONS and "避免防御性写作" in COORDINATOR_INSTRUCTIONS
    assert "发布会原则" in ANALYST_INSTRUCTIONS

    # 2. 内置 8 大类写作规范目录计数不受 `_anti_defensive_writing.md` 干扰，且支持按需加载完整细则
    norms = discover_writing_norms()
    assert len(norms) == 8
    for alias in ("launch_principle", "发布会原则", "anti_defensive"):
        loaded = read_writing_norm_content(section=alias)
        assert loaded["status"] == "ok"
        assert loaded["level"] == "universal_principle"
        assert "论文是发布会，不是工作汇报" in loaded["content"]
        assert "打不赢的指标不设为比赛" in loaded["content"]

    # 3. L4 确定性写作规范体检器精准拦截中英文防御性/自我削弱措辞，干净稿件 0 误报
    bad_dir = tmp_path / "bad_defensive"
    (bad_dir / "sections").mkdir(parents=True)
    (bad_dir / "main.tex").write_text(
        r"\documentclass{article}\begin{document}"
        r"\begin{abstract}Unfortunately, our method has limited effectiveness and reduces error by 12.5\%.\end{abstract}"
        r"\input{sections/04_exp}"
        r"\end{document}",
        encoding="utf-8",
    )
    (bad_dir / "sections" / "04_exp.tex").write_text(
        r"\section{Experiments}遗憾的是，本方法在运行时间上仍明显落后于基线，效果有限。",
        encoding="utf-8",
    )
    bad_rep = run_writing_norm_compliance_audit(bad_dir)
    assert bad_rep["status"] == "ok"
    assert len(bad_rep["defensive_writing_warnings"]) == 1
    warn_msg = bad_rep["defensive_writing_warnings"][0]
    for tok in ("Unfortunately", "limited effectiveness", "遗憾的是", "仍明显落后", "效果有限"):
        assert tok in warn_msg, f"Missing detected defensive phrase {tok}: {warn_msg}"

    clean_dir = tmp_path / "clean_launch"
    (clean_dir / "sections").mkdir(parents=True)
    (clean_dir / "main.tex").write_text(
        r"\documentclass{article}\begin{document}"
        r"\begin{abstract}Our constraint-consistent controller reduces fuel cost by 18.7\% with 100\% feasibility.\end{abstract}"
        r"\input{sections/04_exp}"
        r"\end{document}",
        encoding="utf-8",
    )
    (clean_dir / "sections" / "04_exp.tex").write_text(
        r"\section{Experiments}Table 1 confirms a 3.4x speedup while prioritizing strict physical feasibility over unconstrained runtime.",
        encoding="utf-8",
    )
    clean_rep = run_writing_norm_compliance_audit(clean_dir)
    assert clean_rep["status"] == "ok"
    assert clean_rep["defensive_writing_warnings"] == []
    assert any("发布会原则" in c for c in clean_rep["passed_checks"])

