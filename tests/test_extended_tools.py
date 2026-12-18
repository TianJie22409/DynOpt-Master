"""全套扩展工具（P1 联网/工作区/Web MCP、P2 文献核验/终端/轻计算、P3 多格式文档）与书名号文献引用格式零 Token 测试。"""

from __future__ import annotations

import asyncio
import json
import threading
import zipfile
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import fitz
import pytest
from agents import FunctionTool
from agents.tool_context import ToolContext

from dynopt.agents import build_research_team
from dynopt.context import RunState
from dynopt.hitl import evaluate_hitl_approval, is_readonly_workspace_command
from dynopt.knowledge.retrieval import format_citation, format_paper_title
from dynopt.streaming import HumanStyleStreamFilter, clean_human_style_text
from dynopt.tools.academic import (
    _build_bibtex,
    _normalize_arxiv_id,
    _parse_crossref_item,
    _sanitize_filename_with_spaces,
)
from dynopt.tools.analysis import execute_python_analysis
from dynopt.tools.document import extract_document_content
from dynopt.tools.web import _DuckDuckGoHTMLParser, fetch_webpage_content
from dynopt.tools.workspace import (
    inspect_file_outline,
    list_workspace_files,
    make_edit_workspace_file_tool,
    make_workspace_command_tool,
    read_workspace_file,
    reset_active_workspace_root,
    search_workspace_code,
    set_active_workspace_root,
)


def _invoke_tool(tool: FunctionTool, args: dict, state: RunState | None = None) -> dict:
    ctx = ToolContext(
        context=state or RunState(),
        usage=None,  # type: ignore[arg-type]
        tool_name=tool.name,
        tool_call_id="call_ext_test",
        tool_arguments=json.dumps(args, ensure_ascii=False),
    )
    raw = asyncio.run(tool.on_invoke_tool(ctx, json.dumps(args, ensure_ascii=False)))
    return json.loads(str(raw))


def test_book_title_citation_format_and_streaming_auto_conversion() -> None:
    """验证 RAG 引用格式与流式过滤器均将带下划线方括号引用转为书名号《...》且用空格分隔。"""
    raw_key = "Timing_is_Everything_-_Learning_to_Act_Selectively_with_Costly_Actions_and_Budgetary_Constraints"
    expected_title = "Timing is Everything - Learning to Act Selectively with Costly Actions and Budgetary Constraints"
    assert format_paper_title(raw_key) == expected_title
    assert format_citation(raw_key, "Front Matter", 2) == f"《{expected_title}》（Front Matter，P.2）"

    # 测试逐字符流式过滤自动转换旧格式引用、清理《...》内下划线，同时完整保护公式、代码与 Markdown 链接
    prose = (
        f"参考 [{raw_key} | Front Matter | P.2] 与《Optimal_Control_Theory》，"
        "详细链接见 [官网](https://example.com)，公式 $x_1 + u_2 = 0$，代码 `my_var_name`：\n"
        "```python\n"
        "# [Keep_Raw_In_Code | Sec | P.1]\n"
        "```\n"
    )
    flt = HumanStyleStreamFilter()
    streamed = "".join(flt.feed(ch) for ch in prose) + flt.flush()
    batch = clean_human_style_text(prose)
    assert streamed == batch
    assert f"《{expected_title}》（Front Matter，P.2）" in streamed
    assert "《Optimal Control Theory》" in streamed
    assert "[官网](https://example.com)" in streamed
    assert "$x_1 + u_2 = 0$" in streamed
    assert "`my_var_name`" in streamed
    assert "[Keep_Raw_In_Code | Sec | P.1]" in streamed


def test_web_fetch_ssrf_guard_and_html_extraction() -> None:
    """验证网页抓取的协议/SSRF 拦截、正文抽取以及 DuckDuckGo HTML 解析器。"""
    with pytest.raises(ValueError):
        fetch_webpage_content("file:///C:/Windows/win.ini")
    with pytest.raises(ValueError):
        fetch_webpage_content("http://127.0.0.1:8002/api/health")

    class _MockHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            body = (
                "<html><head><title>Optimal Control Lab</title><style>.x{color:red}</style></head>"
                "<body><script>evil()</script><h1>HJB Notes</h1><p>Viscosity solution exists.</p></body></html>"
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format, *args):
            return

    srv = HTTPServer(("127.0.0.1", 0), _MockHandler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        res = fetch_webpage_content(f"http://127.0.0.1:{port}/notes", allow_private=True)
        assert res["status"] == "ok"
        assert res["title"] == "Optimal Control Lab"
        assert "Viscosity solution exists." in res["content"]
        assert "evil()" not in res["content"]
    finally:
        srv.shutdown()
        srv.server_close()

    parser = _DuckDuckGoHTMLParser()
    parser.feed(
        '<div class="result"><a class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Farxiv.org%2Fabs%2F2401.00001">MFG Paper</a>'
        '<a class="result__snippet">Mean-field game convergence.</a></div>'
    )
    assert len(parser.results) == 1
    assert parser.results[0]["url"] == "https://arxiv.org/abs/2401.00001"
    assert parser.results[0]["title"] == "MFG Paper"


def test_workspace_file_tools_path_jail_and_tiered_terminal_hitl(tmp_path: Path) -> None:
    """验证工作区目录/读/搜/改四件套、Path-Jail 防越权与终端分级 HITL 审批策略。"""
    ws = tmp_path / "my_research_repo"
    (ws / "src").mkdir(parents=True)
    (ws / ".env").write_text("SECRET_KEY=topsecret", encoding="utf-8")
    (ws / "src" / "lqr.py").write_text("def solve_lqr(a, b):\n    return a + b\n", encoding="utf-8")
    (tmp_path / "outside.txt").write_text("do not read", encoding="utf-8")

    tok = set_active_workspace_root(ws)
    try:
        listed = _invoke_tool(list_workspace_files, {})
        assert listed["status"] == "ok"
        names = [e["name"] for e in listed["entries"]]
        assert "src" in names
        assert ".env" not in names

        read_ok = _invoke_tool(read_workspace_file, {"rel_path": "src/lqr.py", "start_line": 1, "end_line": 10})
        assert read_ok["status"] == "ok" and "def solve_lqr" in read_ok["content"]

        # Path-Jail 拦越界与 .env
        read_escape = _invoke_tool(read_workspace_file, {"rel_path": "../outside.txt"})
        assert read_escape["status"] == "error"
        read_env = _invoke_tool(read_workspace_file, {"rel_path": ".env"})
        assert read_env["status"] == "error"

        # 递归代码搜索
        searched = _invoke_tool(search_workspace_code, {"query": "solve_lqr", "glob_ext": ".py"})
        assert searched["status"] == "ok" and searched["match_count"] == 1
        assert searched["matches"][0]["rel_path"] == "src/lqr.py"

        # 精准编辑与新建
        edit_tool = make_edit_workspace_file_tool()
        rep = _invoke_tool(
            edit_tool,
            {"rel_path": "src/lqr.py", "mode": "replace", "target_text": "return a + b", "content": "return a - b"},
        )
        assert rep["status"] == "ok"
        assert "return a - b" in (ws / "src" / "lqr.py").read_text(encoding="utf-8")

        created = _invoke_tool(edit_tool, {"rel_path": "notes/new.md", "mode": "create", "content": "# Note\n"})
        assert created["status"] == "ok" and (ws / "notes" / "new.md").is_file()

        # HITL 分级策略核验
        assert evaluate_hitl_approval("edit_workspace_file", {"rel_path": "src/lqr.py", "mode": "replace"}) is not None
        assert is_readonly_workspace_command("git status") is True
        assert is_readonly_workspace_command("nvidia-smi") is True
        assert is_readonly_workspace_command("git status && del foo") is False
        assert evaluate_hitl_approval("run_workspace_command", {"command": "git status"}) is None
        assert evaluate_hitl_approval("run_workspace_command", {"command": "pip install evil"}) is not None

        # 受控终端安全命令运行 + 高危黑名单拦截
        cmd_tool = make_workspace_command_tool()
        ok_cmd = _invoke_tool(cmd_tool, {"command": "echo dynopt_ok"})
        assert ok_cmd["status"] == "ok" and "dynopt_ok" in ok_cmd["stdout"]
        bad_cmd = _invoke_tool(cmd_tool, {"command": "rm -rf /"})
        assert bad_cmd["status"] == "blocked"
    finally:
        reset_active_workspace_root(tok)


def test_python_analysis_sandbox_and_multiformat_document_reader(tmp_path: Path) -> None:
    """验证轻量 Python 科学计算沙盒（只读工作区 CSV + 出图 + AST/写保护）与 PDF/Word/Excel/CSV 文档解析。"""
    ws = tmp_path / "lab_ws"
    ws.mkdir(parents=True)
    (ws / ".env").write_text("KEY=123", encoding="utf-8")
    (ws / "metrics.csv").write_text("method,error\nLQR,0.001\nPINN,0.012\n", encoding="utf-8")

    # 1. 轻量数据分析：读工作区 CSV + 算均值 + 画 PNG 图
    res_ok = execute_python_analysis(
        """
import pandas as pd, matplotlib.pyplot as plt
df = pd.read_csv(WORKSPACE_DIR / "metrics.csv")
print("MEAN_ERR:", round(float(df["error"].mean()), 6))
plt.figure()
plt.bar(df["method"], df["error"])
plt.savefig(OUT_DIR / "compare.png")
""",
        workspace_root=ws,
        runs_dir=tmp_path / "runs",
    )
    assert res_ok["status"] == "ok", res_ok
    assert "MEAN_ERR: 0.0065" in res_ok["stdout"]
    assert len(res_ok["figure_files"]) == 1 and Path(res_ok["figure_files"][0]).is_file()

    # 拦截非白名单模块与读 .env / 写工作区
    res_ast = execute_python_analysis("import socket\nprint(1)", workspace_root=ws, runs_dir=tmp_path / "runs")
    assert res_ast["status"] == "blocked"
    res_env = execute_python_analysis("print(open(WORKSPACE_DIR / '.env').read())", workspace_root=ws, runs_dir=tmp_path / "runs")
    assert res_env["status"] == "error" and "PermissionError" in res_env["stderr"]

    # 2. 多格式文档读取：PDF / Word .docx / Excel .xlsx / CSV
    pdf_path = ws / "review.pdf"
    pdf_doc = fitz.open()
    page = pdf_doc.new_page()
    page.insert_text((72, 72), "Reviewer 1 Comment: Clarify HJB boundary condition.")
    pdf_doc.save(str(pdf_path))
    pdf_doc.close()

    import docx

    docx_path = ws / "comments.docx"
    wdoc = docx.Document()
    wdoc.add_paragraph("Please add convergence table.")
    tbl = wdoc.add_table(rows=2, cols=2)
    tbl.cell(0, 0).text = "Metric"
    tbl.cell(0, 1).text = "Value"
    tbl.cell(1, 0).text = "L2"
    tbl.cell(1, 1).text = "0.003"
    wdoc.save(str(docx_path))

    # 构造最小标准 .xlsx（纯 XML + zipfile）
    xlsx_path = ws / "table.xlsx"
    with zipfile.ZipFile(xlsx_path, "w") as zf:
        zf.writestr(
            "xl/sharedStrings.xml",
            '<?xml version="1.0"?><sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><si><t>Method</t></si><si><t>FNO</t></si></sst>',
        )
        zf.writestr(
            "xl/worksheets/sheet1.xml",
            '<?xml version="1.0"?><worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
            '<sheetData><row r="1"><c r="A1" t="s"><v>0</v></c><c r="B1"><v>0.98</v></c></row>'
            '<row r="2"><c r="A2" t="s"><v>1</v></c><c r="B2"><v>0.99</v></c></row></sheetData></worksheet>',
        )

    tok = set_active_workspace_root(ws)
    try:
        r_pdf = extract_document_content("review.pdf")
        assert r_pdf["status"] == "ok" and "Clarify HJB boundary condition" in r_pdf["content"]

        r_docx = extract_document_content("comments.docx")
        assert r_docx["status"] == "ok" and "Please add convergence table" in r_docx["content"]
        assert r_docx["tables"][0][1] == ["L2", "0.003"]

        r_xlsx = extract_document_content("table.xlsx")
        assert r_xlsx["status"] == "ok" and r_xlsx["sheets"][0]["rows"][0] == ["Method", "0.98"]

        r_csv = extract_document_content("metrics.csv")
        assert r_csv["status"] == "ok" and r_csv["rows"][1] == ["LQR", "0.001"]

        with pytest.raises(PermissionError):
            extract_document_content(".env")
    finally:
        reset_active_workspace_root(tok)


def test_academic_helpers_and_team_tool_registration() -> None:
    """验证学术核验工具解析器、无下划线文件名清洗及全 7 位专家工具挂载均符合 MiniMax 铁律。"""
    assert _normalize_arxiv_id("https://arxiv.org/abs/2305.12345v2") == "2305.12345v2"
    assert _normalize_arxiv_id("arXiv:2401.09876") == "2401.09876"
    assert "_" not in _sanitize_filename_with_spaces("Deep_BSDE_Solver: Part_1?", "fallback")

    meta = _parse_crossref_item(
        {
            "title": ["Physics_Informed_Neural_Operators"],
            "author": [{"given": "Zongyi", "family": "Li"}],
            "published-print": {"date-parts": [[2024]]},
            "container-title": ["JMLR"],
            "DOI": "10.1000/test.doi",
        }
    )
    assert meta["book_citation"] == "《Physics Informed Neural Operators》（JMLR，2024）"
    assert "@article{" in _build_bibtex(meta)

    team = build_research_team(model="dummy")
    coord_tools = {t.name for t in team.coordinator.tools if isinstance(t, FunctionTool)}
    for required in (
        "web_search",
        "fetch_webpage",
        "verify_citation_doi",
        "download_and_ingest_arxiv",
        "list_workspace_files",
        "inspect_file_outline",
        "read_workspace_file",
        "search_workspace_code",
        "run_python_analysis",
        "read_document_file",
        "read_local_file",
        "list_local_directory",
    ):
        assert required in coord_tools, f"Coordinator missing {required}"

    # 总控瘦身边界：写文件与终端命令由专员（Coder / PaperWriter / Debugger / Illustrator）独占
    assert "edit_workspace_file" not in coord_tools
    assert "run_workspace_command" not in coord_tools
    for exec_ag in (team.coder, team.paper_writer, team.debugger, team.illustrator):
        exec_tools = {t.name for t in exec_ag.tools if isinstance(t, FunctionTool)}
        assert "edit_workspace_file" in exec_tools, f"{exec_ag.name} missing edit_workspace_file"
        assert "run_workspace_command" in exec_tools, f"{exec_ag.name} missing run_workspace_command"

    for ag in (team.paper_writer, team.analyst, team.illustrator, team.debugger, team.formulator):
        ag_tools = {t.name for t in ag.tools if isinstance(t, FunctionTool)}
        assert "read_local_file" in ag_tools, f"{ag.name} missing read_local_file"
    assert "list_local_directory" in {t.name for t in team.paper_writer.tools if isinstance(t, FunctionTool)}

    # 校验全部 7 专家所有工具满足 MiniMax 兼容铁律
    for ag in team.all_agents:
        for t in ag.tools:
            if isinstance(t, FunctionTool):
                assert t.strict_json_schema is False, f"{ag.name}.{t.name} must set strict_json_schema=False"
                assert t.name.isascii(), f"{ag.name}.{t.name} must be ASCII"


def test_global_local_file_reading_cross_workspace_and_security_guards(tmp_path: Path) -> None:
    """验证本机跨工作目录全局只读工具（PDF/LaTeX/目录浏览/带引号与 file:// 路径）、白名单开关、HITL 与敏感文件硬拦截。"""
    from dynopt.config import load_settings
    from dynopt.hitl import HitlPolicy
    from dynopt.tools.document import read_document_file
    from dynopt.tools.local_files import (
        list_local_directory,
        read_local_file,
        reset_local_read_policy,
        set_local_read_policy,
    )

    ws = tmp_path / "active_workspace"
    ws.mkdir(parents=True)
    (ws / "in_ws.txt").write_text("inside workspace", encoding="utf-8")

    # 模拟完全在当前工作区和 data/papers/ 之外的本机目录（类似 D:\Papers\manuscript\draft.pdf）
    ext_dir = tmp_path / "external_manuscript" / "ASR"
    ext_dir.mkdir(parents=True)
    ext_pdf = ext_dir / "sample_manuscript.pdf"
    pdoc = fitz.open()
    pdoc.set_metadata({"title": "Impulsive Orbital Pursuit Sample"})
    pg1 = pdoc.new_page()
    pg1.insert_text((60, 72), "SampleManuscript: Impulsive Orbital Pursuit-Evasion with Deep Q-Networks")
    pg2 = pdoc.new_page()
    pg2.insert_text((60, 72), "Section 4: Experimental fuel-optimal rendezvous results.")
    pdoc.save(str(ext_pdf))
    pdoc.close()

    ext_tex = ext_dir / "draft.tex"
    ext_tex.write_text("\\section{Intro}\nLine two formula $H(x,\\lambda)$.\nLine three.\n", encoding="utf-8")
    (ext_dir / ".env").write_text("SECRET=never_leak", encoding="utf-8")
    (ext_dir / ".env.example").write_text("LLM_MODEL=MiniMax-M4\n", encoding="utf-8")
    (ext_dir / "id_rsa").write_text("PRIVATE KEY", encoding="utf-8")
    (ext_dir / "private.key").write_text("KEY", encoding="utf-8")
    (ext_dir / "vault.sqlite").write_bytes(b"SQLite format 3\x00")
    ssh_dir = ext_dir / ".ssh"
    ssh_dir.mkdir()
    (ssh_dir / "config").write_text("Host demo\n", encoding="utf-8")

    other_ext = tmp_path / "another_drive_folder"
    other_ext.mkdir()
    other_file = other_ext / "notes.md"
    other_file.write_text("# External Notes\n", encoding="utf-8")

    tok_ws = set_active_workspace_root(ws)
    try:
        # 1. 默认开启本机全局只读：read_local_file 与 read_document_file 均可直接读跨工作区 PDF（支持带引号与 file:/// URI）
        r_pdf = _invoke_tool(read_local_file, {"file_path": f'"{ext_pdf}"', "start_page": 1, "end_page": 2})
        assert r_pdf["status"] == "ok", r_pdf
        assert r_pdf["in_workspace"] is False
        assert r_pdf["total_pages"] == 2
        assert "SampleManuscript" in r_pdf["content"] and "Experimental fuel-optimal" in r_pdf["content"]

        r_uri = _invoke_tool(read_local_file, {"file_path": f"file:///{ext_pdf.as_posix()}", "start_page": 2, "end_page": 2})
        assert r_uri["status"] == "ok" and r_uri["page_range"] == [2, 2]

        r_doc_tool = _invoke_tool(read_document_file, {"file_path": str(ext_pdf), "start_page": 1, "end_page": 1})
        assert r_doc_tool["status"] == "ok" and "SampleManuscript" in r_doc_tool["content"]

        # 2. 按行读取跨工作区 LaTeX 文本，以及 .env.example 允许读取
        r_tex = _invoke_tool(read_local_file, {"file_path": str(ext_tex), "start_line": 2, "end_line": 3})
        assert r_tex["status"] == "ok" and "2: Line two formula" in r_tex["content"]
        r_env_ex = _invoke_tool(read_local_file, {"file_path": str(ext_dir / ".env.example")})
        assert r_env_ex["status"] == "ok" and "MiniMax-M4" in r_env_ex["content"]

        # 3. 跨目录浏览只列出非敏感文件，自动隐藏 .env / id_rsa / .key / .sqlite / .ssh
        r_dir = _invoke_tool(list_local_directory, {"dir_path": str(ext_dir)})
        assert r_dir["status"] == "ok"
        listed_names = {item["name"] for item in r_dir["entries"]}
        assert "sample_manuscript.pdf" in listed_names and "draft.tex" in listed_names
        for hidden in (".env", "id_rsa", "private.key", "vault.sqlite", ".ssh"):
            assert hidden not in listed_names

        # 4. 敏感凭证、私钥、数据库、.ssh 目录与 UNC 网络共享路径硬拦截（全权限档位生效）
        for forbidden in (
            str(ext_dir / ".env"),
            str(ext_dir / "id_rsa"),
            str(ext_dir / "private.key"),
            str(ext_dir / "vault.sqlite"),
            str(ssh_dir / "config"),
            r"\\evil-server\share\sample_manuscript.pdf",
        ):
            r_bad = _invoke_tool(read_local_file, {"file_path": forbidden})
            assert r_bad["status"] == "error", f"Should block sensitive path: {forbidden}"
            assert "安全拦截" in r_bad["message"]

        # 5. 策略收紧校验：关闭全局读取 -> 拒绝外部路径但允许工作区；配置白名单目录 -> 仅放行白名单内目录
        tok_off = set_local_read_policy(allow_global=False, allowed_dirs=[])
        try:
            r_denied = _invoke_tool(read_local_file, {"file_path": str(ext_pdf)})
            assert r_denied["status"] == "error" and "ALLOW_GLOBAL_LOCAL_READ=false" in r_denied["message"]
            r_in = _invoke_tool(read_local_file, {"file_path": "in_ws.txt"})
            assert r_in["status"] == "ok" and "inside workspace" in r_in["content"]
        finally:
            reset_local_read_policy(tok_off)

        tok_wl = set_local_read_policy(allow_global=False, allowed_dirs=[ext_dir])
        try:
            assert _invoke_tool(read_local_file, {"file_path": str(ext_pdf)})["status"] == "ok"
            r_other_denied = _invoke_tool(read_local_file, {"file_path": str(other_file)})
            assert r_other_denied["status"] == "error" and "LOCAL_READ_ALLOWED_DIRS" in r_other_denied["message"]
        finally:
            reset_local_read_policy(tok_wl)

        # 6. 配置解析校验（从本地 .env 读取 ALLOW_GLOBAL_LOCAL_READ 与 LOCAL_READ_ALLOWED_DIRS）
        tmp_env = tmp_path / "test_local_read.env"
        tmp_env.write_text(
            f"ALLOW_GLOBAL_LOCAL_READ=true\nLOCAL_READ_ALLOWED_DIRS={ext_dir};{other_ext}\n",
            encoding="utf-8",
        )
        cfg = load_settings(
            project_root=tmp_path,
            local_env_file=tmp_env,
            shared_env_file=None,
        )
        assert cfg.allow_global_local_read is True
        assert set(cfg.resolved_local_read_allowed_dirs) == {ext_dir.resolve(), other_ext.resolve()}

        # 7. 四档权限协同：逐条审批弹窗确认，默认/智能放行/极速无阻直读
        req_rev = evaluate_hitl_approval(
            "read_local_file", {"file_path": str(ext_pdf)}, policy=HitlPolicy(permission_mode="request_review")
        )
        assert req_rev is not None and "sample_manuscript.pdf" in req_rev.reason
        assert evaluate_hitl_approval("list_local_directory", {"dir_path": str(ext_dir)}, policy=HitlPolicy(permission_mode="request_review")) is not None
        for mode_ok in ("default", "auto", "turbo"):
            assert evaluate_hitl_approval("read_local_file", {"file_path": str(ext_pdf)}, policy=HitlPolicy(permission_mode=mode_ok)) is None
    finally:
        reset_active_workspace_root(tok_ws)


def test_workspace_concurrent_atomic_edits_batch_outline_and_windows_multiline_cmd(tmp_path: Path) -> None:
    """回归测试真实日志暴露的 6 类工作区读写短板：并发写防丢改防损坏、批量原子替换/回滚、行号替换/CRLF/破损UTF-8恢复、大纲解析、单文件搜索与 Windows 多行 python -c。"""
    import concurrent.futures
    import contextvars
    import os

    from dynopt.hitl import HitlPolicy

    ws = tmp_path / "rw_upgrade_ws"
    ws.mkdir(parents=True)

    # 1. 构造含多章节中文内容的 Markdown（复现并发改同一文件的真实场景）
    doc_path = ws / "agent_math_convention.md"
    sections = [
        "# 数学符号与推演规范",
        "",
        "```python",
        "# 代码块里的注释绝不能被误识别为 Markdown 标题",
        "x = 1",
        "```",
        "",
    ]
    for i in range(1, 9):
        sections.append(f"## 第 {i} 章 动力学规范（版本A）")
        sections.append(f"第 {i} 章正文：伴随变量与脉冲跳变条件 $x(\\tau_k^+) = x(\\tau_k^-) + B u_k$。")
        sections.append("")
    doc_path.write_text("\n".join(sections), encoding="utf-8")

    # 构造 LaTeX / Python / JSON 样本检验 inspect_file_outline
    (ws / "paper.tex").write_text(
        "% \\section{CommentedOut}\n\\section{Introduction}\n\\label{sec:intro}\n\\subsection{Problem Setup}\n",
        encoding="utf-8",
    )
    (ws / "solver_demo.py").write_text(
        "class ImpulsiveSolver:\n    def step(self):\n        return 1\n\ndef compute_cost(x):\n    return x * x\n",
        encoding="utf-8",
    )
    (ws / "meta.json").write_text(json.dumps({"domain": "impulsive_control", "dims": [1, 2, 3]}), encoding="utf-8")

    tok = set_active_workspace_root(ws)
    try:
        edit_tool = make_edit_workspace_file_tool(HitlPolicy(permission_mode="turbo"))
        cmd_tool = make_workspace_command_tool(HitlPolicy(permission_mode="turbo"))

        # (A) 8 线程并发编辑同一中文文件：零丢改、零 UTF-8 损坏
        def _worker(idx: int) -> dict:
            return _invoke_tool(
                edit_tool,
                {
                    "rel_path": "agent_math_convention.md",
                    "mode": "replace",
                    "target_text": f"## 第 {idx} 章 动力学规范（版本A）",
                    "content": f"## 第 {idx + 1} 章 动力学规范（版本B）",
                },
            )

        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            futs = [pool.submit(contextvars.copy_context().run, _worker, i) for i in range(1, 9)]
            results = [f.result() for f in futs]

        assert all(r["status"] == "ok" for r in results), results
        strict_text = doc_path.read_bytes().decode("utf-8")
        for i in range(1, 9):
            assert f"## 第 {i + 1} 章 动力学规范（版本B）" in strict_text
            assert f"## 第 {i} 章 动力学规范（版本A）" not in strict_text

        # (B) inspect_file_outline 一步提取 Markdown / LaTeX / Python / JSON 结构（忽略代码块内 #）
        md_outline = _invoke_tool(inspect_file_outline, {"rel_path": "agent_math_convention.md"})
        assert md_outline["status"] == "ok" and md_outline["format"] == "markdown"
        md_titles = [item["title"] for item in md_outline["outline"]]
        assert "数学符号与推演规范" in md_titles
        assert "第 9 章 动力学规范（版本B）" in md_titles
        assert not any("代码块里的注释" in t for t in md_titles)

        tex_outline = _invoke_tool(inspect_file_outline, {"file_path": "paper.tex"})
        assert tex_outline["status"] == "ok" and tex_outline["format"] == "latex"
        tex_kinds = [(it["kind"], it["title"]) for it in tex_outline["outline"]]
        assert ("section", "Introduction") in tex_kinds
        assert ("label", "sec:intro") in tex_kinds
        assert not any(t == "CommentedOut" for _, t in tex_kinds)

        py_outline = _invoke_tool(inspect_file_outline, {"rel_path": "solver_demo.py"})
        assert py_outline["status"] == "ok"
        py_titles = [it["title"] for it in py_outline["outline"]]
        assert "ImpulsiveSolver" in py_titles and "ImpulsiveSolver.step" in py_titles and "compute_cost" in py_titles

        js_outline = _invoke_tool(inspect_file_outline, {"rel_path": "meta.json"})
        assert js_outline["status"] == "ok" and js_outline["format"] == "json" and js_outline["count"] == 2

        # (C) 修复单文件 search_workspace_code（原 os.walk 对单文件返回 0 条）+ context_lines 上下文
        sf_search = _invoke_tool(
            search_workspace_code,
            {"query": "脉冲跳变条件", "rel_path": "agent_math_convention.md", "context_lines": 1},
        )
        assert sf_search["status"] == "ok" and sf_search["match_count"] == 8
        assert sf_search["files_scanned"] == 1
        assert len(sf_search["matches"][0]["context"]) == 3

        # (D) batch_replace 单次原子多点替换 + 任意一项失败整批原子回滚 + 最相似候选行提示
        batch_ok = _invoke_tool(
            edit_tool,
            {
                "rel_path": "agent_math_convention.md",
                "mode": "batch_replace",
                "edits_json": json.dumps(
                    [
                        {"target_text": "版本B", "content": "版本C", "replace_all": True},
                        {"start_line": 1, "end_line": 1, "content": "# 数学符号与推演规范（定稿）"},
                    ],
                    ensure_ascii=False,
                ),
            },
        )
        assert batch_ok["status"] == "ok" and batch_ok["edits_applied"] == 2
        after_batch = doc_path.read_text(encoding="utf-8")
        assert after_batch.startswith("# 数学符号与推演规范（定稿）")
        assert "版本B" not in after_batch and after_batch.count("版本C") == 8

        batch_fail = _invoke_tool(
            edit_tool,
            {
                "rel_path": "agent_math_convention.md",
                "mode": "batch_replace",
                "edits_json": json.dumps(
                    [
                        {"target_text": "# 数学符号与推演规范（定稿）", "content": "# 不该生效的标题"},
                        {"target_text": "## 第 2 章 动力学规范(版本C)", "content": "## 第 2 章 已改"},
                    ],
                    ensure_ascii=False,
                ),
            },
        )
        assert batch_fail["status"] == "error" and batch_fail["failed_edit_index"] == 1
        assert len(batch_fail.get("closest_candidates", [])) >= 1
        # 确认第 0 项被原子回滚，原文件丝毫未变
        assert doc_path.read_text(encoding="utf-8") == after_batch

        # (E) CRLF 保留 + 末尾破损 UTF-8 字节 0x82 容错自愈 + file_path 别名 + 工作区内绝对路径 + replace_lines / append / delete
        crlf_file = ws / "damaged_crlf.md"
        crlf_file.write_bytes("# 首行\r\n第二行正文\r\n第三行结尾\r\n".encode("utf-8") + b"\x82")

        r_damaged = _invoke_tool(read_workspace_file, {"file_path": str(crlf_file), "start_line": 1, "end_line": 20})
        assert r_damaged["status"] == "ok"
        assert r_damaged["line_ending"] == "CRLF"
        assert "encoding_warning" in r_damaged
        assert "第二行正文" in r_damaged["content"]

        rep_lines = _invoke_tool(
            edit_tool,
            {
                "file_path": str(crlf_file),
                "mode": "replace_lines",
                "start_line": 2,
                "end_line": 2,
                "content": "第二行已按行号修订",
            },
        )
        assert rep_lines["status"] == "ok" and "encoding_warning" in rep_lines
        repaired_raw = crlf_file.read_bytes()
        assert b"\r\n" in repaired_raw
        repaired_str = repaired_raw.decode("utf-8")  # 严格 UTF-8 恢复无异常
        assert "第二行已按行号修订" in repaired_str

        app_res = _invoke_tool(edit_tool, {"rel_path": "damaged_crlf.md", "mode": "append", "content": "第四行追加"})
        assert app_res["status"] == "ok" and "第四行追加" in crlf_file.read_text(encoding="utf-8")

        del_res = _invoke_tool(edit_tool, {"rel_path": "damaged_crlf.md", "mode": "delete"})
        assert del_res["status"] == "ok" and del_res["deleted"] is True and not crlf_file.exists()

        # HITL delete 策略：auto / default / request_review 对 delete 均必须 high 风险确认；auto 对 batch_replace 免确认
        for pm in ("request_review", "default", "auto"):
            req = evaluate_hitl_approval(
                "edit_workspace_file",
                {"file_path": "temp_note.md", "mode": "delete"},
                policy=HitlPolicy(permission_mode=pm),
            )
            assert req is not None and req.risk_level == "high" and "temp_note.md" in req.reason
        assert (
            evaluate_hitl_approval(
                "edit_workspace_file",
                {"rel_path": "agent_math_convention.md", "mode": "batch_replace", "edits_json": "[]"},
                policy=HitlPolicy(permission_mode="auto"),
            )
            is None
        )
        assert (
            evaluate_hitl_approval(
                "edit_workspace_file",
                {"rel_path": "temp_note.md", "mode": "delete"},
                policy=HitlPolicy(permission_mode="turbo"),
            )
            is None
        )

        # (F) Windows 多行 python -c 直通执行（不经 cmd.exe 截断）+ 中文输出无乱码 + 错误提示
        multiline_py = (
            'python -c "\n'
            "from pathlib import Path\n"
            "Path('_multiline_ok.txt').write_text('多行脚本落盘成功', encoding='utf-8')\n"
            "print('第3章 校验通过')\n"
            '"'
        )
        cmd_res = _invoke_tool(cmd_tool, {"command": multiline_py})
        assert cmd_res["status"] == "ok", cmd_res
        assert cmd_res["returncode"] == 0
        assert "第3章 校验通过" in cmd_res["stdout"]
        assert (ws / "_multiline_ok.txt").read_text(encoding="utf-8") == "多行脚本落盘成功"

        if os.name == "nt":
            bad_win = _invoke_tool(cmd_tool, {"command": "nonexistent_dynopt_cmd_xyz"})
            assert bad_win["status"] == "nonzero_exit" and bad_win["returncode"] != 0
            assert "\ufffd" not in bad_win["stderr"]
            assert "hint" in bad_win

        # (G) 确认四大核心专家均已挂载 inspect_file_outline
        team = build_research_team(model="dummy")
        for ag in (team.coordinator, team.paper_writer, team.debugger, team.illustrator):
            names = {t.name for t in ag.tools if isinstance(t, FunctionTool)}
            assert "inspect_file_outline" in names, f"{ag.name} missing inspect_file_outline"
    finally:
        reset_active_workspace_root(tok)


def test_external_workspace_aware_artifact_outputs_and_no_path_jail_conflict(tmp_path: Path) -> None:
    """验证挂载外部项目工作区时，论文、控制图、框架图、轻分析与 CUDA 沙盒/校验器自动落盘至当前项目目录，且与 edit_workspace_file 零冲突。"""
    from dynopt.hitl import HitlPolicy
    from dynopt.sandbox.runner import LocalCudaSandbox
    from dynopt.tools.control_plots import _resolve_control_plot_dir
    from dynopt.tools.diagram import _resolve_diagrams_output_dir
    from dynopt.tools.paper import (
        create_modular_latex_project,
        write_tex_section,
    )
    from dynopt.tools.workspace import get_external_workspace_root
    from dynopt.verifiers.tools import verify_solution_artifacts

    # 未挂载外部目录时返回 None
    assert get_external_workspace_root() is None

    ext_ws = (tmp_path / "my_paper_project").resolve()
    ext_ws.mkdir(parents=True)
    tok = set_active_workspace_root(ext_ws)
    try:
        assert get_external_workspace_root() == ext_ws

        # 1. 论文工具自动落盘到 <ext_ws>/manuscript/mdpi/，且 edit_workspace_file 直接编辑 main.tex 零 Path-Jail 拦截
        proj_dir = create_modular_latex_project(
            "mdpi",
            title="Impulsive Stochastic Differential Game",
            abstract="Test abstract.",
            run_id="chat_demo_001",
        )
        assert proj_dir == (ext_ws / "manuscript" / "mdpi").resolve()
        assert (proj_dir / "main.tex").is_file()

        # write_tex_section 同时支持相对路径 manuscript/mdpi 与绝对路径
        sec_res = _invoke_tool(
            write_tex_section,
            {
                "project_dir": "manuscript/mdpi",
                "section_name": "01_intro.tex",
                "content": "\\section{Introduction}\nWorkspace-aligned intro.\n",
            },
        )
        assert sec_res["status"] == "ok"
        assert "Workspace-aligned intro." in (proj_dir / "sections" / "01_intro.tex").read_text(encoding="utf-8")

        edit_tool = make_edit_workspace_file_tool(HitlPolicy(permission_mode="turbo"))
        edit_res = _invoke_tool(
            edit_tool,
            {
                "file_path": str(proj_dir / "main.tex"),
                "mode": "replace",
                "target_text": "Impulsive Stochastic Differential Game",
                "content": "Impulsive Stochastic Differential Game (Revised)",
            },
        )
        assert edit_res["status"] == "ok", edit_res
        assert "(Revised)" in (proj_dir / "main.tex").read_text(encoding="utf-8")

        # 2. 控制曲线图与框架图目录自动指向 <ext_ws>/figures 与 <ext_ws>/diagrams
        assert _resolve_control_plot_dir("chat_demo_001") == (ext_ws / "figures").resolve()
        assert _resolve_diagrams_output_dir("chat_demo_001") == (ext_ws / "diagrams").resolve()

        # 3. 轻量数值分析沙盒输出到 <ext_ws>/.dynopt_runs/，并自动将 PNG 镜像到 figures/、数据镜像到 results/、可独立运行脚本镜像到 code/
        ana_res = execute_python_analysis(
            "import json\n"
            "import matplotlib.pyplot as plt\n"
            "plt.figure()\n"
            "plt.plot([0, 1], [1, 2])\n"
            "plt.savefig(OUT_DIR / 'fig_ws_demo.png')\n"
            "(OUT_DIR / 'exp_metrics.json').write_text(json.dumps({'gap': 1e-4}), encoding='utf-8')\n"
            "print('WS_ANALYSIS_OK')\n",
            save_script_name="solve_paper_exp",
        )
        assert ana_res["status"] == "ok", ana_res
        assert str(ext_ws / ".dynopt_runs") in ana_res["out_dir"]
        expected_fig = (ext_ws / "figures" / "fig_ws_demo.png").resolve()
        expected_res = (ext_ws / "results" / "exp_metrics.json").resolve()
        expected_script = (ext_ws / "code" / "solve_paper_exp.py").resolve()
        assert expected_fig.is_file()
        assert str(expected_fig) in ana_res["figure_files"]
        assert expected_res.is_file()
        assert str(expected_res) in ana_res["result_files"]
        assert expected_script.is_file()
        assert ana_res["saved_script_path"] == str(expected_script)
        # 验证镜像到 code/ 的脚本补齐独立路径头后可脱离沙盒直接独立运行复现
        import subprocess
        import sys

        standalone_run = subprocess.run(
            [sys.executable, "-B", str(expected_script)],
            cwd=str(ext_ws),
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=20,
            check=False,
        )
        assert standalone_run.returncode == 0, standalone_run.stderr
        assert "WS_ANALYSIS_OK" in standalone_run.stdout

        # 4. CUDA 沙盒（默认配置）落盘到 <ext_ws>/.dynopt_runs/<run_id>/，成功时自动镜像源码/数据/图表至 code/、results/、figures/
        sb = LocalCudaSandbox.from_settings()
        sb_res = sb.execute(
            "import json\n"
            "from pathlib import Path\n"
            "Path('artifacts').mkdir(exist_ok=True)\n"
            "Path('artifacts/metrics.json').write_text(json.dumps({'ok': True}), encoding='utf-8')\n"
            "Path('artifacts/policy_eval.py').write_text('def policy(x): return 0.0\\n', encoding='utf-8')\n"
            "print('SANDBOX_WS_OK')\n",
            run_id="ws_sb_check",
            timeout_seconds=15.0,
        )
        assert sb_res.success is True, sb_res
        assert Path(sb_res.work_dir).resolve() == (ext_ws / ".dynopt_runs" / "ws_sb_check").resolve()
        assert (ext_ws / ".dynopt_runs" / "ws_sb_check" / "artifacts" / "metrics.json").is_file()
        assert (ext_ws / "code" / "solver_ws_sb_check.py").is_file()
        assert (ext_ws / "code" / "policy_eval_ws_sb_check.py").is_file()
        assert (ext_ws / "results" / "ws_sb_check" / "metrics.json").is_file()
        assert str((ext_ws / "code" / "solver_ws_sb_check.py").resolve()) in sb_res.deliverable_code_files

        # verify_solution_artifacts 能自动定位到 <ext_ws>/.dynopt_runs/ws_sb_check/artifacts 并将校验报告落盘到 <ext_ws>/results/
        ver_res = _invoke_tool(
            verify_solution_artifacts,
            {
                "run_id": "ws_sb_check",
                "problem_spec_json": json.dumps(
                    {
                        "problem_id": "ws_sb_check",
                        "title": "Demo",
                        "problem_type": "optimal_control",
                        "horizon_type": "finite",
                        "state_dim": 1,
                        "control_dim": 1,
                        "state_vars": ["x"],
                        "control_vars": ["u"],
                        "dynamics_exprs": ["-x + u"],
                        "running_cost_expr": "0.5*x**2 + 0.5*u**2",
                        "terminal_cost_expr": "0.5*x**2",
                        "t0": 0.0,
                        "tf": 1.0,
                        "x0": [1.0],
                    }
                ),
            },
        )
        assert ".dynopt_runs" in ver_res["diagnostic_summary"]
        assert (ext_ws / "results" / "verification_ws_sb_check.json").is_file()

        # 4b. 符号推导落盘至 <ext_ws>/results/，且 collect_verified_evidence 自动汇总全部可见交付物清单
        from dynopt.tools.paper import collect_verified_evidence
        from dynopt.tools.symbolic import derive_optimal_control_system

        sym_res = _invoke_tool(
            derive_optimal_control_system,
            {
                "problem_type": "optimal_control",
                "state_vars": ["x"],
                "control_vars": ["u"],
                "dynamics_exprs": ["-x + u"],
                "running_cost_expr": "0.5*x**2 + 0.5*u**2",
                "terminal_cost_expr": "0.5*x**2",
                "problem_id": "ws_lqr_sym",
            },
        )
        assert sym_res["status"] == "ok"
        assert (ext_ws / "results" / "symbolic_ws_lqr_sym.json").is_file()

        ev_res = _invoke_tool(collect_verified_evidence, {})
        deliv = ev_res.get("project_deliverables") or {}
        assert "code/solve_paper_exp.py" in deliv.get("code", [])
        assert "code/solver_ws_sb_check.py" in deliv.get("code", [])
        assert "results/exp_metrics.json" in deliv.get("results", [])
        assert "figures/fig_ws_demo.png" in deliv.get("figures", [])
        assert "manuscript/mdpi/main.tex" in deliv.get("manuscript", [])
    finally:
        reset_active_workspace_root(tok)

    # 重置后恢复默认 None
    assert get_external_workspace_root() is None

    # 5. Web 看板与 /api/files/artifact 自动发现外部工作区论文与实验图，同时严守 Path-Jail 拦截敏感与越界文件
    from fastapi.testclient import TestClient

    from app.config import WebSettings
    from app.main import create_app

    (ext_ws / "manuscript" / "mdpi" / "main.pdf").write_bytes(b"%PDF-1.4\n%%EOF\n")
    (ext_ws / ".env").write_text("SECRET=123", encoding="utf-8")

    web_cfg = WebSettings(
        data_dir=tmp_path / "web_data",
        runs_dir=tmp_path / "web_runs",
        app_db_path=tmp_path / "web_data" / "app.sqlite",
        papers_upload_dir=tmp_path / "web_data" / "papers",
        static_dir=Path("static").resolve(),
        session_secret="test-ws-secret-key-0123456789",
    )
    app = create_app(web_settings=web_cfg)
    client = TestClient(app)
    r_reg = client.post("/api/auth/register", json={"username": "ws_art_user", "password": "pw_ws_art_user_123"})
    assert r_reg.status_code == 200
    r_att = client.post("/api/workspace/attach", json={"root_path": str(ext_ws), "name": "my_paper_project"})
    assert r_att.status_code == 200

    ov = client.get("/api/dashboard/overview").json()
    assert any(Path(m["pdf_path"]).resolve() == (ext_ws / "manuscript" / "mdpi" / "main.pdf").resolve() for m in ov["manuscripts"])
    assert any(r["run_id"] == "ws_sb_check" for r in ov["runs"])
    assert any(Path(c["path"]).resolve() == (ext_ws / "code" / "solve_paper_exp.py").resolve() for c in ov["code_files"])
    assert any(Path(r["path"]).resolve() == (ext_ws / "results" / "exp_metrics.json").resolve() for r in ov["result_files"])

    r_pdf_ok = client.get("/api/files/artifact", params={"path": str(ext_ws / "manuscript" / "mdpi" / "main.pdf")})
    assert r_pdf_ok.status_code == 200
    r_fig_ok = client.get("/api/files/artifact", params={"path": str(ext_ws / "figures" / "fig_ws_demo.png")})
    assert r_fig_ok.status_code == 200
    r_code_ok = client.get("/api/files/artifact", params={"path": str(ext_ws / "code" / "solve_paper_exp.py")})
    assert r_code_ok.status_code == 200
    r_res_ok = client.get("/api/files/artifact", params={"path": str(ext_ws / "results" / "exp_metrics.json")})
    assert r_res_ok.status_code == 200
    r_env_deny = client.get("/api/files/artifact", params={"path": str(ext_ws / ".env")})
    assert r_env_deny.status_code == 403
