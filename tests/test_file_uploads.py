"""零 Token 全链路测试：对话文档上传（PDF / Word / Excel / PPTX / CSV / Markdown / TeX）与上下文注入。"""

from __future__ import annotations

import asyncio
import io
import json
import zipfile
from pathlib import Path
from typing import Any, AsyncIterator

import pytest
from fastapi.testclient import TestClient

from app.config import WebSettings
from app.main import create_app
from dynopt.context import RunState
from dynopt.runner import StreamEvent


def _make_sample_pdf_bytes(text: str = "Optimal Control Draft Page 1") -> bytes:
    import fitz

    doc = fitz.open()
    try:
        p1 = doc.new_page()
        p1.insert_text((72, 72), text)
        p2 = doc.new_page()
        p2.insert_text((72, 72), "Page 2: Pontryagin Maximum Principle verification.")
        return doc.tobytes()
    finally:
        doc.close()


def _make_sample_docx_bytes() -> bytes:
    import docx

    d = docx.Document()
    d.add_heading("审稿意见回复草稿", level=1)
    d.add_paragraph("Reviewer 1 提出了收敛性证明与仿真步长敏感性两个关键问题。")
    tbl = d.add_table(rows=2, cols=2)
    tbl.cell(0, 0).text = "Method"
    tbl.cell(0, 1).text = "Fuel Cost"
    tbl.cell(1, 0).text = "IOPDQN"
    tbl.cell(1, 1).text = "0.142"
    buf = io.BytesIO()
    d.save(buf)
    return buf.getvalue()


def _make_sample_pptx_bytes() -> bytes:
    from pptx import Presentation

    prs = Presentation()
    slide = prs.slides.add_slide(prs.slide_layouts[1])
    slide.shapes.title.text = "DynOpt Framework Overview"
    slide.placeholders[1].text = "Stage 1: SymPy -> Stage 2: CUDA Sandbox"
    buf = io.BytesIO()
    prs.save(buf)
    return buf.getvalue()


def _make_sample_xlsx_bytes() -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(
            "xl/sharedStrings.xml",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
            "<si><t>Algorithm</t></si>"
            "<si><t>Error</t></si>"
            "<si><t>PINN</t></si>"
            "</sst>",
        )
        zf.writestr(
            "xl/worksheets/sheet1.xml",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
            "<sheetData>"
            '<row r="1"><c r="A1" t="s"><v>0</v></c><c r="B1" t="s"><v>1</v></c></row>'
            '<row r="2"><c r="A2" t="s"><v>2</v></c><c r="B2"><v>0.0012</v></c></row>'
            "</sheetData>"
            "</worksheet>",
        )
    return buf.getvalue()


def _build_test_app(tmp_path: Path, *, max_upload_mb: int = 50):
    settings = WebSettings(
        app_db_path=tmp_path / "data" / "app.sqlite",
        runs_dir=tmp_path / "runs",
        data_dir=tmp_path / "data",
        papers_upload_dir=tmp_path / "data" / "papers",
        uploads_dir=tmp_path / "data" / "uploads",
        browser_shots_dir=tmp_path / "data" / "browser_shots",
        default_workspace_root=tmp_path / "ws",
        static_dir=Path("E:/01DynOpt-Master/static"),
        session_secret="test-secret-file-uploads",
        require_auth=False,
        max_upload_mb=max_upload_mb,
    )
    (tmp_path / "ws").mkdir(parents=True, exist_ok=True)
    app = create_app(web_settings=settings, enable_mcp=False)
    return app, settings


def test_upload_multi_format_documents_and_security(tmp_path: Path):
    app, settings = _build_test_app(tmp_path)
    with TestClient(app) as client:
        # 1. PDF upload + metadata + serve + sidebar preview
        pdf_bytes = _make_sample_pdf_bytes("Orbital Rendezvous PDF Content")
        r_pdf = client.post(
            "/api/uploads/file",
            files={"file": ("航天器交会初稿.pdf", pdf_bytes, "application/pdf")},
        )
        assert r_pdf.status_code == 200, r_pdf.text
        pdf_info = r_pdf.json()["file"]
        assert pdf_info["filename"] == "航天器交会初稿.pdf"
        assert pdf_info["ext"] == ".pdf"
        assert pdf_info["page_count"] == 2
        assert pdf_info["url"].startswith("/api/uploads/file/doc_")

        r_raw = client.get(pdf_info["url"])
        assert r_raw.status_code == 200
        assert r_raw.content == pdf_bytes

        # Preview by abs_path AND by /api/uploads/file/{id} preserves original Chinese filename
        r_prev1 = client.get("/api/files/preview", params={"target": pdf_info["abs_path"]})
        assert r_prev1.status_code == 200
        assert r_prev1.json()["viewer_kind"] == "pdf"
        assert r_prev1.json()["name"] == "航天器交会初稿.pdf"
        assert r_prev1.json()["page_count"] == 2

        r_prev2 = client.get("/api/files/preview", params={"target": pdf_info["url"]})
        assert r_prev2.status_code == 200
        assert r_prev2.json()["viewer_kind"] == "pdf"
        assert r_prev2.json()["name"] == "航天器交会初稿.pdf"

        # 2. Word .docx upload + sidebar office preview
        docx_bytes = _make_sample_docx_bytes()
        r_docx = client.post(
            "/api/uploads/file",
            files={
                "file": (
                    "审稿意见回复.docx",
                    docx_bytes,
                    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                )
            },
        )
        assert r_docx.status_code == 200, r_docx.text
        docx_info = r_docx.json()["file"]
        assert docx_info["ext"] == ".docx"
        assert docx_info["filename"] == "审稿意见回复.docx"

        r_docx_prev = client.get("/api/files/preview", params={"target": docx_info["url"]})
        assert r_docx_prev.status_code == 200
        dprev = r_docx_prev.json()
        assert dprev["viewer_kind"] == "office"
        assert dprev["office_format"] == "docx"
        assert dprev["name"] == "审稿意见回复.docx"
        assert any("Reviewer 1" in p for p in dprev["paragraphs"])

        # 3. Excel .xlsx + PowerPoint .pptx + CSV + LaTeX
        r_xlsx = client.post(
            "/api/uploads/file",
            files={"file": ("metrics.xlsx", _make_sample_xlsx_bytes(), "application/octet-stream")},
        )
        assert r_xlsx.status_code == 200, r_xlsx.text
        assert r_xlsx.json()["file"]["sheet_count"] == 1

        r_pptx = client.post(
            "/api/uploads/file",
            files={"file": ("slides.pptx", _make_sample_pptx_bytes(), "application/octet-stream")},
        )
        assert r_pptx.status_code == 200, r_pptx.text
        assert r_pptx.json()["file"]["slide_count"] == 1

        r_tex = client.post(
            "/api/uploads/file",
            files={"file": ("section1.tex", b"\\section{Introduction}\nHamiltonian $H(x,p,u)$.", "text/plain")},
        )
        assert r_tex.status_code == 200

        # 4. Security & validation guards
        r_legacy = client.post(
            "/api/uploads/file",
            files={"file": ("old_report.doc", b"dummy", "application/msword")},
        )
        assert r_legacy.status_code == 400
        assert ".docx" in r_legacy.json()["detail"]

        r_bad_ext = client.post(
            "/api/uploads/file",
            files={"file": ("malware.exe", b"MZ...", "application/octet-stream")},
        )
        assert r_bad_ext.status_code == 400

        r_corrupt_pdf = client.post(
            "/api/uploads/file",
            files={"file": ("fake.pdf", b"not actually a pdf", "application/pdf")},
        )
        assert r_corrupt_pdf.status_code == 400
        # Corrupt file must not remain on disk
        leftovers = [p for p in settings.resolved_uploads_dir.iterdir() if p.suffix == ".pdf"]
        assert len(leftovers) == 1  # only the valid PDF

        # Path-Jail & .meta.json protection
        r_meta_get = client.get(f"/api/uploads/file/{pdf_info['file_id']}.meta.json")
        assert r_meta_get.status_code == 403
        r_meta_prev = client.get(
            "/api/files/preview",
            params={"target": str(settings.resolved_uploads_dir / f"{pdf_info['file_id']}.meta.json")},
        )
        assert r_meta_prev.status_code == 403


def test_chat_stream_and_inject_with_uploaded_files(tmp_path: Path):
    app, _ = _build_test_app(tmp_path)
    captured_prompts: list[str] = []

    async def fake_runner(
        message: str,
        mode: str,
        run_state: RunState,
        history: list[Any],
        approval_handler: Any,
    ) -> AsyncIterator[StreamEvent]:
        captured_prompts.append(message)
        yield StreamEvent(
            event_type="text_delta",
            agent_name="Coordinator",
            stage="分析附件",
            content="已阅读 PDF 与 Word 附件。",
        )
        yield StreamEvent(
            event_type="done",
            agent_name="Coordinator",
            stage="完成",
            content="已阅读 PDF 与 Word 附件。",
            metadata={"input_list": list(history) + [{"role": "user", "content": message}, {"role": "assistant", "content": "已阅读 PDF 与 Word 附件。"}]},
        )

    app.state.custom_runner = fake_runner

    with TestClient(app) as client:
        chat_id = client.post("/api/chats", json={"title": "新科研会话", "mode": "chat"}).json()["chat"]["chat_id"]

        pdf_info = client.post(
            "/api/uploads/file",
            files={"file": ("paper_draft.pdf", _make_sample_pdf_bytes("Pontryagin Costate Equations"), "application/pdf")},
        ).json()["file"]
        docx_info = client.post(
            "/api/uploads/file",
            files={"file": ("reviewer_notes.docx", _make_sample_docx_bytes(), "application/octet-stream")},
        ).json()["file"]
        xlsx_info = client.post(
            "/api/uploads/file",
            files={"file": ("results.xlsx", _make_sample_xlsx_bytes(), "application/octet-stream")},
        ).json()["file"]

        # Send with EMPTY message text and 3 uploaded files (PDF + Word + Excel)
        resp = client.post(
            f"/api/chats/{chat_id}/stream",
            json={
                "message": "",
                "mode": "chat",
                "files": [pdf_info["file_id"], docx_info["file_id"], xlsx_info["file_id"]],
            },
        )
        assert resp.status_code == 200, resp.text
        assert "已阅读 PDF 与 Word 附件。" in resp.text

        # Model prompt MUST contain extracted PDF, Word paragraph + table, Excel rows, and absolute paths
        assert len(captured_prompts) == 1
        prompt = captured_prompts[0]
        assert "paper_draft.pdf" in prompt
        assert "Pontryagin Costate Equations" in prompt
        assert "reviewer_notes.docx" in prompt
        assert "Reviewer 1" in prompt
        assert "IOPDQN | 0.142" in prompt
        assert "results.xlsx" in prompt
        assert "PINN | 0.0012" in prompt
        assert pdf_info["abs_path"] in prompt

        # Persisted SQLite user_message stays clean (no raw text dump in user speech bubble)
        detail = client.get(f"/api/chats/{chat_id}").json()["chat"]
        user_items = [it for it in detail["items"] if it["event_type"] == "user_message"]
        assert len(user_items) == 1
        u_payload = user_items[0]["payload"]
        assert "paper_draft.pdf" in u_payload["content"]
        assert "Pontryagin Costate Equations" not in u_payload["content"]
        assert len(u_payload["files"]) == 3
        assert [f["filename"] for f in u_payload["files"]] == [
            "paper_draft.pdf",
            "reviewer_notes.docx",
            "results.xlsx",
        ]


def test_mid_run_inject_with_uploaded_file(tmp_path: Path):
    app, _ = _build_test_app(tmp_path)
    captured_prompts: list[str] = []
    started = asyncio.Event()

    async def slow_then_followup_runner(
        message: str,
        mode: str,
        run_state: RunState,
        history: list[Any],
        approval_handler: Any,
    ) -> AsyncIterator[StreamEvent]:
        captured_prompts.append(message)
        if len(captured_prompts) == 1:
            started.set()
            await asyncio.sleep(0.15)
            yield StreamEvent(
                event_type="text_delta",
                agent_name="Coordinator",
                stage="执行原问题",
                content="原问题完成。",
            )
            yield StreamEvent(
                event_type="done",
                agent_name="Coordinator",
                stage="完成",
                content="原问题完成。",
            )
        else:
            yield StreamEvent(
                event_type="text_delta",
                agent_name="Coordinator",
                stage="顺接追加文件",
                content="追加 Markdown 附件已读取。",
            )
            yield StreamEvent(
                event_type="done",
                agent_name="Coordinator",
                stage="完成",
                content="追加 Markdown 附件已读取。",
            )

    app.state.custom_runner = slow_then_followup_runner

    with TestClient(app) as client:
        chat_id = client.post("/api/chats", json={"title": "新科研会话", "mode": "chat"}).json()["chat"]["chat_id"]
        md_info = client.post(
            "/api/uploads/file",
            files={"file": ("extra_notes.md", "# 补充条件\n控制约束 u_max = 2.5".encode("utf-8"), "text/markdown")},
        ).json()["file"]

        import threading

        inject_res: dict[str, Any] = {}

        def _inject_worker() -> None:
            import time

            for _ in range(40):
                if chat_id in app.state.active_runs:
                    break
                time.sleep(0.01)
            r = client.post(
                f"/api/chats/{chat_id}/inject",
                json={"message": "再结合这个补充条件", "files": [md_info["file_id"]]},
            )
            inject_res["status"] = r.status_code
            inject_res["body"] = r.json()

        t = threading.Thread(target=_inject_worker, daemon=True)
        t.start()
        resp = client.post(f"/api/chats/{chat_id}/stream", json={"message": "先算第一版", "mode": "chat"})
        t.join(timeout=5)

        assert resp.status_code == 200
        assert inject_res.get("status") == 200
        assert inject_res["body"]["injected"] is True
        assert len(captured_prompts) == 2
        assert "extra_notes.md" in captured_prompts[1]
        assert "u_max = 2.5" in captured_prompts[1]

        detail = client.get(f"/api/chats/{chat_id}").json()["chat"]
        user_items = [it for it in detail["items"] if it["event_type"] == "user_message"]
        assert len(user_items) == 2
        assert user_items[1]["payload"]["injected"] is True
        assert user_items[1]["payload"]["files"][0]["filename"] == "extra_notes.md"


def test_frontend_bundle_includes_document_upload_markers():
    dist_dir = Path("E:/01DynOpt-Master/static/dist/assets")
    assert dist_dir.is_dir()
    js_blob = "\n".join(p.read_text(encoding="utf-8", errors="ignore") for p in dist_dir.glob("*.js"))
    assert "上传文档或文件" in js_blob
    assert "/api/uploads/file" in js_blob
    assert "composerDocFileInput" in js_blob
