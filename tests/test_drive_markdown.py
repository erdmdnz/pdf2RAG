import httpx
import pymupdf
import pytest

from pdf2rag.clean_markdown import export_clean_markdown
from pdf2rag.config import Settings
from pdf2rag.providers.google_drive import download_pdf, drive_reference, list_pdfs
from pdf2rag.providers.nvidia_omni import Edit
from pdf2rag.providers.nvidia_parse import NvidiaParseClient
from pdf2rag.refinement import EditDecision, PageReview, Refinement
from pdf2rag.runner import run_parse

LINK = "https://drive.google.com/file/d/fakefile12345678/view?resourcekey=abcdefghi"


def test_drive_download_preserves_bytes_and_auth_scope(pdf):
    source = pdf.read_bytes()

    def response(request):
        assert request.url.host == "www.googleapis.com"
        assert request.headers["Authorization"] == "Bearer fake"
        if request.url.path == "/drive/v3/files":
            assert request.url.params["pageToken"] == "next"
            return httpx.Response(200, json={"files": [{"id": "fakefile12345678"}]})
        assert (
            request.headers["X-Goog-Drive-Resource-Keys"]
            == "fakefile12345678/abcdefghi"
        )
        if request.url.params.get("fields") == "name,mimeType":
            return httpx.Response(
                200, json={"name": "Drive sample copy", "mimeType": "application/pdf"}
            )
        assert request.url.params["alt"] == "media"
        return httpx.Response(200, content=source)

    with httpx.Client(transport=httpx.MockTransport(response)) as client:
        assert list_pdfs(client, "fake", "next")["files"][0]["id"] == "fakefile12345678"
        path, length = download_pdf(client, LINK, pdf.parent, len(source), "fake")
        assert path.name == "Drive sample copy.pdf"
        assert path.read_bytes() == source and length == len(source)
        with pytest.raises(ValueError, match="4 GiB"):
            download_pdf(client, LINK, pdf.parent, 10, "fake")
    with pytest.raises(ValueError, match="Google Drive"):
        drive_reference("https://drive.google.com.example/file/d/fakefile12345678/view")


def test_public_link_rejects_non_pdf_without_following_redirect(tmp_path):
    def response(request):
        assert request.url.host == "drive.usercontent.google.com"
        assert "authorization" not in request.headers
        return httpx.Response(302, headers={"Location": "http://127.0.0.1/private"})

    with httpx.Client(transport=httpx.MockTransport(response)) as client:
        with pytest.raises(ValueError, match="erişilemedi"):
            download_pdf(client, LINK, tmp_path, 1000, None)
    assert not list(tmp_path.iterdir())


def test_clean_markdown_filters_margins_and_applies_only_safe_edits(pdf, monkeypatch):
    monkeypatch.setenv("PDF2RAG_DECORATIVE_BRANDS", "Example Press")
    body = (
        "<x_0><y_0>Example Press<x_1><y_0.05><class_Page-header>\n"
        "<x_0><y_0.05>D. Kaynak başlığı<x_1><y_0.1><class_Page-header>\n"
        "<x_0><y_0.2>güyüme<x_1><y_0.3><class_Text>\n"
        "<x_0><y_0.3>Madde bir Madde iki<x_1><y_0.4><class_Text>\n"
        "<x_0><y_0.4>2 mg kullanmayın.<x_1><y_0.5><class_Text>\n"
        "<x_0><y_0.87>Example Press OCR noise<x_0.15><y_0.9><class_Figure>\n"
        "<x_0><y_0.9>128<x_1><y_0.95><class_Text>\n"
        "<x_0><y_0.95>Example Press<x_1><y_1><class_Page-footer>"
    )
    payload = {"content": body, "finish_reason": "stop", "usage": {"output_tokens": 80}}
    settings = Settings.from_environment()
    with NvidiaParseClient(
        settings,
        "fake",
        transport=httpx.MockTransport(lambda _: httpx.Response(200, json=payload)),
    ) as client:
        run, manifest = run_parse(pdf, pdf.parent / "out", "1", settings, client)
    identifier = manifest.source.document_id
    report = Refinement(
        document_id=identifier,
        run_id=manifest.run_id,
        pages=[
            PageReview(
                page_number=1,
                edits=[
                    EditDecision(
                        edit=Edit(
                            block_id=f"{identifier}:1:{number}",
                            original=old,
                            replacement=new,
                        ),
                        status="needs_review",
                    )
                    for number, old, new in (
                        (3, "güyüme", "büyüme"),
                        (4, "Madde bir Madde iki", "- Madde bir\n- Madde iki"),
                        (5, "2 mg kullanmayın.", "3 mg kullanın."),
                    )
                ],
            )
        ],
    )
    raw = (run / "document.full.md").read_bytes()
    output = export_clean_markdown(run, manifest, report).read_text(encoding="utf-8")
    assert (
        output
        == "## D. Kaynak başlığı\n\nbüyüme\n\n- Madde bir\n- Madde iki\n\n2 mg kullanmayın.\n"
    )
    assert (run / "document.full.md").read_bytes() == raw


def test_unlisted_omni_edit_requires_exact_source_box(pdf):
    payload = {
        "content": "<x_0><y_0>Sarnple<x_0.65><y_0.25><class_Text>",
        "finish_reason": "stop",
        "usage": {"output_tokens": 10},
    }
    settings = Settings.from_environment()
    with NvidiaParseClient(
        settings,
        "fake",
        transport=httpx.MockTransport(lambda _: httpx.Response(200, json=payload)),
    ) as client:
        run, manifest = run_parse(
            pdf, pdf.parent / "source-check", "1", settings, client
        )
    identifier = manifest.source.document_id
    decision = EditDecision(
        edit=Edit(
            block_id=f"{identifier}:1:1", original="Sarnple", replacement="Sample"
        ),
        status="needs_review",
    )
    ref = Refinement(
        document_id=identifier,
        run_id=manifest.run_id,
        pages=[PageReview(page_number=1, edits=[decision])],
    )
    no_source = export_clean_markdown(run, manifest, ref)
    assert no_source.read_text(encoding="utf-8") == "Sarnple\n"
    with pymupdf.open(pdf) as source:
        output = export_clean_markdown(run, manifest, ref, source=source)
    assert output.read_text(encoding="utf-8") == "Sample\n"
