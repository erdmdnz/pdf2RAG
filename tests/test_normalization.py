import httpx
from typer.testing import CliRunner

from pdf2rag.chunks import export_chunks
from pdf2rag.cli import app
from pdf2rag.config import Settings
from pdf2rag.evidence import read_evidence
from pdf2rag.normalization import CleanDocument
from pdf2rag.providers.nvidia_parse import NvidiaParseClient
from pdf2rag.runner import run_parse


def test_semantic_projection_keeps_scientific_content_and_provenance(pdf):
    source = (
        "<x_0><y_0># Başlık<x_1><y_0.1><class_Title>\n"
        "<x_0><y_0.1>## İlaç<x_1><y_0.2><class_Section-header>\n"
        "<x_0><y_0.2>\nH₂O, ≤ 2 mg; kullanmayın.\n<x_1><y_0.3><class_Text>\n"
        "<x_0><y_0.9>1<x_1><y_1><class_Page-number>"
    )
    settings = Settings.from_environment()
    response = {
        "content": source,
        "finish_reason": "stop",
        "usage": {"output_tokens": 9},
    }
    transport = httpx.MockTransport(lambda _: httpx.Response(200, json=response))
    output = pdf.parent / "output"
    with NvidiaParseClient(settings, "fake", transport=transport) as client:
        run, manifest = run_parse(pdf, output, "1", settings, client)
    raw = (run / "raw/page_0001.json").read_bytes()
    result = CliRunner().invoke(
        app, ["normalize", manifest.source.document_id, "--output", str(output)]
    )
    assert result.exit_code == 0, result.output
    cleaned = CleanDocument.model_validate_json(
        (run / "document.cleaned.json").read_bytes()
    )
    title, heading, text, margin = cleaned.pages[0].blocks
    assert text.section_path == [title.block_id, heading.block_id]
    assert text.text == "H₂O, ≤ 2 mg; kullanmayın."
    assert text.changes == ["trim_outer_line_breaks"]
    assert margin.role == "margin"
    start, end = text.origin.raw_content_span
    assert "\n" + text.text + "\n" in source[start:end]
    assert (run / text.origin.raw_response_path).read_bytes() == raw


def test_chunk_export_keeps_page_header_context_and_citations(pdf):
    payloads = iter(
        [
            "<x_0><y_0>Publisher<x_0.2><y_0.05><class_Page-header>\n"
            "<x_0.2><y_0>BÖLÜM 6<x_0.5><y_0.05><class_Page-header>\n"
            "<x_0.5><y_0>**D. Post Endodontik Tedaviler**<x_1><y_0.05><class_Page-header>\n"
            "<x_0><y_0.1>Sınıflandırma<x_1><y_0.2><class_Section-header>\n"
            "<x_0><y_0.2>Özgün metin<x_1><y_0.4><class_Text>\n"
            "<x_0><y_0.5>E. Yanlış konum<x_1><y_0.6><class_Page-header>",
            "<x_0><y_0>BÖLÜM 7\nDiğer konu<x_1><y_0.06><class_Page-header>\n"
            "<x_0><y_0.1>Sonraki sayfa<x_1><y_0.2><class_Text>",
        ]
    )

    def response(_):
        return httpx.Response(
            200,
            json={
                "content": next(payloads),
                "finish_reason": "stop",
                "usage": {"output_tokens": 25},
            },
        )

    settings = Settings.from_environment()
    with NvidiaParseClient(
        settings, "fake", transport=httpx.MockTransport(response)
    ) as client:
        run, manifest = run_parse(pdf, pdf.parent / "out", "1-2", settings, client)

    destination = export_chunks(run, manifest, run)
    chunks = list(read_evidence(destination))
    assert [chunk.text for chunk in chunks] == [
        "Sınıflandırma",
        "Özgün metin",
        "Sonraki sayfa",
    ]
    assert chunks[1].section_path == ["D. Post Endodontik Tedaviler", "Sınıflandırma"]
    assert chunks[2].section_path == ["BÖLÜM 7 Diğer konu", "Sınıflandırma"]
    body, header = chunks[1].sources
    assert body.model_extra.get("role") is None
    assert header.model_extra["role"] == "page_header"
    assert header.block_id.endswith(":1:3")
    assert header.page_number == 1
    assert header.bounding_box.y1 == 0.05
    assert (run / header.model_extra["raw_response_path"]).is_file()
    previous = destination.read_bytes()
    assert export_chunks(run, manifest, run).read_bytes() == previous
