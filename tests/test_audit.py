import httpx
import pymupdf
from typer.testing import CliRunner

from pdf2rag.audit import audit_run
from pdf2rag.cli import app
from pdf2rag.config import Settings
from pdf2rag.providers.nvidia_parse import NvidiaParseClient
from pdf2rag.runner import run_parse


def test_native_coverage_flags_a_page_classified_as_figure(tmp_path):
    pdf = tmp_path / "layout.pdf"
    with pymupdf.open() as document:
        source = document.new_page(width=300, height=250)
        for index in range(3):
            source.insert_text((20, 40 + index * 14), "one two three four five six")
        document.save(pdf)
    settings = Settings.from_environment()
    payload = {
        "content": "<x_0><y_0>Figure<x_1><y_1><class_Figure>",
        "finish_reason": "stop",
        "usage": {"output_tokens": 8},
    }
    with NvidiaParseClient(
        settings,
        "fake",
        transport=httpx.MockTransport(
            lambda _: httpx.Response(200, json=payload),
        ),
    ) as client:
        run, manifest = run_parse(pdf, tmp_path / "output", "1", settings, client)
    report = audit_run(run, manifest, pdf)
    (comparison,) = report.native_comparisons
    assert comparison.native_words == 18 and comparison.words_in_text_boxes == 0
    assert comparison.suspect_regions[0].uncovered_words == 18
    assert any(f.code == "native_text_uncovered" for f in report.findings)


def test_audit_detects_tampering_and_compares_source(pdf):
    settings = Settings.from_environment()
    prediction = {
        "content": "<x_0><y_0>Sample<x_1><y_1><class_Text>",
        "finish_reason": "stop",
        "usage": {"output_tokens": 3},
    }
    transport = httpx.MockTransport(lambda _: httpx.Response(200, json=prediction))
    output = pdf.parent / "output"
    with NvidiaParseClient(settings, "fake", transport=transport) as client:
        run, manifest = run_parse(pdf, output, "1", settings, client)

    report = audit_run(run, manifest, pdf)
    assert report.unselected_pages == [2]
    assert report.native_comparisons[0].outcome == "whitespace_equal"
    assert not any(finding.severity == "error" for finding in report.findings)
    (run / "raw/page_0001.json").write_bytes(
        (run / "raw/page_0001.json").read_bytes() + b" "
    )
    (run / "markdown/page_0001.md").unlink()
    findings = {item.code for item in audit_run(run, manifest).findings}
    assert {"artifact_hash_mismatch", "missing_page_markdown"} <= findings
    result = CliRunner().invoke(
        app, ["audit", manifest.source.document_id, "--output", str(output)]
    )
    assert result.exit_code == 1
    assert "extraction_report.json" in result.output
