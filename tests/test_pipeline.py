import json

import httpx
import pytest
from typer.testing import CliRunner

from pdf2rag.cli import app
from pdf2rag.models import Manifest
from pdf2rag.providers.nvidia_parse import NvidiaParseClient


def element(text, kind, x="0.1", y="0.5", x1="0.9"):
    return f"<x_{x}><y_{y}>{text}<x_{x1}><y_0.9><class_{kind}>"


def response(content, finish="stop"):
    return (
        "\n "
        + json.dumps(
            {
                "content": content,
                "finish_reason": finish,
                "usage": {"output_tokens": 42},
                "provider_extension": {"keep": True},
            },
            ensure_ascii=True,
            indent=1,
        )
        + "\n"
    ).encode()


def invoke_parse(monkeypatch, pdf, body, status=200, pages="1"):
    calls = []

    def request(incoming):
        calls.append(incoming)
        return httpx.Response(status, content=body)

    def make_client(settings, credential):
        return NvidiaParseClient(
            settings, credential, transport=httpx.MockTransport(request)
        )

    monkeypatch.setenv("NVIDIA_API_KEY", "fixture-key")
    monkeypatch.setattr("pdf2rag.cli.NvidiaParseClient", make_client)
    output = pdf.parent / "runs"
    result = CliRunner().invoke(
        app, ["parse", str(pdf), "--pages", pages, "--output", str(output)]
    )
    assert result.exit_code in {0, 1}, result.output
    manifest_files = list(output.glob("*/*/manifest.json"))
    return result, set(manifest_files), calls


def test_cli_pipeline_preserves_order_payload_and_runs(monkeypatch, pdf):
    text = [
        "Başlık",
        "Sol sütun: ≤ 2 mg, H₂O ve x². <literal>",
        "Sağ sütun",
        r"\begin{tabular}{cc} A & B\\\end{tabular}",
        "$x^2$",
        "Şekil açıklaması",
        "Alt bilgi",
        "Bilinmeyen sınıf",
    ]
    kinds = [
        "Title",
        "Text",
        "Text",
        "Table",
        "Formula",
        "Caption",
        "Page-footer",
        "Custom",
    ]
    content = "\n\n".join(
        element(
            value,
            kind,
            x="0.7" if index == 2 else "0.1",
            y="0.1" if index == 2 else "0.5",
        )
        for index, (value, kind) in enumerate(zip(text, kinds, strict=True))
    )
    body = response(content)
    result, manifests, calls = invoke_parse(monkeypatch, pdf, body)
    assert result.exit_code == 0, result.output
    assert len(calls) == 1
    (manifest_path,) = manifests
    run = manifest_path.parent
    manifest = Manifest.model_validate_json(manifest_path.read_bytes())
    assert manifest.pages[1].status == "EXPORTED"
    assert (run / "raw/page_0001.json").read_bytes() == body
    assert (run / "rendered/page_0001.png").read_bytes() in calls[0].content
    page = json.loads((run / "parsed/page_0001.json").read_bytes())
    assert page["raw_content"] == content
    assert page["raw_response_path"] == "raw/page_0001.json"
    assert [block["raw_text"] for block in page["blocks"]] == text
    assert page["blocks"][-1]["source_class"] == "Custom"
    assert page["blocks"][-1]["block_type"] == "unknown"
    for block in page["blocks"]:
        start, end = block["source_span"]
        assert block["raw_text"] in content[start:end]
    assert json.loads((run / "document.structured.json").read_bytes())["pages"] == [
        page
    ]
    markdown = run / "markdown/page_0001.md"
    assert markdown.read_text(encoding="utf-8").startswith("<!-- pdf2rag page=1")
    assert "# Başlık" in markdown.read_text(encoding="utf-8")
    markdown.unlink()
    runner = CliRunner()
    args = [
        manifest.source.document_id,
        "--output",
        str(run.parent.parent),
        "--run-id",
        manifest.run_id,
    ]
    assert runner.invoke(app, ["status", *args]).exit_code == 0
    assert runner.invoke(app, ["export", *args, "--format", "markdown"]).exit_code == 0
    assert markdown.exists()
    assert len(calls) == 1

    result, runs, second_calls = invoke_parse(
        monkeypatch, pdf, response(element("New", "Text"))
    )
    assert result.exit_code == 0
    assert len(second_calls) == 1
    assert len(runs) == 2
    assert (run / "raw/page_0001.json").read_bytes() == body


@pytest.mark.parametrize(
    ("content", "finish", "warning"),
    [
        ("", "stop", "empty_content"),
        (
            element("Kısmi", "Text") + "<x_0.2><y_0.1>tail",
            "length",
            "generation_incomplete",
        ),
        (element("B", "Text", x="2"), "stop", "invalid_coordinates"),
        ("untagged <b>text</b>", "stop", "unparsed_content"),
        (element("Again", "Text"), "repetition", "generation_incomplete"),
    ],
)
def test_review_pages_keep_partial_data(monkeypatch, pdf, content, finish, warning):
    body = response(content, finish)
    result, paths, calls = invoke_parse(monkeypatch, pdf, body)
    assert result.exit_code == 1
    (path,) = paths
    manifest = Manifest.model_validate_json(path.read_bytes())
    assert manifest.pages[1].status == "NEEDS_REVIEW"
    assert warning in manifest.pages[1].warnings
    assert (path.parent / "raw/page_0001.json").read_bytes() == body
    assert (path.parent / "markdown/page_0001.md").exists()
    assert len(calls) == 1


def test_invalid_body_is_kept_without_exporting_a_page(monkeypatch, pdf):
    body = b"<html>upstream error</html>"
    result, paths, _ = invoke_parse(monkeypatch, pdf, body)
    assert result.exit_code == 1
    (path,) = paths
    manifest = Manifest.model_validate_json(path.read_bytes())
    assert manifest.pages[1].status == "FAILED"
    assert manifest.pages[1].error == "invalid_json"
    assert (path.parent / "raw/page_0001.body").read_bytes() == body
    assert not (path.parent / "parsed/page_0001.json").exists()


def test_access_failure_stops_remaining_pages(monkeypatch, pdf):
    result, paths, calls = invoke_parse(
        monkeypatch, pdf, b"{}", status=401, pages="1-2"
    )
    assert result.exit_code == 1
    assert len(calls) == 1
    (path,) = paths
    manifest = Manifest.model_validate_json(path.read_bytes())
    assert manifest.pages[1].error == "invalid_credentials"
    assert manifest.pages[2].status == "PENDING"


def test_inspect_and_offline_doctor(monkeypatch, pdf):
    runner = CliRunner()
    monkeypatch.delenv("NVIDIA_API_KEY", raising=False)
    result = runner.invoke(app, ["inspect", str(pdf)])
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["pages"][1]["rotation"] == 90
    result = runner.invoke(app, ["doctor"])
    assert result.exit_code == 1
    assert "NVIDIA_API_KEY" in result.output
    monkeypatch.setenv("NVIDIA_API_KEY", "fixture-secret")
    monkeypatch.setattr(
        "pdf2rag.cli.NvidiaParseClient", lambda *_: pytest.fail("unexpected API")
    )
    result = runner.invoke(app, ["doctor"])
    assert result.exit_code == 0, result.output
    assert "fixture-secret" not in result.output
