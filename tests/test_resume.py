import httpx
import pytest

from pdf2rag.config import Settings
from pdf2rag.providers.nvidia_parse import NvidiaParseClient
from pdf2rag.runner import run_parse

RESPONSE = {
    "content": "<x_0><y_0>Cached<x_1><y_1><class_Text>",
    "finish_reason": "stop",
    "usage": {"output_tokens": 6},
}


def test_export_failure_resumes_without_uploading(pdf, monkeypatch):
    output = pdf.parent / "output"
    settings = Settings.from_environment()
    sent = []

    def handle(request):
        sent.append(request)
        return httpx.Response(200, json=RESPONSE)

    with NvidiaParseClient(
        settings, "fake", transport=httpx.MockTransport(handle)
    ) as client:
        with monkeypatch.context() as patch:

            def fail(*_args, **_kwargs):
                raise OSError("simulated exporter failure")

            patch.setattr("pdf2rag.runner.export_document", fail)
            with pytest.raises(OSError, match="simulated"):
                run_parse(pdf, output, "1", settings, client)
        run, manifest = run_parse(pdf, output, "1", settings, client, resume=True)
        assert len(sent) == 1
        assert manifest.pages[1].cached_regions == 1
        assert (run / "document.full.md").is_file()
        (checkpoint,) = output.glob("*/.checkpoints/*.json")
        checkpoint.write_text("damaged")
        _, manifest = run_parse(pdf, output, "1", settings, client, resume=True)
        assert manifest.pages[1].cached_regions == 0
        assert len(sent) == 2


def test_retry_after_and_attempt_archiving(pdf, monkeypatch):
    settings = Settings.from_environment()
    waits = []
    monkeypatch.setattr("pdf2rag.retry.sleep", waits.append)
    responses = iter(
        [
            httpx.Response(429, json={"status": "busy"}, headers={"Retry-After": "2"}),
            httpx.Response(200, json=RESPONSE),
        ]
    )
    with NvidiaParseClient(
        settings,
        "fake",
        transport=httpx.MockTransport(lambda _: next(responses)),
    ) as client:
        run, manifest = run_parse(pdf, pdf.parent / "output", "1", settings, client)
    record = manifest.pages[1]
    assert waits == [2]
    assert record.status == "EXPORTED"
    assert record.raw_attempt_paths == ["raw/page_0001.json", "raw/page_0001_a2.json"]
    assert b"busy" in (run / record.raw_attempt_paths[0]).read_bytes()


def test_retry_after_long_wait_stops_without_retry(pdf, monkeypatch):
    monkeypatch.setattr("pdf2rag.retry.sleep", lambda _: pytest.fail("must not sleep"))
    settings = Settings.from_environment()

    def handle(_):
        return httpx.Response(429, json={}, headers={"Retry-After": "120"})

    with NvidiaParseClient(
        settings, "fake", transport=httpx.MockTransport(handle)
    ) as client:
        _, manifest = run_parse(pdf, pdf.parent / "output", "all", settings, client)
    assert manifest.pages[1].error == "rate_limited"
    assert manifest.pages[2].status == "PENDING"
