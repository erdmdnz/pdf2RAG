import json

import httpx
import pytest

from pdf2rag.config import Settings
from pdf2rag.providers.nvidia_parse import NvidiaParseClient, ParseError


def test_multipart():
    settings = Settings.from_environment(max_output_tokens=1024)

    def handle(request):
        assert str(request.url) == settings.endpoint
        assert request.method == "POST"
        assert request.headers["Authorization"] == "Bearer fixture-key"
        assert request.headers["Content-Type"].startswith("multipart/form-data;")
        assert b'name="document"; filename="page.png"' in request.content
        assert b"Content-Type: image/png" in request.content
        assert b'name="options"' in request.content
        assert b'{"decoding": {"max_output_tokens": 1024}}' in request.content
        assert b'name="model"' not in request.content
        return httpx.Response(
            200,
            json={
                "content": "sample",
                "finish_reason": "stop",
                "usage": {"output_tokens": 7},
            },
        )

    with NvidiaParseClient(
        settings, "fixture-key", transport=httpx.MockTransport(handle)
    ) as client:
        response = client.request_page(b"image")
    assert response.prediction().usage.output_tokens == 7


@pytest.mark.parametrize(
    ("status", "body", "code"),
    [
        (400, b"{}", "invalid_request"),
        (401, b"{}", "invalid_credentials"),
        (403, b"{}", "access_denied"),
        (413, b"{}", "payload_too_large"),
        (415, b"{}", "unsupported_media_type"),
        (429, b"{}", "rate_limited"),
        (500, b"{}", "provider_error"),
        (502, b"{}", "bad_gateway"),
        (503, b"{}", "provider_unavailable"),
        (504, b"{}", "provider_deadline"),
        (200, b"", "empty_response"),
        (200, b"<html>", "invalid_json"),
        (200, json.dumps([]).encode(), "invalid_response_schema"),
    ],
)
def test_error_classification(status, body, code):
    transport = httpx.MockTransport(
        lambda request: httpx.Response(status, content=body)
    )
    with NvidiaParseClient(
        Settings.from_environment(), "fixture", transport=transport
    ) as client:
        with pytest.raises(ParseError, match=code):
            client.request_page(b"image").prediction()


@pytest.mark.parametrize(
    ("exception", "code"),
    [(httpx.ReadTimeout, "network_timeout"), (httpx.ReadError, "network_error")],
)
def test_network_errors(exception, code):
    def handle(request):
        raise exception("fixture-key", request=request)

    with (
        NvidiaParseClient(
            Settings.from_environment(),
            "fixture-key",
            transport=httpx.MockTransport(handle),
        ) as client,
        pytest.raises(ParseError, match=f"^{code}$"),
    ):
        client.request_page(b"image")


def test_limit_includes_multipart_overhead(monkeypatch):
    monkeypatch.setattr("pdf2rag.providers.nvidia_parse.MAX_MULTIPART_BYTES", 20)
    with (
        NvidiaParseClient(
            Settings.from_environment(),
            "fixture-key",
            transport=httpx.MockTransport(lambda _: pytest.fail("oversized upload")),
        ) as client,
        pytest.raises(ParseError, match="payload_too_large"),
    ):
        client.request_page(b"image")
