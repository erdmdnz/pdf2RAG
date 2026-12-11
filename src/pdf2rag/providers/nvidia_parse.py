import json
import os
from dataclasses import dataclass

import httpx
from pydantic import BaseModel, Field, ValidationError

from pdf2rag.config import MAX_MULTIPART_BYTES, Settings

HTTP_ERRORS = {
    400: "invalid_request",
    401: "invalid_credentials",
    403: "access_denied",
    404: "endpoint_not_found",
    413: "payload_too_large",
    415: "unsupported_media_type",
    422: "invalid_image",
    429: "rate_limited",
    500: "provider_error",
    502: "bad_gateway",
    503: "provider_unavailable",
    504: "provider_deadline",
}


class ParseError(RuntimeError):
    def __init__(self, code: str, http_status: int | None = None):
        super().__init__(code)
        self.code = code
        self.http_status = http_status


def api_key() -> str:
    key = os.environ.get("NVIDIA_API_KEY", "").strip()
    if not key or any(not 33 <= ord(char) <= 126 for char in key):
        raise ValueError("Set a valid NVIDIA_API_KEY in the process environment")
    return key


class Usage(BaseModel):
    output_tokens: int = Field(ge=0, strict=True)


class Prediction(BaseModel):
    content: str
    finish_reason: str
    usage: Usage


@dataclass(frozen=True)
class RawResponse:
    body: bytes
    status_code: int
    retry_after: str | None = None

    def prediction(self) -> Prediction:
        if self.status_code != 200:
            raise ParseError(
                HTTP_ERRORS.get(self.status_code, "unexpected_http_status"),
                self.status_code,
            )
        if not self.body.strip():
            raise ParseError("empty_response", self.status_code)
        try:
            json.loads(self.body)
        except (ValueError, RecursionError):
            raise ParseError("invalid_json", self.status_code) from None
        try:
            return Prediction.model_validate_json(self.body)
        except ValidationError:
            raise ParseError("invalid_response_schema", self.status_code) from None


class NvidiaParseClient:
    def __init__(
        self,
        settings: Settings,
        credential: str,
        *,
        transport: httpx.BaseTransport | None = None,
    ):
        self.settings = settings
        self._http = httpx.Client(
            headers={
                "Authorization": f"Bearer {credential}",
                "Accept": "application/json",
            },
            timeout=httpx.Timeout(settings.timeout_seconds, connect=10),
            transport=transport,
            follow_redirects=False,
            trust_env=False,
        )

    def __enter__(self) -> "NvidiaParseClient":
        return self

    def __exit__(self, *_: object) -> None:
        self._http.close()

    def request_page(self, png: bytes) -> RawResponse:
        if len(png) >= MAX_MULTIPART_BYTES:
            raise ParseError("payload_too_large")
        files = {"document": ("page.png", png, "image/png")}
        if self.settings.max_output_tokens is not None:
            options = {
                "decoding": {"max_output_tokens": self.settings.max_output_tokens}
            }
            files["options"] = (None, json.dumps(options), "application/json")
        request = self._http.build_request("POST", self.settings.endpoint, files=files)
        if int(request.headers["Content-Length"]) > MAX_MULTIPART_BYTES:
            raise ParseError("payload_too_large")
        try:
            response = self._http.send(request)
        except httpx.TimeoutException:
            raise ParseError("network_timeout") from None
        except httpx.RequestError:
            raise ParseError("network_error") from None
        return RawResponse(
            response.content, response.status_code, response.headers.get("Retry-After")
        )
