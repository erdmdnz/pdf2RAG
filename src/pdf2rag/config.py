import os
import re

import httpx
from pydantic import BaseModel, ConfigDict, Field, field_validator

API_VERSION = "v1"
DEFAULT_MODEL = "nvidia/nemotron-3.5-parse"
MAX_MULTIPART_BYTES = 100 * 1024 * 1024
MIN_IMAGE_DIMENSION = 17


class Settings(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)

    dpi: int = Field(default=150, gt=0)
    model_id: str = DEFAULT_MODEL
    endpoint: str
    timeout_seconds: float = Field(default=120, gt=0, allow_inf_nan=False)
    max_output_tokens: int | None = Field(default=None, ge=1, le=9000)

    @field_validator("endpoint")
    @classmethod
    def validate_endpoint(cls, value: str) -> str:
        try:
            url = httpx.URL(value)
        except httpx.InvalidURL:
            raise ValueError("Invalid NVIDIA endpoint") from None
        if (
            url.scheme != "https"
            or not url.host
            or url.userinfo
            or url.query
            or url.fragment
        ):
            raise ValueError(
                "Use an HTTPS endpoint without credentials, query or fragment"
            )
        return str(url)

    @classmethod
    def from_environment(cls, **overrides: object) -> "Settings":
        model_id = os.environ.get("PDF2RAG_NVIDIA_MODEL", DEFAULT_MODEL)
        if not re.fullmatch(r"[A-Za-z0-9_-]+/[A-Za-z0-9._-]+", model_id):
            raise ValueError("PDF2RAG_NVIDIA_MODEL must be an organization/model slug")
        endpoint = os.environ.get(
            "PDF2RAG_NVIDIA_ENDPOINT",
            f"https://ai.api.nvidia.com/{API_VERSION}/retrieval/{model_id}/parse",
        )
        return cls(model_id=model_id, endpoint=endpoint, **overrides)
