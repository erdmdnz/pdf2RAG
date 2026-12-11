from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field, model_validator

from pdf2rag.config import API_VERSION, Settings

SCHEMA_VERSION = "1.0"
PageStatus = Literal[
    "PENDING",
    "RENDERED",
    "REQUESTING",
    "API_COMPLETED",
    "EXPORTED",
    "NEEDS_REVIEW",
    "FAILED",
]


class SourceDocument(BaseModel):
    schema_version: Literal["1.0"] = SCHEMA_VERSION
    document_id: str
    original_filename: str
    sha256: str
    file_size: int = Field(gt=0)
    page_count: int = Field(gt=0)
    ingestion_timestamp: datetime
    parser_backend: Literal["nvidia_parse"] = "nvidia_parse"
    parser_version: str
    api_version: str = API_VERSION
    processing_profile: Settings


class BoundingBox(BaseModel):
    x0: float = Field(ge=0, le=1)
    y0: float = Field(ge=0, le=1)
    x1: float = Field(ge=0, le=1)
    y1: float = Field(ge=0, le=1)
    coordinate_system: Literal["rendered_image_normalized"] = (
        "rendered_image_normalized"
    )

    @model_validator(mode="after")
    def validate_order(self) -> "BoundingBox":
        if self.x1 < self.x0 or self.y1 < self.y0:
            raise ValueError("Inverted bounding box")
        return self


class DocumentBlock(BaseModel):
    block_id: str
    document_id: str
    page_number: int = Field(ge=1)
    block_order: int = Field(ge=1)
    block_type: str
    source_class: str | None = None
    raw_text: str
    normalized_text: str
    bounding_box: BoundingBox | None = None
    source_span: tuple[int, int]
    region_id: str | None = None
    warnings: list[str] = Field(default_factory=list)


class PageRegion(BaseModel):
    region_id: str
    bounds: BoundingBox
    image_path: str
    image_sha256: str
    image_width: int
    image_height: int
    raw_response_path: str
    raw_response_sha256: str
    content_span: tuple[int, int]
    finish_reason: str
    output_tokens: int


class ParsedPage(BaseModel):
    schema_version: Literal["1.0"] = SCHEMA_VERSION
    document_id: str
    page_number: int = Field(ge=1)
    page_width: float
    page_height: float
    rotation: Literal[0, 90, 180, 270]
    image_width: int
    image_height: int
    render_dpi: int
    image_sha256: str
    image_path: str
    processing_status: Literal["EXPORTED", "NEEDS_REVIEW"]
    raw_response_path: str
    raw_response_sha256: str
    raw_content: str
    blocks: list[DocumentBlock]
    warnings: list[str]
    finish_reason: str
    output_tokens: int
    processing_duration_seconds: float
    processing_options_hash: str
    regions: list[PageRegion] = Field(default_factory=list)


class PageRecord(BaseModel):
    status: PageStatus = "PENDING"
    image_path: str | None = None
    raw_response_path: str | None = None
    parsed_path: str | None = None
    markdown_path: str | None = None
    warnings: list[str] = Field(default_factory=list)
    error: str | None = None
    http_status: int | None = None
    raw_attempt_paths: list[str] = Field(default_factory=list)
    cached_regions: int = 0


class Manifest(BaseModel):
    schema_version: Literal["1.0"] = SCHEMA_VERSION
    run_id: str
    source: SourceDocument
    processing_options_hash: str
    pages: dict[int, PageRecord]
    page_batches: list[list[int]] = Field(default_factory=list)


class StructuredDocument(BaseModel):
    schema_version: Literal["1.0"] = SCHEMA_VERSION
    run_id: str
    source: SourceDocument
    pages: list[ParsedPage]
