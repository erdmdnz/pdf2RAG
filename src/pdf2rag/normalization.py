"""Versioned semantic projection with explicit links to immutable extraction sources."""

import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from pdf2rag.audit import checked_page
from pdf2rag.models import (
    BoundingBox,
    DocumentBlock,
    Manifest,
    PageRegion,
    SourceDocument,
)
from pdf2rag.storage import write_json
from pdf2rag.tables import table_format

ATX_HEADING = re.compile(r"^ {0,3}(#{1,6})[ \t]+")
TEXT_TYPES = {
    "title",
    "section_heading",
    "paragraph",
    "caption",
    "figure_caption",
    "table_caption",
}
MARGIN_TYPES = {"header", "footer", "page_number"}


class BlockSource(BaseModel):
    parsed_page_path: str
    raw_response_path: str
    raw_response_sha256: str
    region_id: str | None
    raw_content_span: tuple[int, int]
    bounding_box: BoundingBox | None


class CleanBlock(BaseModel):
    block_id: str
    page_number: int
    block_order: int
    block_type: str
    role: Literal["heading", "body", "margin"]
    heading_level: int | None = None
    section_path: list[str]
    text: str
    table_representation: str | None = None
    changes: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    origin: BlockSource


class CleanPage(BaseModel):
    page_number: int
    processing_status: Literal["EXPORTED", "NEEDS_REVIEW"]
    warnings: list[str]
    blocks: list[CleanBlock]


class CleanDocument(BaseModel):
    schema_version: Literal["1.0"] = "1.0"
    normalization_version: Literal["1.0"] = "1.0"
    run_id: str
    source: SourceDocument
    selected_pages: list[int]
    pages: list[CleanPage]


def heading_level(block: DocumentBlock, text: str) -> int | None:
    if block.block_type not in {"section_heading", "title"}:
        return None
    marker = ATX_HEADING.match(text)
    return len(marker[1]) if marker else 1 if block.block_type == "title" else 2


def normalize_run(run: Path, manifest: Manifest) -> Path:
    pages: list[CleanPage] = []
    headings: list[tuple[int, str]] = []
    previous_page = 0
    for number, record in sorted(manifest.pages.items()):
        if record.status not in {"EXPORTED", "NEEDS_REVIEW"}:
            continue
        page = checked_page(run, manifest, number)
        if record.parsed_path is None:
            raise ValueError("Missing parsed page reference")
        if number != previous_page + 1:
            headings.clear()
        previous_page = number
        regions: dict[str, PageRegion] = {
            region.region_id: region for region in page.regions
        }
        blocks = []
        for block in page.blocks:
            raw_text = block.raw_text
            text = (
                raw_text.strip("\r\n") if block.block_type in TEXT_TYPES else raw_text
            )
            level = heading_level(block, text)
            role = (
                "heading"
                if level
                else "margin"
                if block.block_type in MARGIN_TYPES
                else "body"
            )
            if level:
                while headings and headings[-1][0] >= level:
                    headings.pop()
            region = regions.get(block.region_id)
            start, end = block.source_span
            origin_offset = region.content_span[0] if region else 0
            blocks.append(
                CleanBlock(
                    block_id=block.block_id,
                    page_number=number,
                    block_order=block.block_order,
                    block_type=block.block_type,
                    role=role,
                    heading_level=level,
                    section_path=[identifier for _, identifier in headings],
                    text=text,
                    table_representation=table_format(text)
                    if block.block_type == "table"
                    else None,
                    changes=["trim_outer_line_breaks"] if text != raw_text else [],
                    warnings=block.warnings,
                    origin=BlockSource(
                        parsed_page_path=record.parsed_path,
                        region_id=block.region_id,
                        raw_response_path=region.raw_response_path
                        if region
                        else page.raw_response_path,
                        raw_response_sha256=region.raw_response_sha256
                        if region
                        else page.raw_response_sha256,
                        raw_content_span=(start - origin_offset, end - origin_offset),
                        bounding_box=block.bounding_box,
                    ),
                )
            )
            if level:
                headings.append((level, block.block_id))
        pages.append(
            CleanPage(
                page_number=number,
                processing_status=page.processing_status,
                warnings=page.warnings,
                blocks=blocks,
            )
        )
    result = run / "document.cleaned.json"
    write_json(
        result,
        CleanDocument(
            run_id=manifest.run_id,
            source=manifest.source,
            selected_pages=sorted(manifest.pages),
            pages=pages,
        ),
    )
    return result
