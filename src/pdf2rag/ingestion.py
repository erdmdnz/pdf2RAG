import hashlib
import re
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import pymupdf

from pdf2rag.config import MIN_IMAGE_DIMENSION, Settings
from pdf2rag.models import SourceDocument

MAX_RENDER_PIXELS = 40_000_000


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def open_pdf(data: bytes) -> pymupdf.Document:
    try:
        document = pymupdf.open(stream=data, filetype="pdf")
    except (RuntimeError, ValueError):
        raise ValueError("PDF could not be opened") from None
    return validate_pdf(document)


def validate_pdf(document: pymupdf.Document) -> pymupdf.Document:
    if not document.is_pdf or document.needs_pass or not document.page_count:
        document.close()
        raise ValueError("Expected a nonempty PDF that opens without a password")
    return document


@contextmanager
def read_source(
    path: Path, *, staged: bool = False
) -> Iterator[tuple[pymupdf.Document, str, int]]:
    if staged:
        # Staged files are private and sealed before the worker opens them.
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        with validate_pdf(pymupdf.open(path)) as document:
            yield document, digest, path.stat().st_size
    else:
        data = path.read_bytes()
        with open_pdf(data) as document:
            yield document, sha256(data), len(data)


def source_metadata(
    path: Path, digest: str, size: int, document: pymupdf.Document, settings: Settings
) -> SourceDocument:
    return SourceDocument(
        document_id=digest,
        sha256=digest,
        original_filename=path.name,
        file_size=size,
        page_count=document.page_count,
        ingestion_timestamp=datetime.now(UTC),
        parser_version=settings.model_id,
        processing_profile=settings,
    )


def page_numbers(selection: str, total_pages: int) -> list[int]:
    selected: set[int] = set()
    for segment in selection.split(","):
        match = re.fullmatch(r"([0-9]+)(?:\s*-\s*([0-9]+))?", segment.strip())
        if not match:
            raise ValueError("Use physical pages such as 1, 1-5 or 1,3-5")
        first = int(match[1])
        last = int(match[2] or match[1])
        if not 1 <= first <= last <= total_pages:
            raise ValueError(f"Page range must be ascending and within 1–{total_pages}")
        selected.update(range(first, last + 1))
    return sorted(selected)


@dataclass(frozen=True)
class RenderedPage:
    png: bytes
    width: int
    height: int


def pixel_bounds(rect: pymupdf.Rect, dpi: int) -> pymupdf.IRect:
    return (rect * pymupdf.Matrix(dpi / 72, dpi / 72)).irect


def render(
    page: pymupdf.Page, dpi: int, clip: pymupdf.Rect | None = None
) -> RenderedPage:
    dimensions = pixel_bounds(page.rect if clip is None else clip, dpi)
    if min(dimensions.width, dimensions.height) < MIN_IMAGE_DIMENSION:
        raise ValueError(
            "Rendered image must be at least 17 pixels on each side. Raise DPI."
        )
    # Local memory guard. The separate multipart limit is checked after encoding.
    if dimensions.width * dimensions.height > MAX_RENDER_PIXELS:
        raise ValueError(
            "Rendered image exceeds the local 40 megapixel limit. Lower DPI."
        )
    pixmap = page.get_pixmap(dpi=dpi, colorspace=pymupdf.csRGB, alpha=False, clip=clip)
    return RenderedPage(pixmap.tobytes("png"), pixmap.width, pixmap.height)
