from collections import Counter, defaultdict
from pathlib import Path
from typing import Literal

import pymupdf
from pydantic import BaseModel, Field, ValidationError

from pdf2rag.ingestion import read_source, sha256
from pdf2rag.models import (
    BoundingBox,
    Manifest,
    ParsedPage,
    SourceDocument,
    StructuredDocument,
)
from pdf2rag.providers.nvidia_parse import ParseError, RawResponse
from pdf2rag.storage import write_json
from pdf2rag.tables import table_format


class Finding(BaseModel):
    code: str
    page_number: int | None = None
    severity: Literal["error", "review", "info"]


class CoverageRegion(BaseModel):
    box: BoundingBox
    uncovered_words: int


class NativeComparison(BaseModel):
    page_number: int
    native_chars: int
    extracted_chars: int
    outcome: Literal["whitespace_equal", "different", "no_embedded_text"]
    native_words: int | None = None
    words_in_text_boxes: int | None = None
    suspect_regions: list[CoverageRegion] = Field(default_factory=list)


def compare_coverage(
    source: pymupdf.Page, parsed: ParsedPage
) -> tuple[int, int, list[CoverageRegion]]:
    """Cross-check OCR boxes against native word locations without trusting native spelling."""
    frame = source.rect
    candidates = [
        block.bounding_box
        for block in parsed.blocks
        if block.bounding_box is not None
        and block.raw_text.strip()
        and block.block_type not in {"figure", "chart"}
    ]
    outside: dict[int, list[pymupdf.Rect]] = defaultdict(list)
    total = covered = 0
    for x0, y0, x1, y1, _, group, *_ in source.get_text("words"):
        rect = (pymupdf.Rect(x0, y0, x1, y1) * source.rotation_matrix) & frame
        if rect.is_empty:
            continue
        total += 1
        x = ((rect.x0 + rect.x1) / 2 - frame.x0) / frame.width
        y = ((rect.y0 + rect.y1) / 2 - frame.y0) / frame.height
        if any(box.x0 <= x <= box.x1 and box.y0 <= y <= box.y1 for box in candidates):
            covered += 1
        else:
            outside[group].append(rect)
    regions = []
    for words in sorted(outside.values(), key=len, reverse=True)[:5]:
        if len(words) < 6:
            break
        rect = pymupdf.Rect(words[0])
        for word in words[1:]:
            rect |= word
        regions.append(
            CoverageRegion(
                uncovered_words=len(words),
                box=BoundingBox(
                    x0=(rect.x0 - frame.x0) / frame.width,
                    y0=(rect.y0 - frame.y0) / frame.height,
                    x1=(rect.x1 - frame.x0) / frame.width,
                    y1=(rect.y1 - frame.y0) / frame.height,
                ),
            )
        )
    return total, covered, regions


class AuditReport(BaseModel):
    schema_version: Literal["1.0"] = "1.0"
    document_id: str
    run_id: str
    expected_pages: int
    selected_pages: list[int]
    unselected_pages: list[int]
    status_counts: dict[str, int]
    findings: list[Finding] = Field(default_factory=list)
    native_comparisons: list[NativeComparison] = Field(default_factory=list)


def artifact(run: Path, relative: str | None) -> bytes:
    if relative is None:
        raise FileNotFoundError("Missing artifact reference")
    path = (run / relative).resolve()
    if not path.is_relative_to(run.resolve()):
        raise ValueError("Artifact reference is outside the run")
    return path.read_bytes()


def checked_page(run: Path, manifest: Manifest, number: int) -> ParsedPage:
    record = manifest.pages[number]
    page = ParsedPage.model_validate_json(artifact(run, record.parsed_path))
    if (
        page.document_id != manifest.source.document_id
        or page.page_number != number
        or page.processing_options_hash != manifest.processing_options_hash
        or page.processing_status != record.status
    ):
        raise ValueError("Page identity does not match manifest")
    for order, block in enumerate(page.blocks, 1):
        start, end = block.source_span
        if (
            block.document_id != page.document_id
            or block.page_number != number
            or block.block_order != order
            or block.block_id != f"{page.document_id}:{number}:{order}"
            or not 0 <= start <= end <= len(page.raw_content)
            or block.raw_text not in page.raw_content[start:end]
        ):
            raise ValueError("Block identity or span is invalid")
    return page


def page_findings(page: ParsedPage) -> list[str]:
    findings = list(page.warnings)
    texts = [block.raw_text for block in page.blocks if block.raw_text.strip()]
    if not texts:
        findings.append("empty_extraction")
    elif len("".join(texts).strip()) < 12:
        findings.append("short_extraction")
    if any(count > 1 for count in Counter(text.strip() for text in texts).values()):
        findings.append("repeated_block_text")
    if any(
        block.block_type == "table" and table_format(block.raw_text) == "unparsed"
        for block in page.blocks
    ):
        findings.append("table_structure_unverified")
    for left, right in zip(page.blocks, page.blocks[1:], strict=False):
        first, second = left.bounding_box, right.bounding_box
        if first is None or second is None:
            continue
        horizontal_overlap = min(first.x1, second.x1) - max(first.x0, second.x0)
        if second.y0 + 0.05 < first.y0 and horizontal_overlap > 0.05:
            findings.append("possible_reading_order_jump")
            break
    return list(dict.fromkeys(findings))


def audit_run(
    run: Path,
    manifest: Manifest,
    pdf: Path | None = None,
    *,
    staged_source: bool = False,
) -> AuditReport:
    report = AuditReport(
        document_id=manifest.source.document_id,
        run_id=manifest.run_id,
        expected_pages=manifest.source.page_count,
        selected_pages=sorted(manifest.pages),
        unselected_pages=sorted(
            set(range(1, manifest.source.page_count + 1)) - manifest.pages.keys()
        ),
        status_counts=dict(
            Counter(record.status for record in manifest.pages.values())
        ),
    )

    def flag(
        code: str, severity: Literal["error", "review", "info"], page: int | None = None
    ):
        report.findings.append(Finding(code=code, severity=severity, page_number=page))

    try:
        metadata = SourceDocument.model_validate_json(
            artifact(run, "source/metadata.json")
        )
        if metadata != manifest.source:
            flag("source_metadata_mismatch", "error")
    except (OSError, ValueError, ValidationError):
        flag("source_metadata_missing_or_invalid", "error")

    completed = {}
    for number, record in sorted(manifest.pages.items()):
        if not 1 <= number <= manifest.source.page_count:
            flag("invalid_physical_page", "error", number)
        for path in record.raw_attempt_paths:
            try:
                artifact(run, path)
            except (OSError, ValueError):
                flag("missing_raw_attempt", "error", number)
        if record.status not in {"EXPORTED", "NEEDS_REVIEW"}:
            flag("selected_page_incomplete", "error", number)
            continue
        try:
            page = checked_page(run, manifest, number)
        except (OSError, ValueError, ValidationError):
            flag("parsed_page_missing_or_invalid", "error", number)
            continue
        completed[number] = page
        if not record.markdown_path or not (run / record.markdown_path).is_file():
            flag("missing_page_markdown", "error", number)
        for code in page_findings(page):
            flag(code, "review", number)
        for region in page.regions or [page]:
            try:
                image = artifact(run, region.image_path)
                raw = artifact(run, region.raw_response_path)
                prediction = RawResponse(raw, 200).prediction()
                if (
                    sha256(image) != region.image_sha256
                    or sha256(raw) != region.raw_response_sha256
                ):
                    flag("artifact_hash_mismatch", "error", number)
                start, end = (
                    region.content_span if page.regions else (0, len(page.raw_content))
                )
                if (
                    not 0 <= start <= end <= len(page.raw_content)
                    or prediction.content != page.raw_content[start:end]
                ):
                    flag("raw_content_link_mismatch", "error", number)
            except (OSError, ValueError, ParseError):
                flag("missing_or_invalid_render_or_raw", "error", number)

    try:
        combined = StructuredDocument.model_validate_json(
            artifact(run, "document.structured.json")
        )
        if (
            combined.source != manifest.source
            or combined.run_id != manifest.run_id
            or combined.pages != list(completed.values())
        ):
            flag("combined_json_mismatch", "error")
    except (OSError, ValueError, ValidationError):
        flag("combined_json_missing_or_invalid", "error")
    if not (run / "document.full.md").is_file():
        flag("missing_combined_markdown", "error")

    if pdf is not None:
        with read_source(pdf, staged=staged_source) as (document, digest, _):
            if digest != manifest.source.sha256:
                flag("source_pdf_hash_mismatch", "error")
            else:
                for number, page in completed.items():
                    if not 1 <= number <= document.page_count:
                        continue
                    source_page = document[number - 1]
                    native = " ".join(source_page.get_text().split())
                    extracted = " ".join(
                        " ".join(block.raw_text for block in page.blocks).split()
                    )
                    outcome = (
                        "no_embedded_text"
                        if not native
                        else "whitespace_equal"
                        if native == extracted
                        else "different"
                    )
                    total, covered, regions = compare_coverage(source_page, page)
                    report.native_comparisons.append(
                        NativeComparison(
                            page_number=number,
                            native_chars=len(native),
                            extracted_chars=len(extracted),
                            outcome=outcome,
                            native_words=total,
                            words_in_text_boxes=covered,
                            suspect_regions=regions,
                        )
                    )
                    if outcome == "different":
                        flag("embedded_text_differs", "review", number)
                    if total >= 12 and (covered / total < 0.7 or regions):
                        flag("native_text_uncovered", "review", number)
    write_json(run / "extraction_report.json", report)
    return report
