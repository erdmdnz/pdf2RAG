"""Project verified page content while retaining every extracted block for review."""

import json
import re
from collections import defaultdict
from os.path import relpath
from pathlib import Path

import pymupdf
from pydantic import BaseModel, Field

from pdf2rag.audit import checked_page
from pdf2rag.clean_markdown import decorative_brands, layout_only, source_text
from pdf2rag.exporters import page_markdown
from pdf2rag.models import BoundingBox, DocumentBlock, Manifest
from pdf2rag.providers.nvidia_omni import Classification, ContentCategory
from pdf2rag.refinement import EditDecision, PageReview, Refinement, decide
from pdf2rag.storage import atomic_write

PRESERVATION = "document.preservation.json"
RAG_JSON = "document.rag.json"
RAG_MARKDOWN = "document.rag.md"

PAGE_LABEL = re.compile(r"(?:sayfa\s+|page\s+)?\d{1,4}", re.I)
TOC_ENTRY = re.compile(r".+?(?:\.{3,}|…+|\t+)\s*\d{1,4}")
NAV_HEADINGS = {"içindekiler", "dizin", "contents", "index"}
CLINICAL_VALUE = re.compile(r"\d\s*(?:%|mg\b|kg\b|ml\b|µg\b|mmol\b)", re.I)
REFERENCE = re.compile(
    r"(?:doi:\s*10\.\d{4,9}/\S+|(?:ISBN|ISSN)\s*[-:\dXx ]+"
    r"|(?:Yazar|Yayıncı|Publisher|Author):\s*[\w .,&-]{2,100})",
    re.I,
)
AD = re.compile(
    r"(?:yayınevi reklamı|reklam|tanıtım|sipariş için:\s*(?:https?://|www\.)\S+)",
    re.I,
)
CLINICAL = re.compile(
    r"[\d%±]|\b(?:mg|kg|ml|µg|mmol|yok|değil)\b|kontrendik|endikasyon|kullanılma|önerilme|tedavi|doz",
    re.I,
)


class PreservedBlock(BaseModel):
    block_id: str
    original_text: str
    corrected_text: str
    content_category: ContentCategory
    rag_include: bool
    reason: str
    source_page: int
    bounding_box: BoundingBox | None
    review_required: bool
    block_type: str
    source_order: int
    source_span: tuple[int, int]
    region_id: str | None
    heading_level: int | None = None
    join_with_previous: bool = False
    corrections: list[EditDecision] = Field(default_factory=list)


def exclusion_evidence(
    block: DocumentBlock,
    category: ContentCategory,
    repeated_margin: set[str],
    brand_names: tuple[str, ...],
) -> bool:
    value = block.normalized_text.strip().strip("#* ").strip()
    box = block.bounding_box
    margin = bool(box and (box.y1 <= 0.15 or box.y0 >= 0.85))
    if not value or block.block_type in {
        "table",
        "formula",
        "equation",
        "figure_caption",
        "table_caption",
        "figure",
        "chart",
    }:
        return not value
    if category == "DECORATIVE":
        return bool(
            (margin and value.casefold().rstrip(".!…") in brand_names)
            or AD.fullmatch(value)
            or (
                margin
                and PAGE_LABEL.fullmatch(value)
                and (
                    block.block_type in {"page_number", "footer"}
                    or not value.isdecimal()
                )
            )
            or (
                margin
                and block.block_type in {"header", "footer"}
                and value in repeated_margin
                and not CLINICAL.search(value)
            )
        )
    if category == "NAVIGATIONAL":
        return all(
            line.casefold().replace("\u0307", "") in NAV_HEADINGS
            or (TOC_ENTRY.fullmatch(line) and not CLINICAL_VALUE.search(line))
            for line in map(str.strip, value.splitlines())
            if line
        )
    if category == "BIBLIOGRAPHIC":
        return value.casefold() in {"kaynakça", "references", "bibliography"} or bool(
            REFERENCE.fullmatch(value)
        )
    return False


def project_block(
    block: DocumentBlock,
    review: PageReview | None,
    classification: Classification | None,
    corrections: list[EditDecision],
    repeated_margin: set[str],
    reference: pymupdf.Page | None,
    brand_names: tuple[str, ...],
) -> PreservedBlock:
    value = block.normalized_text
    critical = bool(
        CLINICAL.search(value) or block.block_type in {"table", "formula", "equation"}
    )
    if len(corrections) == 1:
        decision = corrections[0]
        old, new = decision.edit.original, decision.edit.replacement
        if decision.status != "rejected" and value.count(old) == 1:
            proposed = value.replace(old, new, 1)
            if layout_only(value, proposed) or (
                not critical
                and block.block_type != "table"
                and (
                    decision.status == "applied_glossary"
                    or (
                        reference is not None
                        and block.bounding_box is not None
                        and source_text(reference, block.bounding_box)
                        == " ".join(proposed.split())
                        and not any(char in proposed for char in "<>[]`|\\")
                    )
                )
            ):
                value = proposed

    category = classification.content_category if classification else "UNCERTAIN"
    reason = classification.reason if classification else "classification_missing"
    uncertainty = bool(
        classification is None
        or classification.review_required
        or category == "UNCERTAIN"
        or (
            review
            and any(entry.block_id == block.block_id for entry in review.uncertain)
        )
    )
    evidence = exclusion_evidence(block, category, repeated_margin, brand_names)
    excluded_candidate = category in {"DECORATIVE", "NAVIGATIONAL", "BIBLIOGRAPHIC"}
    box = block.bounding_box
    printed_number = bool(
        block.block_type == "page_number"
        and box
        and (box.y1 <= 0.15 or box.y0 >= 0.85)
        and PAGE_LABEL.fullmatch(value.strip())
    )
    if printed_number and category == "UNCERTAIN":
        category, reason = "DECORATIVE", "printed_page_number"
    include = bool(value.strip()) and not (
        printed_number or (excluded_candidate and evidence and not uncertainty)
    )
    heading = None
    if block.block_type in {"title", "section_heading"}:
        match = re.match(r"^\s*(#{1,6})\s+", value)
        heading = len(match[1]) if match else 1 if block.block_type == "title" else 2
    if classification and category == "STRUCTURAL_METADATA" and not uncertainty:
        if block.block_type in {"title", "section_heading", "header", "paragraph"}:
            heading = classification.heading_level or heading
    return PreservedBlock(
        block_id=block.block_id,
        original_text=block.raw_text,
        corrected_text=value,
        content_category=category,
        rag_include=include,
        reason=reason,
        source_page=block.page_number,
        bounding_box=box,
        review_required=uncertainty
        or (excluded_candidate and include)
        or any(item.status != "applied_glossary" for item in corrections)
        or (critical and bool(corrections)),
        block_type=block.block_type,
        source_order=block.block_order,
        source_span=block.source_span,
        region_id=block.region_id,
        heading_level=heading,
        join_with_previous=bool(
            classification and classification.join_with_previous and not uncertainty
        ),
        corrections=corrections,
    )


def adjacent_paragraphs(previous: PreservedBlock, block: PreservedBlock) -> bool:
    left, right = previous.bounding_box, block.bounding_box
    return bool(
        block.block_type == previous.block_type == "paragraph"
        and block.content_category == previous.content_category == "CORE_CONTENT"
        and block.rag_include
        and previous.rag_include
        and not (block.review_required or previous.review_required)
        and block.heading_level is None
        and previous.heading_level is None
        and left
        and right
        and abs(left.x0 - right.x0) <= 0.05
        and 0 <= right.y0 - left.y1 <= 0.04
    )


def export_verified_document(
    run: Path,
    manifest: Manifest,
    refinement: Refinement | None,
    *,
    source: pymupdf.Document | None = None,
    output: Path | None = None,
    refinement_dir: Path | None = None,
) -> tuple[Path, Path, Path]:
    if refinement and (refinement.document_id, refinement.run_id) != (
        manifest.source.document_id,
        manifest.run_id,
    ):
        raise ValueError("Refinement belongs to another extraction")
    output = output or run
    reviews = (
        {page.page_number: page for page in refinement.pages} if refinement else {}
    )
    preserved_pages = []
    rag_pages = []
    markdown = []
    totals = dict(
        blocks=0,
        included=0,
        excluded=0,
        review_required=0,
        unclassified=0,
        rejected_items=0,
        rejected_edits=0,
        rejected_missing=0,
        missing_candidates=0,
    )
    pages = [
        checked_page(run, manifest, number)
        for number, record in sorted(manifest.pages.items())
        if record.status in {"EXPORTED", "NEEDS_REVIEW"}
    ]
    # A repeated running line can be removed if it also appears as a retained heading.
    heading_text = {
        block.normalized_text.strip().strip("#* ").strip()
        for page in pages
        for block in page.blocks
        if block.block_type in {"title", "section_heading"}
    }
    brand_names = decorative_brands()
    for page in pages:
        number = page.page_number
        saved = reviews.get(number)
        review = saved if saved is not None and not saved.error else None
        classifications = (
            {item.block_id: item for item in review.classifications} if review else {}
        )
        corrections = defaultdict(list)
        if review:
            originals = {block.block_id: block.raw_text for block in page.blocks}
            for item in decide([decision.edit for decision in review.edits], originals):
                corrections[item.edit.block_id].append(item)
        reference = source[number - 1] if source is not None else None
        blocks = [
            project_block(
                block,
                review,
                classifications.get(block.block_id),
                corrections[block.block_id],
                heading_text,
                reference,
                brand_names,
            )
            for block in page.blocks
        ]
        by_id = {block.block_id: block for block in blocks}
        order = (
            review.reading_order if review and review.reading_order is not None else []
        )
        order_valid = len(order) == len(by_id) and set(order) == by_id.keys()
        if not order_valid:
            order = list(by_id)
        selected = [by_id[key] for key in order if by_id[key].rag_include]
        positions = {key: index for index, key in enumerate(order)}
        for block in blocks:
            if block.join_with_previous:
                index = positions[block.block_id]
                previous = by_id[order[index - 1]] if index else None
                if (
                    not order_valid
                    or previous is None
                    or not adjacent_paragraphs(previous, block)
                ):
                    block.join_with_previous = False
                    block.review_required = True
        missing = review.missing if review else []
        page_metadata = {
            "source_page": number,
            "image_path": page.image_path,
            "parse_status": page.processing_status,
            "refinement_error": saved.error if saved else "refinement_not_run",
            "layout_review_required": not order_valid,
            "pending_missing_count": len(missing),
            "review_required": bool(
                not order_valid
                or missing
                or page.processing_status == "NEEDS_REVIEW"
                or any(block.review_required for block in blocks)
            ),
        }
        preserved_pages.append(
            {
                **page_metadata,
                "blocks": [block.model_dump(mode="json") for block in blocks],
                "reading_order": order,
                "parse_raw_path": page.raw_response_path,
                "parse_raw_sha256": page.raw_response_sha256,
                "image_sha256": page.image_sha256,
                "regions": [region.model_dump(mode="json") for region in page.regions],
                "omni_raw_path": (
                    (refinement_dir.relative_to(run) / saved.raw_path).as_posix()
                    if refinement_dir is not None and saved and saved.raw_path
                    else None
                ),
                "omni_raw_sha256": saved.raw_sha256 if saved else None,
                "omni_previous_raw_paths": (
                    [
                        (refinement_dir.relative_to(run) / path).as_posix()
                        for path in saved.previous_raw_paths
                    ]
                    if refinement_dir is not None and saved
                    else []
                ),
                "unclassified_block_ids": [
                    key for key in by_id if key not in classifications
                ],
                "missing": [item.model_dump(mode="json") for item in missing],
                "uncertain": [item.model_dump(mode="json") for item in review.uncertain]
                if review
                else [],
                "rejected_items": saved.rejected_items if saved else 0,
                "rejected_missing": saved.rejected_missing if saved else 0,
                "rejected_edits": [
                    item.model_dump(mode="json")
                    for decisions in corrections.values()
                    for item in decisions
                    if item.status == "rejected"
                ],
            }
        )
        rag_pages.append(
            {
                **page_metadata,
                "blocks": [
                    block.model_dump(
                        mode="json", exclude={"original_text", "corrections"}
                    )
                    for block in selected
                ],
            }
        )
        raw_blocks = {block.block_id: block for block in page.blocks}
        visible = []
        for block in selected:
            raw = raw_blocks[block.block_id]
            value = block.corrected_text
            kind = raw.block_type
            if block.heading_level is not None:
                value = (
                    f"{'#' * block.heading_level} {re.sub(r'^\s*#{1,6}\s+', '', value)}"
                )
                if kind == "header":
                    kind = "section_heading"
            if block.join_with_previous and visible:
                last = visible[-1]
                visible[-1] = last.model_copy(
                    update={
                        "normalized_text": last.normalized_text.rstrip()
                        + " "
                        + value.lstrip()
                    }
                )
            else:
                visible.append(
                    raw.model_copy(
                        update={"normalized_text": value, "block_type": kind}
                    )
                )
        if visible:
            body = page_markdown(page.model_copy(update={"blocks": visible})).split(
                "\n\n", 1
            )[-1]
            image_link = Path(relpath(run / page.image_path, output)).as_posix()
            markdown.append(
                f"<!-- pdf2rag page={number} review_required="
                f"{str(page_metadata['review_required']).lower()} pending_missing={len(missing)} -->"
                f"\n\n[Kaynak sayfa {number}](<{image_link}>)\n\n{body.strip()}"
            )
        totals["blocks"] += len(blocks)
        totals["included"] += len(selected)
        totals["excluded"] += len(blocks) - len(selected)
        totals["review_required"] += sum(block.review_required for block in blocks)
        totals["unclassified"] += len(by_id) - len(classifications)
        totals["rejected_items"] += saved.rejected_items if saved else 0
        totals["rejected_edits"] += len(preserved_pages[-1]["rejected_edits"])
        totals["rejected_missing"] += saved.rejected_missing if saved else 0
        totals["missing_candidates"] += len(missing)

    identity = {
        "schema_version": "1.0",
        "document_id": manifest.source.document_id,
        "run_id": manifest.run_id,
        "source_page_count": manifest.source.page_count,
    }
    page_status = {number: record.status for number, record in manifest.pages.items()}
    preservation_path, rag_json_path, md_path = (
        output / name for name in (PRESERVATION, RAG_JSON, RAG_MARKDOWN)
    )
    documents = (
        (
            preservation_path,
            {
                **identity,
                "page_status": page_status,
                "summary": totals,
                "pages": preserved_pages,
            },
        ),
        (rag_json_path, {**identity, "page_status": page_status, "pages": rag_pages}),
    )
    for path, document in documents:
        atomic_write(
            path,
            (json.dumps(document, ensure_ascii=False, indent=2) + "\n").encode("utf-8"),
        )
    atomic_write(
        md_path, ("\n\n".join(markdown) + ("\n" if markdown else "")).encode("utf-8")
    )
    return preservation_path, rag_json_path, md_path
