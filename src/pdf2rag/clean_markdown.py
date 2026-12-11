"""Publish a readable Markdown projection alongside immutable Parse outputs."""

import os
import re
from pathlib import Path

import pymupdf

from pdf2rag.audit import checked_page
from pdf2rag.exporters import page_markdown
from pdf2rag.models import BoundingBox, DocumentBlock, Manifest
from pdf2rag.refinement import EditDecision, Refinement, decide
from pdf2rag.storage import atomic_write

CLEAN_MARKDOWN = "document.clean.md"
PAGE_NUMBER = re.compile(r"^(?:(?:sayfa|page)\s*)?\d{1,4}$", re.IGNORECASE)
LABELLED_HEADING = re.compile(r"^(?:[A-ZÇĞİÖŞÜ]|[0-9]{1,2})[.)]\s*\w")
LAYOUT_MARKDOWN = re.compile(r"(?m)^\s{0,3}(?:#{1,6}|[-+*])\s+|\*\*|__")


def decorative_brands() -> tuple[str, ...]:
    return tuple(
        name.strip().casefold()
        for name in os.environ.get("PDF2RAG_DECORATIVE_BRANDS", "").split(",")
        if name.strip()
    )


def visible_block(block: DocumentBlock, brand_prefixes: tuple[str, ...] = ()) -> bool:
    text = block.raw_text.strip().strip("*# ").strip()
    box = block.bounding_box
    if not text or block.block_type in {"footer", "page_number"}:
        return False
    marginal = box is not None and (box.y1 <= 0.20 or box.y0 >= 0.86)
    if block.block_type == "header":
        return bool(box and box.y1 <= 0.20 and LABELLED_HEADING.match(text))
    brand = text.casefold().rstrip(".!…")
    if (
        marginal
        and box
        and block.block_type == "figure"
        and box.x1 - box.x0 <= 0.26
        and box.y1 - box.y0 <= 0.12
        and any(
            brand == prefix or brand.startswith(prefix + " ")
            for prefix in brand_prefixes
        )
    ):
        return False
    return not (marginal and (PAGE_NUMBER.fullmatch(text) or brand in brand_prefixes))


def layout_only(before: str, after: str) -> bool:
    """Permit Markdown markers and spacing while preserving every text token."""
    if any(char in before + after for char in "<>[]`|\\"):
        return False
    return (
        LAYOUT_MARKDOWN.sub("", before).split()
        == LAYOUT_MARKDOWN.sub("", after).split()
    )


def source_text(page: pymupdf.Page, box: BoundingBox) -> str:
    frame = page.rect
    bounds = (
        pymupdf.Rect(
            frame.x0 + box.x0 * frame.width,
            frame.y0 + box.y0 * frame.height,
            frame.x0 + box.x1 * frame.width,
            frame.y0 + box.y1 * frame.height,
        )
        * page.derotation_matrix
    )
    return " ".join(page.get_text("text", clip=bounds).split())


def corroborated_text(
    value: str, suggestions: list[EditDecision], reference: str
) -> str:
    if not reference:
        return value
    spans = []
    for decision in suggestions:
        old = decision.edit.original
        if value.count(old) != 1:
            return value
        start = value.index(old)
        spans.append((start, start + len(old), decision.edit.replacement))
    parts = []
    end = 0
    for start, stop, replacement in sorted(spans):
        if start < end:
            return value
        parts.extend((value[end:start], replacement))
        end = stop
    proposed = "".join([*parts, value[end:]])
    if (
        not any(char in proposed for char in "<>[]`|\\")
        and " ".join(proposed.split()) == reference
    ):
        return proposed
    return value


def export_clean_markdown(
    run: Path,
    manifest: Manifest,
    refinement: Refinement | None,
    *,
    source: pymupdf.Document | None = None,
) -> Path:
    brand_prefixes = decorative_brands()
    if refinement and (refinement.document_id, refinement.run_id) != (
        manifest.source.document_id,
        manifest.run_id,
    ):
        raise ValueError("Markdown refinement belongs to another run")
    reviews = (
        {page.page_number: page for page in refinement.pages} if refinement else {}
    )
    pages = []
    for number, entry in sorted(manifest.pages.items()):
        if entry.status not in {"EXPORTED", "NEEDS_REVIEW"}:
            continue
        page = checked_page(run, manifest, number)
        reference = source[number - 1] if source is not None else None
        review = reviews.get(number)
        originals = {block.block_id: block.raw_text for block in page.blocks}
        decisions = (
            decide([decision.edit for decision in review.edits], originals)
            if review and not review.error
            else []
        )
        by_block = {}
        for decision in decisions:
            if decision.status != "rejected":
                by_block.setdefault(decision.edit.block_id, []).append(decision)
        visible = []
        for block in page.blocks:
            if not visible_block(block, brand_prefixes):
                continue
            suggestions = by_block.get(block.block_id, [])
            value = block.normalized_text
            box = block.bounding_box
            if (
                suggestions
                and reference is not None
                and box is not None
                and block.block_type != "table"
            ):
                value = corroborated_text(
                    value, suggestions, source_text(reference, box)
                )
            if (
                value == block.normalized_text
                and len(suggestions) == 1
                and block.block_type != "table"
            ):
                decision = suggestions[0]
                old, new = decision.edit.original, decision.edit.replacement
                anchored = value.count(old) == 1
                if anchored:
                    proposed = value.replace(old, new, 1)
                    if decision.status == "applied_glossary" or (
                        old == value and layout_only(old, new)
                    ):
                        value = proposed
            value = re.sub(r"(?m)^(\s*)[•●▪]\s+", r"\1- ", value)
            visible.append(
                block.model_copy(
                    update={
                        "normalized_text": value,
                        "block_type": "section_heading"
                        if block.block_type == "header"
                        else block.block_type,
                    }
                )
            )
        text = (
            page_markdown(page.model_copy(update={"blocks": visible}))
            .split("\n\n", 1)[-1]
            .strip()
        )
        if text:
            pages.append(text)
    if not pages:
        raise ValueError("No document content available for clean Markdown")
    target = run / CLEAN_MARKDOWN
    atomic_write(target, ("\n\n".join(pages) + "\n").encode("utf-8"))
    return target
