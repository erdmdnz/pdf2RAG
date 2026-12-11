import json
import re
from itertools import groupby
from pathlib import Path

from pdf2rag.ingestion import sha256
from pdf2rag.models import Manifest
from pdf2rag.normalization import CleanBlock, CleanDocument, normalize_run
from pdf2rag.refinement import POLICY, Refinement, decide
from pdf2rag.storage import atomic_write

SOFT_CHARS = 1600
SECTION_HEADER = re.compile(r"^(?:[A-ZÇĞİÖŞÜ]|[0-9]{1,2}|[IVXLCDM]{2,5})[.)]\s*\w")
CHAPTER_HEADER = re.compile(r"^b[oö]l[uü]m\s+(?:[0-9]+|[ivxlcdm]+)\b", re.IGNORECASE)


def page_headers(blocks: list[CleanBlock]) -> list[tuple[str, CleanBlock]]:
    sections = {}
    chapters = {}
    for block in blocks:
        box = block.origin.bounding_box
        if block.block_type != "header" or box is None or box.y1 > 0.20:
            continue
        title = " ".join(block.text.replace("**", "").split())
        if not title or len(title) > 160:
            continue
        if SECTION_HEADER.match(title):
            sections.setdefault(title.casefold(), (title, block))
        elif CHAPTER_HEADER.match(title):
            chapters.setdefault(title.casefold(), (title, block))
    return list((sections or chapters).values())


def export_chunks(
    run: Path, manifest: Manifest, target: Path, refinement: Refinement | None = None
) -> Path:
    clean = CleanDocument.model_validate_json(normalize_run(run, manifest).read_bytes())
    if refinement and (
        refinement.document_id != clean.source.document_id
        or refinement.run_id != clean.run_id
        or refinement.policy_version != POLICY
    ):
        raise ValueError("Refinement does not match this extraction run and policy")
    reviews = (
        {page.page_number: page for page in refinement.pages} if refinement else {}
    )
    headings = {}
    lines = []
    for page in clean.pages:
        context = page_headers(page.blocks)
        review = reviews.get(page.page_number)
        originals = {block.block_id: block.text for block in page.blocks}
        decisions = (
            decide([decision.edit for decision in review.edits], originals)
            if review
            else []
        )
        replacements = {
            decision.edit.block_id: decision.edit
            for decision in decisions
            if decision.status == "applied_glossary"
        }
        pending = review and (
            review.error
            or (review.recovery and review.recovery.get("error"))
            or review.missing
            or review.uncertain
            or review.rejected_items
            or any(decision.status == "needs_review" for decision in decisions)
        )
        groups = []
        for _, section in groupby(
            page.blocks,
            key=lambda block: (
                tuple(block.section_path),
                block.role == "heading",
            ),
        ):
            batch = []
            chars = 0
            for block in section:
                if block.role == "margin" or not block.text.strip():
                    continue
                edit = replacements.get(block.block_id)
                value = (
                    re.sub(
                        rf"(?<!\w){re.escape(edit.original)}(?!\w)",
                        lambda _, replacement=edit.replacement: replacement,
                        block.text,
                        count=1,
                    )
                    if edit
                    else block.text
                )
                if block.role == "heading":
                    headings[block.block_id] = value.lstrip("# ").strip()
                if (
                    batch
                    and chars + len(value) > SOFT_CHARS
                    and block.block_type
                    not in {
                        "table_caption",
                        "figure_caption",
                        "footnote",
                    }
                ):
                    groups.append(batch)
                    batch, chars = [], 0
                batch.append((block, value))
                chars += len(value) + 2
            if batch:
                groups.append(batch)

        for group in groups:
            first = group[0][0]
            path = [
                headings.get(identifier, identifier)
                for identifier in first.section_path
            ]
            if first.role == "heading":
                path.append(headings[first.block_id])
            existing = {" ".join(title.casefold().split()) for title in path}
            header_context = [
                (title, block)
                for title, block in context
                if title.casefold() not in existing
            ]
            path = [title for title, _ in header_context] + path
            text = "\n\n".join(value for _, value in group)
            ids = [block.block_id for block, _ in group]
            fingerprint = json.dumps(
                [clean.source.document_id, clean.run_id, ids, path, text, POLICY],
                ensure_ascii=False,
                separators=(",", ":"),
            )
            lines.append(
                json.dumps(
                    {
                        "schema_version": "1.0",
                        "chunk_id": sha256(fingerprint.encode("utf-8")),
                        "document_id": clean.source.document_id,
                        "run_id": clean.run_id,
                        "page_number": page.page_number,
                        "section_path": path,
                        "text": text,
                        "block_types": list(
                            dict.fromkeys(block.block_type for block, _ in group)
                        ),
                        "review_status": "needs_review"
                        if pending or page.processing_status == "NEEDS_REVIEW"
                        else "unverified",
                        "sources": [
                            {
                                "block_id": block.block_id,
                                "page_number": block.page_number,
                                **block.origin.model_dump(mode="json"),
                            }
                            for block, _ in group
                        ]
                        + [
                            {
                                "block_id": block.block_id,
                                "page_number": block.page_number,
                                "role": "page_header",
                                **block.origin.model_dump(mode="json"),
                            }
                            for _, block in header_context
                        ],
                    },
                    ensure_ascii=False,
                )
            )
    destination = target / "chunks.jsonl"
    atomic_write(
        destination, ("\n".join(lines) + ("\n" if lines else "")).encode("utf-8")
    )
    return destination
