import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from itertools import batched
from pathlib import Path
from uuid import uuid4

import httpx
import pymupdf
from pydantic import BaseModel, Field

from pdf2rag.audit import AuditReport, CoverageRegion, artifact, checked_page
from pdf2rag.config import DEFAULT_MODEL, Settings
from pdf2rag.ingestion import sha256
from pdf2rag.models import BoundingBox, Manifest, ParsedPage
from pdf2rag.parsing import parse_blocks
from pdf2rag.providers.nvidia_omni import (
    MODEL,
    Classification,
    Edit,
    MissingBlock,
    UncertainBlock,
    read_proposals,
    request_proposals,
)
from pdf2rag.providers.nvidia_parse import NvidiaParseClient, ParseError, RawResponse
from pdf2rag.storage import atomic_write, page_name, write_json

POLICY = "1.0"
# Pilot spelling allowlist. All unlisted changes are review candidates.
GLOSSARY = {"güyüme": "büyüme"}
WORD = re.compile(r"[^\W\d_]+", re.UNICODE)
TOKEN = re.compile(r"[^\W\d_]+|[\W\d_]+", re.UNICODE)


def allowed_spelling(old: str, new: str) -> bool:
    left, right = TOKEN.findall(old), TOKEN.findall(new)
    if len(left) != len(right):
        return False
    changes = [(a, b) for a, b in zip(left, right, strict=True) if a != b]
    return len(changes) == 1 and all(
        WORD.fullmatch(a)
        and WORD.fullmatch(b)
        and GLOSSARY.get(a.casefold()) == b.casefold()
        for a, b in changes
    )


class EditDecision(BaseModel):
    edit: Edit
    status: str


class PageReview(BaseModel):
    page_number: int
    raw_path: str | None = None
    raw_sha256: str | None = None
    http_status: int | None = None
    error: str | None = None
    edits: list[EditDecision] = Field(default_factory=list)
    missing: list[MissingBlock] = Field(default_factory=list)
    uncertain: list[UncertainBlock] = Field(default_factory=list)
    recovery: dict | None = None
    previous_raw_paths: list[str] = Field(default_factory=list)
    rejected_items: int = 0
    classifications: list[Classification] = Field(default_factory=list)
    unclassified_block_ids: list[str] = Field(default_factory=list)
    reading_order: list[str] | None = None
    layout_review_required: bool = False
    rejected_missing: int = 0
    repaired_outer_brace: bool = False
    coverage_recovery: list[dict] = Field(default_factory=list)
    scope: str = "full_page"


class Refinement(BaseModel):
    schema_version: str = "1.0"
    policy_version: str = POLICY
    document_id: str
    run_id: str
    model: str = MODEL
    pages: list[PageReview]


def decide(edits: list[Edit], originals: dict[str, str]) -> list[EditDecision]:
    per_block = Counter(edit.block_id for edit in edits)
    results = []
    for edit in edits:
        text = originals.get(edit.block_id, "")
        old, new = edit.original, edit.replacement
        exact = list(re.finditer(rf"(?<!\w){re.escape(old)}(?!\w)", text))
        if not text or old not in text or old == new:
            status = "rejected"
        elif (
            per_block[edit.block_id] == 1
            and len(exact) == 1
            and allowed_spelling(old, new)
        ):
            status = "applied_glossary"
        else:
            status = "needs_review"
        results.append(EditDecision(edit=edit, status=status))
    return results


def refine_run(
    run: Path,
    manifest: Manifest,
    pages: list[int],
    key: str,
    *,
    recover_chart_neighbor: bool = False,
    resume_id: str | None = None,
    workers: int = 1,
    retry_format_errors: bool = False,
) -> tuple[Path, Refinement]:
    if not 1 <= workers <= 4:
        raise ValueError("Choose 1 to 4 Omni workers")
    if resume_id is not None and not re.fullmatch(r"[a-f0-9]{32}", resume_id):
        raise ValueError("Invalid refinement ID")
    target = run / "refinement" / (resume_id or uuid4().hex)
    if resume_id:
        report = Refinement.model_validate_json(artifact(target, "corrections.json"))
        if (report.document_id, report.run_id, report.model, report.policy_version) != (
            manifest.source.document_id,
            manifest.run_id,
            MODEL,
            POLICY,
        ):
            raise ValueError("Refinement does not match extraction or policy")
    else:
        target.mkdir(parents=True)
        report = Refinement(
            document_id=manifest.source.document_id, run_id=manifest.run_id, pages=[]
        )
        write_json(target / "corrections.json", report)
    existing = {page.page_number: page for page in report.pages}
    pending = []
    for number in pages:
        prior = existing.get(number)
        if prior and prior.error is None and prior.raw_path and prior.raw_sha256:
            try:
                if sha256(artifact(target, prior.raw_path)) == prior.raw_sha256:
                    continue
            except (OSError, ValueError):
                pass
        pending.append(number)

    with (
        httpx.Client(timeout=httpx.Timeout(150, connect=10), trust_env=False) as client,
        ThreadPoolExecutor(max_workers=workers) as pool,
    ):
        for batch in batched(pending, workers):
            futures = [
                pool.submit(
                    refine_page,
                    run,
                    manifest,
                    target,
                    number,
                    existing.get(number),
                    client,
                    key,
                    retry_format_errors=retry_format_errors,
                )
                for number in batch
            ]
            finished = []
            for future in as_completed(futures):
                review = future.result()
                finished.append(review)
                existing[review.page_number] = review
                report.pages = [existing[number] for number in sorted(existing)]
                write_json(target / "corrections.json", report)
            if any(
                review.http_status in {401, 403, 404, 429}
                or review.error == "omni_network_error"
                for review in finished
            ):
                break
            if recover_chart_neighbor:
                for review in sorted(finished, key=lambda item: item.page_number):
                    if review.error or review.missing:
                        continue
                    page = checked_page(run, manifest, review.page_number)
                    if not any(block.block_type == "chart" for block in page.blocks):
                        continue
                    image = artifact(run, page.image_path)
                    if sha256(image) != page.image_sha256:
                        review.error = "source_image_hash_mismatch"
                    else:
                        recover_neighbor(key, target, page, image, review)
                    write_json(target / "corrections.json", report)
    return target, report


def refine_page(
    run: Path,
    manifest: Manifest,
    target: Path,
    number: int,
    prior: PageReview | None,
    client: httpx.Client,
    key: str,
    *,
    retry_format_errors: bool = False,
) -> PageReview:
    review = attempt_refinement(run, manifest, target, number, prior, client, key)
    if retry_format_errors and review.error in {
        "omni_output_limit",
        "omni_invalid_proposals",
        "omni_incomplete",
        "omni_timeout",
    }:
        review = attempt_refinement(run, manifest, target, number, review, client, key)
    return review


def attempt_refinement(
    run: Path,
    manifest: Manifest,
    target: Path,
    number: int,
    prior: PageReview | None,
    client: httpx.Client,
    key: str,
) -> PageReview:
    review = PageReview(page_number=number)
    if prior:
        review.previous_raw_paths = [
            *prior.previous_raw_paths,
            *([prior.raw_path] if prior.raw_path else []),
        ]
    try:
        page = checked_page(run, manifest, number)
        if len(page.regions) > 1:
            raise ParseError("split_page_refinement_requires_full_image")
        image = artifact(run, page.image_path)
        if sha256(image) != page.image_sha256:
            raise ParseError("source_image_hash_mismatch")
        originals = {block.block_id: block.raw_text for block in page.blocks}
        aliases = {str(block.block_order): block.block_id for block in page.blocks}
        blocks = [
            {
                "block_id": str(block.block_order),
                "text": block.raw_text,
                "type": block.block_type,
                "box": block.bounding_box.model_dump() if block.bounding_box else None,
            }
            for block in page.blocks
        ]
        proposals = None
        output_limit = bool(prior and prior.error == "omni_output_limit")
        if prior and prior.http_status == 200 and prior.raw_path:
            try:
                body = artifact(target, prior.raw_path)
                if sha256(body) == prior.raw_sha256:
                    proposals = read_proposals(
                        httpx.Response(200, content=body), repair_outer_brace=False
                    )
            except ParseError as error:
                output_limit = error.code == "omni_output_limit"
            except (OSError, ValueError):
                pass
            if proposals is not None:
                review.raw_path, review.raw_sha256 = (
                    prior.raw_path,
                    prior.raw_sha256,
                )
                review.previous_raw_paths = prior.previous_raw_paths
                review.http_status = 200
        if proposals is None:
            table_check = bool(
                prior
                and prior.previous_raw_paths
                and any(block.block_type == "table" for block in page.blocks)
                and all(
                    block.block_type in {"table", "header", "footer", "page_number"}
                    for block in page.blocks
                )
            )
            if table_check:
                review.scope = "table_uncertainty"
            response = request_proposals(
                client,
                key,
                image,
                blocks,
                max_tokens=4096 if table_check else 16384 if output_limit else 8192,
                concise=prior is not None,
                table_check=table_check,
            )
            review.http_status = response.status_code
            # Each actual submission receives a unique name, including across interrupted runs.
            name = f"raw/{page_name(number)}_{uuid4().hex[:12]}.body"
            atomic_write(target / name, response.content)
            review.raw_path = name
            review.raw_sha256 = sha256(response.content)
            proposals = read_proposals(response)
        review.rejected_items = proposals.rejected_items
        review.repaired_outer_brace = proposals.repaired_outer_brace
        classifications = [
            item.model_copy(
                update={"block_id": aliases.get(item.block_id, item.block_id)}
            )
            for item in proposals.classifications
        ]
        counts = Counter(item.block_id for item in classifications)
        review.classifications = [
            item
            for item in classifications
            if item.block_id in originals and counts[item.block_id] == 1
        ]
        review.rejected_items += len(classifications) - len(review.classifications)
        classified = {item.block_id for item in review.classifications}
        review.unclassified_block_ids = [
            key for key in originals if key not in classified
        ]
        if proposals.reading_order is not None:
            order = [aliases.get(item, item) for item in proposals.reading_order]
            if Counter(order) == Counter(originals.keys()):
                review.reading_order = order
            else:
                review.layout_review_required = True
        elif review.scope == "full_page":
            review.layout_review_required = True
        for entry in proposals.uncertain:
            block_id = aliases.get(entry.block_id, entry.block_id)
            if block_id in originals:
                review.uncertain.append(entry.model_copy(update={"block_id": block_id}))
            else:
                review.rejected_items += 1
        for edit in proposals.edits:
            edit.block_id = aliases.get(edit.block_id, edit.block_id)
        for block in proposals.missing:
            block.after_block_id = aliases.get(
                block.after_block_id, block.after_block_id
            )
        review.edits = decide(proposals.edits, originals)
        review.missing = [
            block
            for block in proposals.missing
            if block.text.strip()
            and block.box.x1 > block.box.x0
            and block.box.y1 > block.box.y0
            and (block.after_block_id is None or block.after_block_id in originals)
            and all(block.text.strip() not in value for value in originals.values())
        ]
        review.rejected_missing = len(proposals.missing) - len(review.missing)
    except ParseError as error:
        review.error = error.code
    except (OSError, ValueError, KeyError):
        review.error = "missing_or_invalid_source_artifact"
    return review


def recover_neighbor(
    key: str,
    target: Path,
    page: ParsedPage,
    image: bytes,
    review: PageReview,
) -> None:
    chart = next(
        (
            block
            for block in page.blocks
            if block.block_type == "chart"
            and block.bounding_box
            and block.bounding_box.x1 < 0.72
        ),
        None,
    )
    if chart is None:
        return
    box = chart.bounding_box
    bounds = BoundingBox(x0=box.x1, y0=max(0, box.y0 - 0.08), x1=1, y1=box.y1)
    record, candidates = recover_crop(
        key, target, page, image, bounds, "neighbor", chart.block_id
    )
    review.recovery = record
    review.missing.extend(candidates)


def recover_crop(
    key: str,
    target: Path,
    page: ParsedPage,
    image: bytes,
    bounds: BoundingBox,
    tag: str,
    after_block_id: str | None = None,
) -> tuple[dict, list[MissingBlock]]:
    pix = pymupdf.Pixmap(image)
    rect = pymupdf.IRect(
        int(bounds.x0 * pix.width),
        int(bounds.y0 * pix.height),
        int(bounds.x1 * pix.width),
        int(bounds.y1 * pix.height),
    )
    record = {"model": DEFAULT_MODEL, "bounds": bounds.model_dump(), "error": None}
    if min(rect.width, rect.height) < 17:
        record["error"] = "recovery_crop_too_small"
        return record, []
    cropped = pymupdf.Pixmap(pymupdf.csRGB, rect, False)
    cropped.copy(pix, rect)
    cropped.set_origin(0, 0)
    png = cropped.tobytes("png")
    name = f"{page_name(page.page_number)}_{tag}_{uuid4().hex[:12]}"
    image_path, raw_path = (
        f"rendered/{name}.png",
        f"raw/{name}.body",
    )
    bounds = BoundingBox(
        x0=rect.x0 / pix.width,
        y0=rect.y0 / pix.height,
        x1=rect.x1 / pix.width,
        y1=rect.y1 / pix.height,
    )
    atomic_write(target / image_path, png)
    record.update(
        image_path=image_path, image_sha256=sha256(png), bounds=bounds.model_dump()
    )
    candidates = []
    try:
        settings = Settings(
            endpoint=f"https://ai.api.nvidia.com/v1/retrieval/{DEFAULT_MODEL}/parse"
        )
        with NvidiaParseClient(settings, key) as client:
            response = client.request_page(png)
        atomic_write(target / raw_path, response.body)
        record.update(
            raw_path=raw_path,
            raw_sha256=sha256(response.body),
            http_status=response.status_code,
        )
        candidates = crop_candidates(response, page, bounds, after_block_id)
    except ParseError as error:
        record["error"] = error.code
    return record, candidates


def crop_candidates(
    response: RawResponse,
    page: ParsedPage,
    bounds: BoundingBox,
    after_block_id: str | None = None,
) -> list[MissingBlock]:
    prediction = response.prediction()
    if prediction.finish_reason != "stop":
        raise ParseError("recovery_incomplete")
    candidates = []
    width, height = bounds.x1 - bounds.x0, bounds.y1 - bounds.y0
    for block in parse_blocks(prediction.content, page.document_id, page.page_number):
        box = block.bounding_box
        if (
            not block.raw_text.strip()
            or box is None
            or box.x1 <= box.x0
            or box.y1 <= box.y0
            or block.block_type == "chart"
            or any(
                block.raw_text.strip() in original.raw_text for original in page.blocks
            )
        ):
            continue
        # Text classified as a Figure still contains literal OCR from the crop.
        full_box = BoundingBox(
            x0=bounds.x0 + width * box.x0,
            y0=bounds.y0 + height * box.y0,
            x1=bounds.x0 + width * box.x1,
            y1=bounds.y0 + height * box.y1,
        )
        candidates.append(
            MissingBlock(
                text=block.raw_text, box=full_box, after_block_id=after_block_id
            )
        )
    return candidates


def add_unique_candidates(entry: PageReview, candidates: list[MissingBlock]) -> int:
    unique = {" ".join(block.text.casefold().split()) for block in entry.missing}
    accepted = 0
    for candidate in candidates:
        normalized = " ".join(candidate.text.casefold().split())
        if normalized not in unique:
            unique.add(normalized)
            entry.missing.append(candidate)
            accepted += 1
    return accepted


def reread_audit_regions(
    run: Path,
    target: Path,
    manifest: Manifest,
    review: Refinement,
    pages: list[int],
) -> int:
    if (manifest.source.document_id, manifest.run_id) != (
        review.document_id,
        review.run_id,
    ):
        raise ValueError("Refinement does not match selected extraction")
    added = 0
    for entry in review.pages:
        if entry.page_number not in pages or not entry.coverage_recovery:
            continue
        page = checked_page(run, manifest, entry.page_number)
        for record in entry.coverage_recovery:
            if record.get("error") or not record.get("raw_path"):
                continue
            body = artifact(target, record["raw_path"])
            if sha256(body) != record.get("raw_sha256"):
                raise ValueError("Recovery response hash mismatch")
            candidates = crop_candidates(
                RawResponse(body, record["http_status"]),
                page,
                BoundingBox.model_validate(record["bounds"]),
            )
            new = add_unique_candidates(entry, candidates)
            record["candidate_count"] = record.get("candidate_count", 0) + new
            added += new
    write_json(target / "corrections.json", review)
    return added


def recover_audit_regions(
    run: Path,
    target: Path,
    manifest: Manifest,
    review: Refinement,
    audit: AuditReport,
    pages: list[int],
    key: str,
    per_page: int,
    scan_regions: dict[int, list[CoverageRegion]] | None = None,
) -> None:
    expected = (manifest.source.document_id, manifest.run_id)
    if (review.document_id, review.run_id) != expected or (
        audit.document_id,
        audit.run_id,
    ) != expected:
        raise ValueError("Reports do not match the selected extraction")
    prior = {page.page_number: page for page in review.pages}
    areas = (
        scan_regions
        if scan_regions is not None
        else {
            page.page_number: page.suspect_regions for page in audit.native_comparisons
        }
    )
    basis = "scan_ocr" if scan_regions is not None else "embedded"
    for number in pages:
        entry = prior.get(number)
        if entry is None:
            continue
        source = checked_page(run, manifest, number)
        if len(source.regions) > 1:
            continue
        image = artifact(run, source.image_path)
        if sha256(image) != source.image_sha256:
            raise ValueError(f"Image hash mismatch on page {number}")
        done = {
            item["audit_region"]
            for item in entry.coverage_recovery
            if not item.get("error") and item.get("region_basis", "embedded") == basis
        }
        for index, region in enumerate(areas.get(number, [])[:per_page], 1):
            if index in done:
                continue
            box = region.box
            padded = BoundingBox(
                x0=max(0, box.x0 - 0.02),
                y0=max(0, box.y0 - 0.02),
                x1=min(1, box.x1 + 0.02),
                y1=min(1, box.y1 + 0.02),
            )
            record, candidates = recover_crop(
                key, target, source, image, padded, f"audit_{index}"
            )
            retained = add_unique_candidates(entry, candidates)
            record.update(
                audit_region=index, region_basis=basis, candidate_count=retained
            )
            entry.coverage_recovery.append(record)
            write_json(target / "corrections.json", review)
            if record.get("http_status") in {401, 403, 404, 429}:
                return
