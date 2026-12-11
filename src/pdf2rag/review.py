"""Persistent source review and immutable final document revisions."""

from datetime import UTC, datetime
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from typing import Literal

from filelock import FileLock
from pydantic import BaseModel, Field

from pdf2rag.audit import AuditReport, artifact, checked_page
from pdf2rag.evidence import final_evidence, write_evidence
from pdf2rag.exporters import page_markdown
from pdf2rag.models import Manifest
from pdf2rag.refinement import Refinement, decide
from pdf2rag.scan_audit import ScanAudit
from pdf2rag.storage import atomic_write, write_json

STATE_FILE = "review.json"


class Issue(BaseModel):
    code: str
    original: str | None = None
    suggestion: str | None = None
    box: dict | None = None
    detail: str | None = None


class ReviewPage(BaseModel):
    page_number: int
    text: str
    images: list[str]
    issues: list[Issue]
    status: Literal["pending", "unverified", "verified"]


class ReviewChange(BaseModel):
    revision: int = Field(ge=1)
    page_number: int = Field(ge=1)
    changed_at: datetime
    before_text: str
    after_text: str
    before_status: Literal["pending", "unverified", "verified"]
    confirmed_blank: bool = False
    active_seconds: int | None = Field(default=None, ge=0)


class ReviewDocument(BaseModel):
    version: Literal["1.0"] = "1.0"
    document_id: str
    run_id: str
    name: str
    expected_pages: int = 0
    revision: int = 0
    pages: list[ReviewPage] = Field(default_factory=list)
    history: list[ReviewChange] = Field(default_factory=list)


def approve_page(
    document: ReviewDocument,
    page: ReviewPage,
    text: str,
    *,
    confirmed_blank: bool = False,
    active_seconds: int | None = None,
) -> None:
    if not text.strip() and not confirmed_blank:
        raise ValueError("Sayfa metnini girin veya kaynağın boş olduğunu işaretleyin.")
    if confirmed_blank and (text.strip() or not page.images):
        raise ValueError(
            "Boş sayfa onayı için kaynak görseli ve boş düzenleyici gerekir."
        )
    document.revision += 1
    document.history.append(
        ReviewChange(
            revision=document.revision,
            page_number=page.page_number,
            changed_at=datetime.now(UTC),
            before_text=page.text,
            after_text=text,
            before_status=page.status,
            confirmed_blank=confirmed_blank,
            active_seconds=active_seconds,
        )
    )
    page.text, page.status = text, "verified"


def review_stats(document: ReviewDocument) -> dict:
    durations = [
        entry.active_seconds
        for entry in document.history
        if entry.active_seconds is not None
    ]
    return {
        "approvals": len(document.history),
        "timed_approvals": len(durations),
        "edited_approvals": sum(
            entry.before_text != entry.after_text for entry in document.history
        ),
        "median_active_seconds": median(durations) if durations else None,
        "total_active_seconds": sum(durations),
    }


def initialize_review(
    run: Path,
    manifest: Manifest,
    audit: AuditReport | None,
    refinement: Refinement | None,
    *,
    refresh: bool = False,
) -> ReviewDocument:
    document = ReviewDocument(
        document_id=manifest.source.document_id,
        run_id=manifest.run_id,
        name=manifest.source.original_filename,
        expected_pages=manifest.source.page_count,
    )
    reviews = (
        {page.page_number: page for page in refinement.pages} if refinement else {}
    )
    coverage = (
        {page.page_number: page.suspect_regions for page in audit.native_comparisons}
        if audit
        else {}
    )
    scan_pages = {}
    if (run / "scan-coverage.json").is_file():
        scan = ScanAudit.model_validate_json(artifact(run, "scan-coverage.json"))
        if (scan.document_id, scan.run_id) != (document.document_id, document.run_id):
            raise ValueError("Scan coverage report belongs to another run")
        scan_pages = {
            page.page_number: page for page in scan.pages if page.state == "review"
        }
    for number, record in sorted(manifest.pages.items()):
        issues = (
            [
                Issue(code=item.code)
                for item in audit.findings
                if item.page_number in {None, number} and item.severity != "info"
            ]
            if audit
            else [Issue(code="audit_unavailable")]
        )
        image_paths = [record.image_path] if record.image_path else []
        scan_page = scan_pages.get(number)
        if scan_page:
            issues.append(
                Issue(
                    code="scan_text_uncovered",
                    detail=(
                        f"Bağımsız OCR: {scan_page.words_in_text_boxes}/{scan_page.reference_words} "
                        "sözcük merkezi çıkarılan metin kutularında."
                    ),
                )
            )
            issues.extend(
                Issue(
                    code="scan_text_region",
                    box=region.box.model_dump(),
                    detail=f"Kutu dışında {region.uncovered_words} sözcük adayı.",
                )
                for region in scan_page.suspect_regions
            )
        issues.extend(
            Issue(
                code="native_text_region",
                box=region.box.model_dump(),
                detail=f"{region.uncovered_words} kaynak sözcüğünün konumu metin kutularının dışında.",
            )
            for region in coverage.get(number, [])
        )
        text = ""
        if record.status not in {"EXPORTED", "NEEDS_REVIEW"}:
            issues.append(Issue(code=record.error or "page_incomplete"))
        else:
            page = checked_page(run, manifest, number)
            image_paths = [region.image_path for region in page.regions] or image_paths
            issues.extend(
                Issue(code=code)
                for code in page.warnings
                if code not in {i.code for i in issues}
            )
            review = reviews.get(number)
            if refinement and review is None:
                issues.append(Issue(code="refinement_not_run"))
            if review:
                if review.unclassified_block_ids:
                    issues.append(
                        Issue(
                            code="omni_unclassified",
                            detail=f"{len(review.unclassified_block_ids)} blok sınıflandırılmadı.",
                        )
                    )
                if review.layout_review_required:
                    issues.append(Issue(code="omni_reading_order_unverified"))
                for item in review.classifications:
                    if item.review_required or item.content_category == "UNCERTAIN":
                        issues.append(
                            Issue(code="omni_classification_review", detail=item.reason)
                        )
                if review.rejected_items:
                    issues.append(
                        Issue(
                            code="invalid_model_proposals",
                            detail=f"{review.rejected_items} model önerisi biçim doğrulamasından geçmedi.",
                        )
                    )
                for code in (
                    review.error,
                    (review.recovery or {}).get("error"),
                    *(entry.get("error") for entry in review.coverage_recovery),
                ):
                    if code:
                        issues.append(Issue(code=code))
                originals = {block.block_id: block.raw_text for block in page.blocks}
                blocks = {block.block_id: block for block in page.blocks}
                for decision in decide([item.edit for item in review.edits], originals):
                    edit = decision.edit
                    block = blocks.get(edit.block_id)
                    if decision.status == "applied_glossary":
                        # The shared policy requires a single literal occurrence at this point.
                        if block.raw_text.count(edit.original) == 1:
                            block.normalized_text = block.raw_text.replace(
                                edit.original, edit.replacement, 1
                            )
                        else:
                            issues.append(
                                Issue(
                                    code="ambiguous_edit",
                                    original=edit.original,
                                    suggestion=edit.replacement,
                                )
                            )
                    elif decision.status != "rejected":
                        issues.append(
                            Issue(
                                code="omni_edit",
                                original=edit.original,
                                suggestion=edit.replacement,
                                box=block.bounding_box.model_dump()
                                if block and block.bounding_box
                                else None,
                            )
                        )
                for missing in review.missing:
                    issues.append(
                        Issue(
                            code="missing_text",
                            suggestion=missing.text,
                            box=missing.box.model_dump(),
                        )
                    )
                for uncertain in review.uncertain:
                    block = blocks.get(uncertain.block_id)
                    issues.append(
                        Issue(
                            code="omni_uncertain",
                            detail=uncertain.reason,
                            original=block.raw_text if block else None,
                            box=block.bounding_box.model_dump()
                            if block and block.bounding_box
                            else None,
                        )
                    )
            text = page_markdown(page).split("\n\n", 1)[-1].rstrip("\n")
        document.pages.append(
            ReviewPage(
                page_number=number,
                text=text,
                images=image_paths,
                issues=issues,
                status="pending" if issues else "unverified",
            )
        )
    with FileLock(run / ".review.lock"):
        if (run / STATE_FILE).is_file():
            existing = load_review(run)
            if not refresh:
                return existing
            refreshed = {page.page_number: page for page in document.pages}
            changed = False
            for current in existing.pages:
                updated = refreshed.get(current.page_number)
                if (
                    updated is None
                    or current.status == "verified"
                    or current.issues == updated.issues
                ):
                    continue
                current.issues, current.status = updated.issues, updated.status
                changed = True
            if changed:
                existing.revision += 1
                write_json(run / STATE_FILE, existing)
            return existing
        write_json(run / STATE_FILE, document)
        return document


def load_review(run: Path) -> ReviewDocument:
    return ReviewDocument.model_validate_json(artifact(run, STATE_FILE))


def final_directory(run: Path, revision: int) -> Path:
    return run / "final" / str(revision)


def finalize_review(run: Path, document: ReviewDocument) -> Path:
    if any(page.status == "pending" for page in document.pages):
        raise ValueError("İnceleme bekleyen sayfaları kaydedin.")
    path = final_directory(run, document.revision)
    if path.is_dir():
        return path
    markdown = (
        "\n\n".join(
            f"<!-- pdf2rag page={page.page_number} status={page.status} -->\n\n{page.text}"
            for page in document.pages
        )
        + "\n"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent, prefix=".export-") as temporary:
        snapshot = Path(temporary) / "snapshot"
        atomic_write(snapshot / "document.final.md", markdown.encode("utf-8"))
        write_json(snapshot / "document.final.json", document)
        write_evidence(snapshot / "chunks.jsonl", final_evidence(document))
        snapshot.rename(path)
    return path
