"""Summarize extraction and retrieval benchmarks using local run artifacts."""

import json
from collections import Counter
from pathlib import Path

from pdf2rag.audit import AuditReport, artifact
from pdf2rag.evidence import read_evidence
from pdf2rag.ingestion import sha256
from pdf2rag.models import Manifest
from pdf2rag.refinement import Refinement
from pdf2rag.review import STATE_FILE, load_review
from pdf2rag.scan_audit import ScanAudit
from pdf2rag.storage import atomic_write


def summarize(run: Path, refinement_dir: Path) -> dict:
    manifest = Manifest.model_validate_json(artifact(run, "manifest.json"))
    audit = AuditReport.model_validate_json(artifact(run, "extraction_report.json"))
    refinement = Refinement.model_validate_json(
        artifact(refinement_dir, "corrections.json")
    )
    key = (manifest.source.document_id, manifest.run_id)
    if any((item.document_id, item.run_id) != key for item in (audit, refinement)):
        raise ValueError("Benchmark artifacts belong to different extraction runs")

    reviews = {}
    for page in refinement.pages:
        if page.page_number not in manifest.pages or page.page_number in reviews:
            raise ValueError("Invalid refinement page identity")
        if (
            page.raw_path
            and sha256(artifact(refinement_dir, page.raw_path)) != page.raw_sha256
        ):
            raise ValueError(
                f"Refinement response hash mismatch on page {page.page_number}"
            )
        reviews[page.page_number] = page

    chunks = list(read_evidence(refinement_dir / "chunks.jsonl"))
    if any(
        (chunk.document_id, chunk.run_id) != key
        or chunk.page_number not in manifest.pages
        for chunk in chunks
    ):
        raise ValueError("Chunk evidence belongs to a different extraction run")

    queue = {}
    if (run / STATE_FILE).is_file():
        review = load_review(run)
        if (review.document_id, review.run_id) != key:
            raise ValueError("Review belongs to a different extraction run")
        queue = dict(Counter(page.status for page in review.pages))
    summary = {
        "document_id": key[0],
        "run_id": key[1],
        "source_filename": manifest.source.original_filename,
        "physical_pages": manifest.source.page_count,
        "selected_pages": len(manifest.pages),
        "parse": dict(Counter(page.status for page in manifest.pages.values())),
        "cached_regions": sum(page.cached_regions for page in manifest.pages.values()),
        "audit_findings": dict(Counter(item.code for item in audit.findings)),
        "audit_severity": dict(Counter(item.severity for item in audit.findings)),
        "embedded_text_pages": sum(
            item.outcome != "no_embedded_text" for item in audit.native_comparisons
        ),
        "omni_attempted_pages": len(reviews),
        "omni_pages_with_response": sum(
            page.raw_path is not None for page in reviews.values()
        ),
        "omni_valid_pages": sum(page.error is None for page in reviews.values()),
        "omni_remaining_errors": [
            {"page": number, "error": page.error, "scope": page.scope}
            for number, page in sorted(reviews.items())
            if page.error
        ],
        "omni_edit_decisions": dict(
            Counter(edit.status for page in reviews.values() for edit in page.edits)
        ),
        "missing_text_candidates": sum(len(page.missing) for page in reviews.values()),
        "coverage_crop_attempts": sum(
            len(page.coverage_recovery) for page in reviews.values()
        ),
        "coverage_crop_candidates": sum(
            int(item.get("candidate_count", 0))
            for page in reviews.values()
            for item in page.coverage_recovery
        ),
        "review_status": queue,
        "rag_chunks": len(chunks),
        "rag_status": dict(Counter(chunk.review_status for chunk in chunks)),
    }
    if (run / "scan-coverage.json").is_file():
        scan = ScanAudit.model_validate_json(artifact(run, "scan-coverage.json"))
        if (scan.document_id, scan.run_id) != key:
            raise ValueError("Scan coverage belongs to a different extraction run")
        selected = [page for page in scan.pages if page.state in {"review", "compared"}]
        summary["scan_reference"] = {
            "engine": scan.engine,
            "languages": scan.languages,
            "min_word_confidence": scan.min_word_confidence,
            "states": dict(Counter(page.state for page in scan.pages)),
            "reference_words": sum(page.reference_words for page in selected),
            "centers_in_text_boxes": sum(page.words_in_text_boxes for page in selected),
        }
    return summary


def write_comparison(path: Path, first: dict, second: dict) -> None:
    if first["document_id"] == second["document_id"]:
        raise ValueError("Choose two distinct source documents")
    rows = {}
    for model in ("embedding_1b", "embedding_8b"):
        if model not in first or model not in second:
            continue
        for mode, result in second[model].items():
            previous = first[model][mode]
            if previous["cutoff"] != result["cutoff"]:
                raise ValueError("Match retrieval cutoffs for the two documents")
            rows[f"{model}:{mode}"] = {
                "first": previous,
                "second": result,
                "delta": {
                    metric: result[metric] - previous[metric]
                    for metric in ("recall", "mrr", "ndcg")
                },
            }
    report = {
        "version": "1.0",
        "first": first,
        "second": second,
        "comparison": rows,
        "interpretation": "Different document/query sets; observed differences are not a paired model test.",
    }
    atomic_write(
        path, (json.dumps(report, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    )
