import json
import os
import re
import sqlite3
from collections import Counter
from contextlib import nullcontext
from pathlib import Path
from typing import Annotated, Literal

import pymupdf
import typer

from pdf2rag.audit import AuditReport, audit_run
from pdf2rag.benchmark import summarize, write_comparison
from pdf2rag.chunks import export_chunks
from pdf2rag.claims import Claim, check_claims, evidence_by_id
from pdf2rag.config import Settings
from pdf2rag.dataset import (
    audit_questions,
    export_training,
    read_questions,
    record_question_review,
    validated_questions,
)
from pdf2rag.evidence import read_evidence, reviewed_evaluation_evidence, write_evidence
from pdf2rag.exporters import export_document
from pdf2rag.google_settings import write_google_client
from pdf2rag.ingestion import open_pdf, page_numbers, render, sha256
from pdf2rag.models import Manifest
from pdf2rag.normalization import normalize_run
from pdf2rag.providers.completions import generate_draft
from pdf2rag.providers.nvidia_parse import NvidiaParseClient, ParseError, api_key
from pdf2rag.providers.nvidia_retrieval import NvidiaRetrieval
from pdf2rag.providers.ollama_embedding import OllamaEmbedding
from pdf2rag.refinement import (
    Refinement,
    recover_audit_regions,
    refine_run,
    reread_audit_regions,
)
from pdf2rag.retrieval import index_evidence, retrieve
from pdf2rag.retrieval_eval import compare_modes, evaluate, read_judgments
from pdf2rag.review import STATE_FILE, initialize_review, load_review, review_stats
from pdf2rag.runner import run_parse
from pdf2rag.scan_audit import ScanAudit, audit_scans
from pdf2rag.storage import atomic_write
from pdf2rag.verified_export import export_verified_document

app = typer.Typer(no_args_is_help=True, pretty_exceptions_show_locals=False)
DEFAULT_OUTPUT = Path("data/output")
OutputOption = Annotated[Path, typer.Option("--output", help="Local output directory.")]
PdfArgument = Annotated[
    Path, typer.Argument(exists=True, dir_okay=False, readable=True)
]


@app.command()
def inspect(pdf: PdfArgument) -> None:
    """Read PDF metadata locally."""
    try:
        data = pdf.read_bytes()
        with open_pdf(data) as document:
            report = {
                "original_filename": pdf.name,
                "sha256": sha256(data),
                "file_size": len(data),
                "page_count": document.page_count,
                "pdf_metadata": document.metadata,
                "pages": [
                    {
                        "page_number": page.number + 1,
                        "width_pt": page.rect.width,
                        "height_pt": page.rect.height,
                        "rotation": page.rotation,
                    }
                    for page in document
                ],
            }
        typer.echo(json.dumps(report, ensure_ascii=False, indent=2))
    except (ValueError, OSError) as error:
        fail(error)


@app.command()
def parse(
    pdf: PdfArgument,
    pages: Annotated[
        str | None, typer.Option(help="Physical page numbers, e.g. 1,3-5 or all.")
    ] = None,
    dpi: Annotated[int, typer.Option(min=1)] = 150,
    max_output_tokens: Annotated[int | None, typer.Option(min=1, max=9000)] = None,
    timeout: Annotated[
        float, typer.Option(help="Read and write timeout in seconds.")
    ] = 120,
    output: OutputOption = DEFAULT_OUTPUT,
    resume: Annotated[
        bool, typer.Option(help="Reuse matching validated raw checkpoints.")
    ] = False,
    retries: Annotated[int, typer.Option(min=0, max=5)] = 2,
) -> None:
    """Send selected rendered page images to the configured NVIDIA Parse endpoint."""
    try:
        settings = Settings.from_environment(
            dpi=dpi,
            max_output_tokens=max_output_tokens,
            timeout_seconds=timeout,
        )
        with NvidiaParseClient(settings, api_key()) as client:
            typer.echo(
                "Selected page images will be sent to NVIDIA Parse. Check your rights "
                "and remove personal identifiers before processing sensitive documents.",
                err=True,
            )
            run, manifest = run_parse(
                pdf,
                output,
                pages if pages is not None else ("all" if resume else "1"),
                settings,
                client,
                resume=resume,
                retries=retries,
            )
        counts = Counter(record.status for record in manifest.pages.values())
        typer.echo(f"{run / 'manifest.json'}\n{dict(counts)}")
        if set(counts) - {"EXPORTED"}:
            for number, record in manifest.pages.items():
                if record.status != "EXPORTED":
                    details = ", ".join(record.warnings) or record.error or ""
                    typer.echo(
                        f"Page {number} {record.status} {details}".rstrip(), err=True
                    )
            raise typer.Exit(1)
    except (OSError, ValueError) as error:
        fail(error)


def load_run(
    document_id: str, output: Path, run_id: str | None
) -> tuple[Path, Manifest]:
    if not re.fullmatch(r"[a-f0-9]{64}", document_id):
        raise ValueError("Expected a 64-character document SHA-256")
    root = output / document_id
    if run_id is None:
        latest = max(root.glob("*/manifest.json"), default=None)
        if latest is None:
            raise ValueError("No run found for this document")
        run = latest.parent
    else:
        if not re.fullmatch(r"\d{8}T\d{12}Z-[a-f0-9]{32}", run_id):
            raise ValueError("Invalid run ID")
        run = root / run_id
    manifest = Manifest.model_validate_json((run / "manifest.json").read_bytes())
    return run, manifest


@app.command()
def status(
    document_id: str,
    output: OutputOption = DEFAULT_OUTPUT,
    run_id: Annotated[str | None, typer.Option()] = None,
) -> None:
    """Show the latest local manifest or a selected historical run."""
    try:
        _, manifest = load_run(document_id, output, run_id)
        typer.echo(manifest.model_dump_json(indent=2))
    except (OSError, ValueError) as error:
        fail(error)


@app.command()
def export(
    document_id: str,
    output: OutputOption = DEFAULT_OUTPUT,
    run_id: Annotated[str | None, typer.Option()] = None,
    formats: Annotated[str, typer.Option("--format")] = "markdown,json",
) -> None:
    """Regenerate exports from saved parsed pages without an API call."""
    try:
        selected = frozenset(part.strip() for part in formats.split(","))
        if selected - {"markdown", "json"}:
            raise ValueError("Choose markdown, json or markdown,json")
        run, manifest = load_run(document_id, output, run_id)
        unfinished = {"RENDERED", "REQUESTING", "API_COMPLETED", "PENDING"}
        if any(record.status in unfinished for record in manifest.pages.values()):
            raise ValueError(
                "Run has unfinished pages. Existing artifacts remain available."
            )
        export_document(run, manifest, selected)
        typer.echo(str(run))
    except (OSError, ValueError) as error:
        fail(error)


@app.command()
def audit(
    document_id: str,
    output: OutputOption = DEFAULT_OUTPUT,
    run_id: Annotated[str | None, typer.Option()] = None,
    pdf: Annotated[
        Path | None, typer.Option(help="Original PDF for embedded text comparison.")
    ] = None,
) -> None:
    """Check artifacts and extraction quality without calling NVIDIA."""
    try:
        run, manifest = load_run(document_id, output, run_id)
        report = audit_run(run, manifest, pdf)
        typer.echo(run / "extraction_report.json")
        if any(finding.severity in {"review", "error"} for finding in report.findings):
            raise typer.Exit(1)
    except (OSError, ValueError) as error:
        fail(error)


@app.command()
def scan_audit(
    document_id: str,
    output: OutputOption = DEFAULT_OUTPUT,
    run_id: Annotated[str | None, typer.Option()] = None,
    languages: Annotated[str, typer.Option()] = "tur+eng",
    workers: Annotated[int, typer.Option(min=1, max=8)] = 2,
) -> None:
    """Check image-only text coverage using independent local OCR."""
    try:
        if not re.fullmatch(r"[a-zA-Z_]+(?:\+[a-zA-Z_]+)*", languages):
            raise ValueError("Invalid Tesseract language list")
        run, manifest = load_run(document_id, output, run_id)
        typer.echo(audit_scans(run, manifest, languages, workers))
    except (OSError, ValueError, KeyError) as error:
        fail(error)


@app.command()
def normalize(
    document_id: str,
    output: OutputOption = DEFAULT_OUTPUT,
    run_id: Annotated[str | None, typer.Option()] = None,
) -> None:
    """Build the source-linked semantic JSON without calling NVIDIA."""
    try:
        run, manifest = load_run(document_id, output, run_id)
        typer.echo(normalize_run(run, manifest))
    except (OSError, ValueError) as error:
        fail(error)


@app.command()
def refine(
    document_id: str,
    pages: Annotated[str, typer.Option(help="Original physical page numbers.")] = "1",
    output: OutputOption = DEFAULT_OUTPUT,
    run_id: Annotated[str | None, typer.Option()] = None,
    resume_id: Annotated[str | None, typer.Option("--resume-refinement")] = None,
    workers: Annotated[
        int, typer.Option(min=1, max=4, help="Concurrent Omni page requests.")
    ] = 1,
    recover_chart_neighbor: Annotated[
        bool, typer.Option(help="Try one extra crop near a chart.")
    ] = False,
) -> None:
    """Send selected extracted pages to NVIDIA Omni and export source-linked chunks."""
    try:
        run, manifest = load_run(document_id, output, run_id)
        selected = page_numbers(pages, manifest.source.page_count)
        if any(
            number not in manifest.pages
            or manifest.pages[number].status
            not in {
                "EXPORTED",
                "NEEDS_REVIEW",
            }
            for number in selected
        ):
            raise ValueError("Select pages that already have parsed output in this run")
        typer.echo(
            "Selected page images and OCR text will be sent to NVIDIA Omni.", err=True
        )
        target, review = refine_run(
            run,
            manifest,
            selected,
            api_key(),
            recover_chart_neighbor=recover_chart_neighbor,
            resume_id=resume_id,
            workers=workers,
            retry_format_errors=True,
        )
        typer.echo(target / "corrections.json")
        typer.echo(export_chunks(run, manifest, target, review))
        for path in export_verified_document(
            run, manifest, review, output=target, refinement_dir=target
        ):
            typer.echo(path)
        errors = [
            (page.page_number, page.error or (page.recovery or {}).get("error"))
            for page in review.pages
        ]
        for number, error in errors:
            if error:
                typer.echo(f"Page {number}: {error}", err=True)
        if any(error for _, error in errors):
            raise typer.Exit(1)
    except (OSError, ValueError) as error:
        fail(error)


@app.command()
def recover(
    document_id: str,
    refinement_id: str,
    pages: Annotated[str, typer.Option()],
    output: OutputOption = DEFAULT_OUTPUT,
    run_id: Annotated[str | None, typer.Option()] = None,
    regions_per_page: Annotated[int, typer.Option(min=1, max=5)] = 2,
    reuse_only: Annotated[
        bool, typer.Option(help="Read archived region responses without an API call.")
    ] = False,
    scan_coverage: Annotated[
        bool, typer.Option(help="Use locally detected scan regions.")
    ] = False,
) -> None:
    """Reread audit-flagged source regions and keep candidate text for review."""
    try:
        if not re.fullmatch(r"[a-f0-9]{32}", refinement_id):
            raise ValueError("Invalid refinement ID")
        run, manifest = load_run(document_id, output, run_id)
        selected = page_numbers(pages, manifest.source.page_count)
        target = run / "refinement" / refinement_id
        review = Refinement.model_validate_json(
            (target / "corrections.json").read_bytes()
        )
        if reuse_only:
            count = reread_audit_regions(run, target, manifest, review, selected)
            typer.echo(f"Recovered {count} candidates from archived responses")
        else:
            report = AuditReport.model_validate_json(
                (run / "extraction_report.json").read_bytes()
            )
            regions = None
            if scan_coverage:
                scan = ScanAudit.model_validate_json(
                    (run / "scan-coverage.json").read_bytes()
                )
                if (scan.document_id, scan.run_id) != (document_id, manifest.run_id):
                    raise ValueError(
                        "Scan coverage belongs to a different extraction run"
                    )
                regions = {
                    page.page_number: page.suspect_regions
                    for page in scan.pages
                    if page.state == "review"
                }
            typer.echo(
                "Selected audit image regions will be sent to NVIDIA Parse.", err=True
            )
            recover_audit_regions(
                run,
                target,
                manifest,
                review,
                report,
                selected,
                api_key(),
                regions_per_page,
                scan_regions=regions,
            )
        typer.echo(target / "corrections.json")
        typer.echo(export_chunks(run, manifest, target, review))
    except (OSError, ValueError) as error:
        fail(error)


@app.command()
def chunks(
    document_id: str,
    output: OutputOption = DEFAULT_OUTPUT,
    run_id: Annotated[str | None, typer.Option()] = None,
) -> None:
    """Export baseline source-linked RAG JSONL locally."""
    try:
        run, manifest = load_run(document_id, output, run_id)
        typer.echo(export_chunks(run, manifest, run))
    except (OSError, ValueError) as error:
        fail(error)


@app.command()
def benchmark(
    run: Path,
    refinement: Path,
    destination: Path,
    first: Annotated[
        Path | None, typer.Option(help="Summary JSON of an earlier source document.")
    ] = None,
    metrics_1b: Annotated[Path | None, typer.Option()] = None,
    metrics_8b: Annotated[Path | None, typer.Option()] = None,
) -> None:
    """Verify local benchmark artifacts and optionally compare two documents."""
    try:
        summary = summarize(run, refinement)
        for name, path in (("embedding_1b", metrics_1b), ("embedding_8b", metrics_8b)):
            if path is not None:
                summary[name] = json.loads(path.read_text(encoding="utf-8-sig"))
        if first is None:
            atomic_write(
                destination,
                (json.dumps(summary, ensure_ascii=False, indent=2) + "\n").encode(
                    "utf-8"
                ),
            )
        else:
            write_comparison(
                destination, json.loads(first.read_text(encoding="utf-8-sig")), summary
            )
        typer.echo(destination)
    except (OSError, ValueError, KeyError, TypeError) as error:
        fail(error)


@app.command()
def rag_index(
    source: Path,
    database: Path,
    include_unverified: Annotated[bool, typer.Option()] = False,
    embeddings: Annotated[
        bool, typer.Option(help="Embed eligible chunk text with the selected provider.")
    ] = False,
    evaluation_corpus: Annotated[
        bool, typer.Option(help="Include candidates in a separate evaluation index.")
    ] = False,
    embedding_model: Annotated[
        str, typer.Option(help="1b, 8b, or local bge-m3.")
    ] = "1b",
) -> None:
    """Index source-linked JSONL in SQLite."""
    try:
        if embeddings:
            with search_provider("dense", False, embedding_model) as provider:
                count = index_evidence(
                    database,
                    read_evidence(source),
                    include_unverified=include_unverified,
                    provider=provider,
                    evaluation_corpus=evaluation_corpus,
                )
        else:
            count = index_evidence(
                database,
                read_evidence(source),
                include_unverified=include_unverified,
                evaluation_corpus=evaluation_corpus,
            )
        typer.echo(count)
    except (OSError, ValueError, sqlite3.Error) as error:
        fail(error)


@app.command()
def rag_search(
    database: Path,
    query: str,
    mode: Annotated[str, typer.Option()] = "lexical",
    limit: Annotated[int, typer.Option(min=1, max=100)] = 10,
    rerank: Annotated[
        bool, typer.Option(help="Send candidate text and the query to NVIDIA Rerank.")
    ] = False,
    embedding_model: Annotated[
        str, typer.Option(help="Match the indexed model, 1b, 8b, or bge-m3.")
    ] = "1b",
    evidence_output: Annotated[Path | None, typer.Option()] = None,
) -> None:
    """Retrieve scored, source-linked evidence from SQLite."""
    try:
        with search_provider(mode, rerank, embedding_model) as provider:
            hits = retrieve(
                database, query, limit, mode=mode, rerank=rerank, provider=provider
            )
        if evidence_output is not None:
            if evidence_output.exists():
                raise ValueError("Choose a new evidence output file")
            write_evidence(evidence_output, (hit.chunk for hit in hits))
        typer.echo(
            json.dumps(
                [hit.model_dump(mode="json") for hit in hits], ensure_ascii=False
            )
        )
    except (OSError, ValueError, sqlite3.Error) as error:
        fail(error)


@app.command()
def rag_eval(
    database: Path,
    judgments: Path,
    mode: Annotated[str, typer.Option()] = "lexical",
    limit: Annotated[int, typer.Option(min=1, max=100)] = 10,
    rerank: Annotated[bool, typer.Option()] = False,
    compare: Annotated[
        bool, typer.Option(help="Compare BM25, dense and hybrid on one index.")
    ] = False,
    embedding_model: Annotated[
        str, typer.Option(help="Match the indexed model, 1b, 8b, or bge-m3.")
    ] = "1b",
) -> None:
    """Measure Recall, MRR and nDCG against labeled chunk IDs or PDF pages."""
    try:
        cases = list(read_judgments(judgments))
        if compare:
            if rerank:
                raise ValueError(
                    "Compare evaluates the three retrieval modes before reranking"
                )
            with search_provider("hybrid", False, embedding_model) as provider:
                typer.echo(json.dumps(compare_modes(database, cases, limit, provider)))
            return
        candidates = (
            min(100, limit * 5) if any(case.relevant_pages for case in cases) else limit
        )
        with search_provider(mode, rerank, embedding_model) as provider:
            metrics = evaluate(
                cases,
                lambda query: retrieve(
                    database,
                    query,
                    candidates,
                    mode=mode,
                    rerank=rerank,
                    provider=provider,
                ),
                limit,
            )
        typer.echo(json.dumps(metrics))
    except (OSError, ValueError, sqlite3.Error) as error:
        fail(error)


def search_provider(mode: str, rerank: bool, embedding_model: str):
    if mode not in {"lexical", "dense", "hybrid"}:
        raise ValueError("Choose lexical, dense or hybrid")
    if mode != "lexical" or rerank:
        if embedding_model == "bge-m3":
            if rerank:
                raise ValueError("Reranking requires the NVIDIA retrieval provider")
            return OllamaEmbedding()
        typer.echo("Embedding or reranking inputs will be sent to NVIDIA.", err=True)
        return NvidiaRetrieval(api_key(), embedding_variant=embedding_model)
    return nullcontext()


@app.command()
def judgment_check(judgments: Path, pdfs: list[Path]) -> None:
    """Validate page labels against the hashes and physical page counts of source PDFs."""
    try:
        sources = {}
        for pdf in pdfs:
            data = pdf.read_bytes()
            with open_pdf(data) as document:
                sources[sha256(data)] = document.page_count
        seen = set()
        for number, case in enumerate(read_judgments(judgments), 1):
            if not case.relevant_pages or case.document_id not in sources:
                raise ValueError(
                    f"Judgment {number} does not reference a supplied source PDF"
                )
            if max(case.relevant_pages) > sources[case.document_id]:
                raise ValueError(
                    f"Judgment {number} refers to a page outside its source PDF"
                )
            key = (case.document_id, " ".join(case.query.casefold().split()))
            if key in seen:
                raise ValueError(
                    f"Duplicate query for the same PDF on judgment {number}"
                )
            seen.add(key)
        if not seen:
            raise ValueError("No judgments to validate")
        typer.echo(
            json.dumps({"queries": len(seen), "supplied_documents": len(sources)})
        )
    except (OSError, ValueError) as error:
        fail(error)


@app.command()
def claim_check(
    claims: Path,
    evidence: Path,
    verified_only: Annotated[bool, typer.Option()] = False,
) -> None:
    """Check literal claim citations against canonical JSONL evidence."""
    try:
        values = json.loads(claims.read_bytes())
        if not isinstance(values, list) or not values:
            raise ValueError("Supply a non-empty JSON array of claims")
        checks = check_claims(
            (Claim.model_validate(value) for value in values),
            evidence_by_id(read_evidence(evidence)),
            verified_only=verified_only,
        )
        typer.echo(
            json.dumps(
                {
                    "scope": "literal_source_match",
                    "citations": [check.model_dump(mode="json") for check in checks],
                }
            )
        )
        if any(check.status != "matched" for check in checks):
            raise typer.Exit(1)
    except (OSError, ValueError) as error:
        fail(error)


@app.command()
def question_audit(questions: Path, evidence: Path, report: Path) -> None:
    """Write per-citation page and evidence status for pending or reviewed records."""
    try:
        if report.exists():
            raise ValueError("Choose a new question audit report path")
        audit = audit_questions(
            read_questions(questions), evidence_by_id(read_evidence(evidence))
        )
        atomic_write(
            report,
            (json.dumps(audit, ensure_ascii=False, indent=2) + "\n").encode("utf-8"),
        )
        typer.echo(report)
    except (OSError, ValueError) as error:
        fail(error)


@app.command()
def question_review(
    questions: Path,
    evidence: Path,
    destination: Path,
    record_id: str,
    reviewer: Annotated[str, typer.Option()],
    decision: Annotated[Literal["approved", "rejected"], typer.Option()],
) -> None:
    """Record a human review decision in a new question JSONL snapshot."""
    try:
        if destination.exists():
            raise ValueError("Choose a new question snapshot path")
        updated = record_question_review(
            list(read_questions(questions)),
            record_id,
            reviewer,
            decision,
            evidence_by_id(read_evidence(evidence)) if decision == "approved" else {},
        )
        atomic_write(
            destination,
            ("\n".join(record.model_dump_json() for record in updated) + "\n").encode(
                "utf-8"
            ),
        )
        typer.echo(destination)
    except (OSError, ValueError) as error:
        fail(error)


@app.command()
def training_export(
    questions: Path,
    evidence: Path,
    destination: Path,
    seed: Annotated[str, typer.Option()] = "pdf2rag-v1",
) -> None:
    """Export approved question records with source-isolated train, validation and test sets."""
    try:
        records = validated_questions(
            read_questions(questions), evidence_by_id(read_evidence(evidence))
        )
        typer.echo(json.dumps(export_training(destination, records, seed)))
    except (OSError, ValueError) as error:
        fail(error)


@app.command()
def rag_answer(
    evidence: Path,
    question: str,
    provider: Annotated[str, typer.Option()],
    model: Annotated[str, typer.Option()],
    endpoint: Annotated[str | None, typer.Option()] = None,
) -> None:
    """Generate an optional draft from an explicitly selected evidence package."""
    try:
        chunks = evidence_by_id(read_evidence(evidence))
        if (
            len(chunks) > 30
            or sum(len(chunk.text) for chunk in chunks.values()) > 30_000
        ):
            raise ValueError(
                "Supply a focused evidence package of at most 30 chunks and 30,000 text characters"
            )
        key = None
        if provider == "nvidia":
            key = api_key()
        elif provider == "openai":
            key = os.environ.get(
                "PDF2RAG_COMPLETIONS_KEY" if endpoint else "OPENAI_API_KEY"
            )
        typer.echo(
            f"The evidence package will be sent to the selected {provider} provider.",
            err=True,
        )
        draft = generate_draft(
            provider, model, question, list(chunks.values()), key=key, endpoint=endpoint
        )
        checks = check_claims(draft.claims, chunks)
        typer.echo(
            json.dumps(
                {
                    "status": "draft",
                    **draft.model_dump(mode="json"),
                    "citations": [check.model_dump(mode="json") for check in checks],
                },
                ensure_ascii=False,
            )
        )
        if any(check.status != "matched" for check in checks):
            raise typer.Exit(1)
    except (OSError, ValueError) as error:
        fail(error)


@app.command()
def rag_export(
    source: Path,
    destination: Path,
    adapter: Annotated[str, typer.Option()] = "canonical",
) -> None:
    """Convert canonical JSONL to a framework adapter shape."""
    try:
        write_evidence(destination, read_evidence(source), adapter)
        typer.echo(destination)
    except (OSError, ValueError) as error:
        fail(error)


@app.command()
def review_eval_export(run: Path, baseline: Path, destination: Path) -> None:
    """Replace verified pages in an evaluation copy of the original evidence."""
    try:
        if destination.resolve() in {baseline.resolve(), (run / STATE_FILE).resolve()}:
            raise ValueError("Choose a separate evaluation destination")
        document = load_review(run)
        write_evidence(
            destination, reviewed_evaluation_evidence(document, read_evidence(baseline))
        )
        typer.echo(destination)
    except (OSError, ValueError) as error:
        fail(error)


@app.command()
def review_summary(run: Path) -> None:
    """Summarize saved review activity without exporting approved text."""
    try:
        typer.echo(json.dumps(review_stats(load_review(run))))
    except (OSError, ValueError) as error:
        fail(error)


@app.command()
def review_init(
    document_id: str,
    output: OutputOption = DEFAULT_OUTPUT,
    run_id: Annotated[str | None, typer.Option()] = None,
    refresh: Annotated[
        bool,
        typer.Option(
            help="Refresh issue candidates while preserving edited text and approvals."
        ),
    ] = False,
) -> None:
    """Make an existing extraction available in the web review tab."""
    try:
        run, manifest = load_run(document_id, output, run_id)
        if (run / STATE_FILE).exists() and not refresh:
            typer.echo(run / STATE_FILE)
            return
        audit_path = run / "extraction_report.json"
        report = (
            AuditReport.model_validate_json(audit_path.read_bytes())
            if audit_path.is_file()
            else audit_run(run, manifest)
        )
        candidates = sorted(
            (run / "refinement").glob("*/corrections.json"),
            key=lambda path: path.stat().st_mtime_ns,
            reverse=True,
        )
        refinement = None
        for candidate in candidates:
            current = Refinement.model_validate_json(candidate.read_bytes())
            if (
                current.document_id == document_id
                and current.run_id == manifest.run_id
                and any(not page.error for page in current.pages)
            ):
                refinement = current
                break
        initialize_review(run, manifest, report, refinement, refresh=refresh)
        typer.echo(run / STATE_FILE)
    except (OSError, ValueError) as error:
        fail(error)


@app.command()
def doctor(
    live: Annotated[
        bool, typer.Option(help="Send one synthetic page to NVIDIA.")
    ] = False,
):
    """Validate local configuration and optionally test live connectivity."""
    try:
        settings = Settings.from_environment()
        credential = api_key()
        if live:
            with pymupdf.open() as document:
                page = document.new_page(width=400, height=160)
                page.insert_text((20, 60), "pdf2RAG connection test", fontsize=18)
                image = render(page, settings.dpi)
            with NvidiaParseClient(settings, credential) as client:
                result = client.request_page(image.png).prediction()
            if result.finish_reason != "stop" or not result.content.strip():
                raise ValueError(
                    "Live connectivity returned incomplete or empty extraction"
                )
        typer.echo(
            "Live connectivity verified." if live else "Local configuration valid."
        )
    except (ValueError, ParseError) as error:
        fail(error)


@app.command()
def google_oauth_config(client_id: str, output: OutputOption = DEFAULT_OUTPUT) -> None:
    """Store the public Google OAuth web client ID for this local app."""
    try:
        write_google_client(output, client_id)
        typer.echo("Local Google OAuth client ID configured.")
    except (OSError, ValueError) as error:
        fail(error)


@app.command()
def serve(
    output: OutputOption = DEFAULT_OUTPUT,
    port: Annotated[int, typer.Option(min=1, max=65535)] = 8765,
    review_root: Annotated[
        list[Path] | None,
        typer.Option(help="Include an additional local review output directory."),
    ] = None,
) -> None:
    """Run the PDF upload website on this computer."""
    try:
        import uvicorn

        from pdf2rag.web import create_app
    except ImportError:
        fail(ValueError('Install the web extra with pip install ".[web]"'))
        return
    uvicorn.run(
        create_app(output, review_roots=tuple(review_root or ())),
        host="127.0.0.1",
        port=port,
        access_log=False,
    )


def fail(error: Exception) -> None:
    if isinstance(error, OSError):
        typer.echo(
            "File operation failed. Check input and output paths and permissions.",
            err=True,
        )
    else:
        typer.echo(str(error), err=True)
    raise typer.Exit(1)
