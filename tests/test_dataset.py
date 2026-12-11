import json

import pytest
from typer.testing import CliRunner

from pdf2rag.claims import Citation, Claim, check_claims, evidence_by_id
from pdf2rag.cli import app
from pdf2rag.dataset import ReviewedQuestion, split_questions, validated_questions
from pdf2rag.evidence import EvidenceChunk, EvidenceSource, write_evidence
from pdf2rag.ingestion import sha256


def chunk(doc, status="verified"):
    return EvidenceChunk(
        chunk_id=doc,
        document_id=doc,
        run_id="run",
        page_number=1,
        section_path=[],
        text="Visible source",
        review_status=status,
        sources=[EvidenceSource(page_number=1)],
    )


def question(identifier, document, *, text=None, decision="approved"):
    return ReviewedQuestion(
        record_id=identifier,
        question=text or identifier,
        decision=decision,
        reviewer="fixture",
        reviewed_at="2026-01-01T00:00:00Z",
        claims=[
            Claim(
                text="Reviewed answer",
                citations=[Citation(chunk_id=document, quote="Visible source")],
            )
        ],
    )


def test_literal_claim_checks_require_approved_evidence():
    claims = [
        Claim(
            text="A",
            citations=[
                Citation(chunk_id="a", quote="Visible source"),
                Citation(chunk_id="b", quote="Visible source"),
                Citation(chunk_id="a", quote="Invented"),
                Citation(chunk_id="absent", quote="Absent"),
            ],
        )
    ]
    evidence = evidence_by_id([chunk("a"), chunk("b", "unverified")])
    checks = check_claims(claims, evidence, verified_only=True)
    assert [item.status for item in checks] == [
        "matched",
        "unverified_chunk",
        "quote_not_found",
        "missing_chunk",
    ]
    with pytest.raises(ValueError, match="missing or unverified"):
        validated_questions([question("q", "b")], evidence)


def test_training_cli_groups_related_records_and_skips_pending(tmp_path):
    records = [
        question("1", "a", text=" Same question "),
        question("2", "b", text="same   question"),
        question("3", "b"),
        question("4", "c"),
        question("5", "d"),
        question("6", "not-present", decision="pending"),
    ]
    chunks = [chunk(doc) for doc in "abcd"]
    evidence_path = tmp_path / "evidence.jsonl"
    write_evidence(evidence_path, iter(chunks))
    questions = tmp_path / "questions.jsonl"
    questions.write_text(
        "\n".join(r.model_dump_json() for r in records), encoding="utf-8"
    )
    destination = tmp_path / "splits"
    args = ["training-export", str(questions), str(evidence_path), str(destination)]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, result.output
    splits = json.loads((destination / "manifest.json").read_bytes())["splits"]
    ids = [{row["record_id"] for row in values} for values in splits.values()]
    assert {"1", "2", "3"} in ids
    assert set.union(*ids) == set("12345")
    assert CliRunner().invoke(app, args).exit_code == 1
    rows = validated_questions(records, evidence_by_id(chunks))
    assert split_questions(rows, "seed") == split_questions(
        list(reversed(rows)), "seed"
    )
    with pytest.raises(ValueError, match="Three independent"):
        split_questions(rows[:3], "seed")


def test_review_cli_records_human_approval_in_separate_snapshot(tmp_path):
    evidence = tmp_path / "evidence.jsonl"
    write_evidence(evidence, iter([chunk("source")]))
    pending = tmp_path / "pending.jsonl"
    item = question("record", "source", decision="pending").model_dump(
        exclude={"reviewer", "reviewed_at"}
    )
    pending.write_text(json.dumps(item), encoding="utf-8")
    output = tmp_path / "reviewed.jsonl"
    result = CliRunner().invoke(
        app,
        [
            "question-review",
            str(pending),
            str(evidence),
            str(output),
            "record",
            "--reviewer",
            "reviewer",
            "--decision",
            "approved",
        ],
    )
    assert result.exit_code == 0, result.output
    reviewed = ReviewedQuestion.model_validate_json(output.read_bytes())
    assert reviewed.decision == "approved" and reviewed.reviewer == "reviewer"
    assert reviewed.reviewed_at is not None
    assert pending.read_text(encoding="utf-8") == json.dumps(item)


def test_question_audit_lists_exact_but_unverified_citation(tmp_path):
    evidence = tmp_path / "evidence.jsonl"
    write_evidence(evidence, iter([chunk("source", "unverified")]))
    pending = tmp_path / "pending.jsonl"
    pending.write_text(
        question("q", "source", decision="pending").model_dump_json(), encoding="utf-8"
    )
    report = tmp_path / "audit.json"
    result = CliRunner().invoke(
        app, ["question-audit", str(pending), str(evidence), str(report)]
    )
    assert result.exit_code == 0, result.output
    entry = json.loads(report.read_bytes())["records"][0]
    assert entry["record"]["decision"] == "pending"
    assert entry["citations"][0] == {
        "claim_number": 1,
        "chunk_id": "source",
        "status": "unverified_chunk",
        "document_id": "source",
        "page_number": 1,
        "quote": "Visible source",
    }


def test_judgments_reference_actual_pdf_pages(pdf):
    labels = pdf.parent / "judgments.jsonl"
    row = {
        "query": "fixture",
        "document_id": sha256(pdf.read_bytes()),
        "relevant_pages": [2],
    }
    args = ["judgment-check", str(labels), str(pdf)]
    labels.write_text(json.dumps(row), encoding="utf-8")
    assert CliRunner().invoke(app, args).exit_code == 0
    labels.write_text(json.dumps({**row, "relevant_pages": [3]}), encoding="utf-8")
    assert "outside" in CliRunner().invoke(app, args).output
