"""Human-approved question records and source-isolated training exports."""

import json
import unicodedata
from collections.abc import Iterable, Iterator
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, model_validator

from pdf2rag.claims import Claim, check_claims
from pdf2rag.evidence import EvidenceChunk
from pdf2rag.ingestion import sha256
from pdf2rag.storage import atomic_write


class ReviewedQuestion(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    record_id: str = Field(min_length=1)
    question: str = Field(min_length=1)
    claims: list[Claim] = Field(min_length=1)
    decision: Literal["approved", "rejected", "pending"]
    reviewer: str | None = Field(default=None, min_length=1)
    reviewed_at: AwareDatetime | None = None
    source_group: str | None = Field(default=None, min_length=1)

    @model_validator(mode="after")
    def review_metadata(self) -> "ReviewedQuestion":
        if self.decision != "pending" and (
            self.reviewer is None or self.reviewed_at is None
        ):
            raise ValueError("A review decision requires a reviewer and timestamp")
        return self


def read_questions(path: Path) -> Iterator[ReviewedQuestion]:
    with path.open(encoding="utf-8") as source:
        for number, line in enumerate(source, 1):
            if line.strip():
                try:
                    yield ReviewedQuestion.model_validate_json(line)
                except ValueError:
                    raise ValueError(
                        f"Invalid reviewed question on line {number}"
                    ) from None


def question_key(question: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", question).casefold().split())


def audit_questions(
    records: Iterable[ReviewedQuestion], evidence: dict[str, EvidenceChunk]
) -> dict:
    results = []
    seen = set()
    for record in records:
        if record.record_id in seen:
            raise ValueError("Duplicate question record ID")
        seen.add(record.record_id)
        checks = check_claims(record.claims, evidence, verified_only=True)
        citations = [
            citation for claim in record.claims for citation in claim.citations
        ]
        results.append(
            {
                "record": record.model_dump(mode="json"),
                "citations": [
                    {**check.model_dump(mode="json"), "quote": citation.quote}
                    for check, citation in zip(checks, citations, strict=True)
                ],
            }
        )
    if not results:
        raise ValueError("No question records to audit")
    return {"scope": "literal_source_match", "records": results}


def record_question_review(
    records: list[ReviewedQuestion],
    record_id: str,
    reviewer: str,
    decision: Literal["approved", "rejected"],
    evidence: dict[str, EvidenceChunk],
) -> list[ReviewedQuestion]:
    matches = [
        index for index, record in enumerate(records) if record.record_id == record_id
    ]
    if len(matches) != 1 or records[matches[0]].decision != "pending":
        raise ValueError("Select a unique pending question record")
    index = matches[0]
    decided = ReviewedQuestion.model_validate(
        {
            **records[index].model_dump(),
            "reviewer": reviewer,
            "reviewed_at": datetime.now(UTC),
            "decision": decision,
        }
    )
    if decision == "approved":
        validated_questions([decided], evidence)
    return [*records[:index], decided, *records[index + 1 :]]


def validated_questions(
    records: Iterable[ReviewedQuestion], evidence: dict[str, EvidenceChunk]
) -> list[tuple[ReviewedQuestion, set[str]]]:
    identifiers = set()
    rows = []
    for record in records:
        if record.record_id in identifiers:
            raise ValueError("Duplicate question record ID")
        identifiers.add(record.record_id)
        if record.decision != "approved":
            continue
        checks = check_claims(record.claims, evidence, verified_only=True)
        if any(check.status != "matched" for check in checks):
            raise ValueError(
                "An approved question cites missing or unverified evidence"
            )
        rows.append(
            (record, {evidence[check.chunk_id].document_id for check in checks})
        )
    if not rows:
        raise ValueError("No approved questions")
    return rows


def split_questions(rows: list[tuple[ReviewedQuestion, set[str]]], seed: str) -> dict:
    parents = list(range(len(rows)))

    def root(index: int) -> int:
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    owner = {}
    for index, (record, documents) in enumerate(rows):
        keys = [("document", document) for document in sorted(documents)]
        keys.append(("question", question_key(record.question)))
        if record.source_group is not None:
            keys.append(("family", record.source_group))
        for key in keys:
            parents[root(index)] = root(owner.setdefault(key, index))

    groups = {}
    for index, row in enumerate(rows):
        groups.setdefault(root(index), []).append(row)
    if len(groups) < 3:
        raise ValueError(
            "Three independent source groups are required for three splits"
        )
    ordered = sorted(
        (sorted(group, key=lambda row: row[0].record_id) for group in groups.values()),
        key=lambda group: sha256(
            json.dumps([seed, sorted(r.record_id for r, _ in group)]).encode()
        ),
    )
    holdout = max(1, len(ordered) // 10)
    return {
        "train": [row for group in ordered[2 * holdout :] for row in group],
        "validation": [row for group in ordered[:holdout] for row in group],
        "test": [row for group in ordered[holdout : 2 * holdout] for row in group],
    }


def export_training(
    destination: Path, records: list[tuple[ReviewedQuestion, set[str]]], seed: str
) -> dict:
    splits = split_questions(records, seed)
    if destination.exists():
        raise ValueError("Choose a new training export directory")
    destination.parent.mkdir(parents=True, exist_ok=True)
    manifest = {"version": "1.0", "seed": seed, "splits": {}}
    with TemporaryDirectory(dir=destination.parent, prefix=".training-") as directory:
        stage = Path(directory) / "snapshot"
        stage.mkdir()
        for split, rows in splits.items():
            lines = []
            provenance = []
            for record, documents in rows:
                answer = "\n".join(claim.text for claim in record.claims)
                lines.append(
                    json.dumps(
                        {
                            "messages": [
                                {"role": "user", "content": record.question},
                                {"role": "assistant", "content": answer},
                            ]
                        },
                        ensure_ascii=False,
                    )
                )
                provenance.append(
                    {
                        "record_id": record.record_id,
                        "documents": sorted(documents),
                        "source_group": record.source_group,
                        "reviewer": record.reviewer,
                        "reviewed_at": record.reviewed_at.isoformat(),
                        "chunk_ids": sorted(
                            {
                                c.chunk_id
                                for claim in record.claims
                                for c in claim.citations
                            }
                        ),
                    }
                )
            atomic_write(
                stage / f"{split}.jsonl", ("\n".join(lines) + "\n").encode("utf-8")
            )
            manifest["splits"][split] = provenance
        atomic_write(
            stage / "manifest.json",
            (json.dumps(manifest, indent=2) + "\n").encode("utf-8"),
        )
        stage.rename(destination)
    return {split: len(rows) for split, rows in splits.items()}
