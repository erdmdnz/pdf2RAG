"""Validate claim citations against the exact contents of an evidence snapshot."""

from collections.abc import Iterable
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from pdf2rag.evidence import EvidenceChunk


class Citation(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    chunk_id: str = Field(min_length=1)
    quote: str = Field(min_length=1)


class Claim(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    text: str = Field(min_length=1)
    citations: list[Citation] = Field(min_length=1)


class CitationCheck(BaseModel):
    claim_number: int
    chunk_id: str
    status: Literal["matched", "missing_chunk", "quote_not_found", "unverified_chunk"]
    document_id: str | None = None
    page_number: int | None = None


def evidence_by_id(chunks: Iterable[EvidenceChunk]) -> dict[str, EvidenceChunk]:
    evidence = {}
    snapshots = {}
    for chunk in chunks:
        snapshot = (chunk.run_id, chunk.revision)
        if snapshots.setdefault(chunk.document_id, snapshot) != snapshot:
            raise ValueError("Use a single evidence snapshot per document")
        if chunk.chunk_id in evidence:
            raise ValueError("Duplicate evidence chunk ID")
        evidence[chunk.chunk_id] = chunk
    return evidence


def check_claims(
    claims: Iterable[Claim],
    evidence: dict[str, EvidenceChunk],
    *,
    verified_only: bool = False,
) -> list[CitationCheck]:
    result = []
    for number, claim in enumerate(claims, 1):
        for citation in claim.citations:
            chunk = evidence.get(citation.chunk_id)
            if chunk is None:
                status = "missing_chunk"
            elif citation.quote not in chunk.text:
                status = "quote_not_found"
            elif verified_only and chunk.review_status != "verified":
                status = "unverified_chunk"
            else:
                status = "matched"
            result.append(
                CitationCheck(
                    claim_number=number,
                    chunk_id=citation.chunk_id,
                    status=status,
                    document_id=chunk.document_id if chunk else None,
                    page_number=chunk.page_number if chunk else None,
                )
            )
    return result
