"""Framework-independent retrieval evidence and export adapters."""

import json
import re
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from pdf2rag.ingestion import sha256
from pdf2rag.models import BoundingBox
from pdf2rag.storage import atomic_write

if TYPE_CHECKING:
    from pdf2rag.review import ReviewDocument

HEADING = re.compile(r"^ {0,3}(#{1,6})[ \t]+(.+)$")
FENCE = re.compile(r"^ {0,3}(\x60{3,}|~{3,})")


class EvidenceSource(BaseModel):
    model_config = ConfigDict(extra="allow")
    page_number: int = Field(ge=1)
    block_id: str | None = None
    image_paths: list[str] = Field(default_factory=list)
    bounding_box: BoundingBox | None = None


class EvidenceChunk(BaseModel):
    schema_version: Literal["1.0"] = "1.0"
    chunk_id: str = Field(min_length=1)
    document_id: str = Field(min_length=1)
    run_id: str = Field(min_length=1)
    page_number: int = Field(ge=1)
    section_path: list[str]
    text: str = Field(min_length=1)
    block_types: list[str] = Field(default_factory=list)
    review_status: Literal["verified", "unverified", "needs_review"]
    sources: list[EvidenceSource] = Field(min_length=1)
    revision: int | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def verify_citations(self) -> "EvidenceChunk":
        if any(source.page_number != self.page_number for source in self.sources):
            raise ValueError("Source page does not match chunk page")
        return self


def read_evidence(path: Path) -> Iterator[EvidenceChunk]:
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                yield EvidenceChunk.model_validate_json(line)
            except ValueError:
                raise ValueError(f"Invalid evidence row {number}") from None


def markdown_sections(text: str) -> Iterator[tuple[int | None, str]]:
    """Split at headings outside fenced blocks and HTML tables."""
    lines: list[str] = []
    fence = ""
    in_table = False
    for line in text.splitlines():
        marker = FENCE.match(line)
        if marker:
            if not fence:
                fence = marker[1]
            elif (
                marker[1].startswith(fence)
                and not line.strip()[len(marker[1]) :].strip()
            ):
                fence = ""
        heading = HEADING.match(line) if not (fence or in_table) else None
        if heading:
            if lines:
                yield None, "\n".join(lines).strip()
            yield len(heading[1]), heading[2].strip()
            lines = []
        else:
            lines.append(line)
            if not fence:
                if "<table" in line.casefold():
                    in_table = True
                if "</table>" in line.casefold():
                    in_table = False
    if lines:
        yield None, "\n".join(lines).strip()


def final_evidence(document: "ReviewDocument") -> Iterator[EvidenceChunk]:
    headings: list[tuple[int, str]] = []
    previous = 0
    for page in document.pages:
        if page.page_number != previous + 1:
            headings.clear()
        previous = page.page_number
        entries = list(markdown_sections(page.text))
        for index, (level, text) in enumerate(entries):
            if not text:
                continue
            if level:
                while headings and headings[-1][0] >= level:
                    headings.pop()
                headings.append((level, text))
                if (
                    index + 1 < len(entries)
                    and entries[index + 1][0] is None
                    and entries[index + 1][1]
                ):
                    continue
            section = [title for _, title in headings]
            identity = [
                document.document_id,
                document.run_id,
                document.revision,
                page.page_number,
                index,
                section,
                text,
            ]
            yield EvidenceChunk(
                chunk_id=sha256(
                    json.dumps(identity, ensure_ascii=False).encode("utf-8")
                ),
                document_id=document.document_id,
                run_id=document.run_id,
                revision=document.revision,
                page_number=page.page_number,
                section_path=section,
                text=text,
                review_status="needs_review"
                if page.status == "pending"
                else page.status,
                sources=[
                    EvidenceSource(
                        page_number=page.page_number, image_paths=page.images
                    )
                ],
            )


def reviewed_evaluation_evidence(
    document: "ReviewDocument", baseline: Iterator[EvidenceChunk]
) -> Iterator[EvidenceChunk]:
    """Overlay verified pages while preserving other pages for a paired evaluation."""
    verified = [page for page in document.pages if page.status == "verified"]
    page_numbers = {page.page_number for page in verified}
    replacements = final_evidence(document.model_copy(update={"pages": verified}))
    retained = []
    for chunk in baseline:
        if (chunk.document_id, chunk.run_id) != (document.document_id, document.run_id):
            raise ValueError("Evaluation evidence belongs to a different review run")
        if chunk.revision is not None or chunk.review_status == "verified":
            raise ValueError("Use the original unverified evaluation baseline")
        if chunk.page_number not in page_numbers:
            retained.append(chunk.model_copy(update={"revision": document.revision}))
    yield from sorted([*retained, *replacements], key=lambda chunk: chunk.page_number)


def write_evidence(
    path: Path, chunks: Iterator[EvidenceChunk], adapter: str = "canonical"
) -> None:
    if adapter not in {"canonical", "langchain", "llamaindex"}:
        raise ValueError("Choose canonical, langchain or llamaindex")
    lines = []
    for chunk in chunks:
        value = chunk.model_dump(mode="json")
        if adapter == "canonical":
            row = value
        else:
            text = value.pop("text")
            if adapter == "langchain":
                row = {"id": chunk.chunk_id, "page_content": text, "metadata": value}
            else:
                row = {"id_": chunk.chunk_id, "text": text, "metadata": value}
        lines.append(json.dumps(row, ensure_ascii=False))
    atomic_write(path, ("\n".join(lines) + ("\n" if lines else "")).encode("utf-8"))
