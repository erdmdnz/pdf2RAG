import math
from collections.abc import Callable, Iterable, Iterator
from itertools import batched
from pathlib import Path

from pydantic import BaseModel, Field, model_validator

from pdf2rag.retrieval import (
    EmbeddingProvider,
    SearchHit,
    fuse,
    lexical_search,
    load_dense_index,
    score_dense,
)


class Judgment(BaseModel):
    query: str = Field(min_length=1)
    relevant_chunk_ids: set[str] | None = Field(default=None, min_length=1)
    document_id: str | None = Field(default=None, min_length=1)
    relevant_pages: set[int] | None = Field(default=None, min_length=1)

    @model_validator(mode="after")
    def target_consistent(self) -> "Judgment":
        if self.relevant_chunk_ids is not None:
            if self.relevant_pages is not None or self.document_id is not None:
                raise ValueError("Use chunk IDs or document pages")
        elif (
            not self.document_id
            or not self.relevant_pages
            or min(self.relevant_pages) < 1
        ):
            raise ValueError(
                "Page judgments need a document ID and positive physical pages"
            )
        return self


def read_judgments(path: Path) -> Iterator[Judgment]:
    with path.open(encoding="utf-8") as source:
        for number, line in enumerate(source, 1):
            if line.strip():
                try:
                    yield Judgment.model_validate_json(line)
                except ValueError:
                    raise ValueError(f"Invalid judgment row {number}") from None


def evaluate(
    judgments: Iterable[Judgment],
    search: Callable[[str], list[SearchHit]],
    limit: int,
) -> dict[str, int | float]:
    count = 0
    recall = reciprocal = normalized_gain = 0.0
    for case in judgments:
        seen = set()
        ranks = []
        if case.relevant_chunk_ids is not None:
            relevant_ids = case.relevant_chunk_ids
        else:
            relevant_ids = {
                (case.document_id, number) for number in case.relevant_pages
            }
        for hit in search(case.query):
            identifier = (
                hit.chunk.chunk_id
                if case.relevant_chunk_ids is not None
                else (
                    hit.chunk.document_id,
                    hit.chunk.page_number,
                )
            )
            if identifier in seen:
                continue
            seen.add(identifier)
            if identifier in relevant_ids:
                ranks.append(len(seen))
            if len(seen) == limit:
                break
        relevant = len(relevant_ids)
        recall += len(ranks) / relevant
        if ranks:
            reciprocal += 1 / ranks[0]
        ideal = sum(
            1 / math.log2(rank + 1) for rank in range(1, min(limit, relevant) + 1)
        )
        normalized_gain += sum(1 / math.log2(rank + 1) for rank in ranks) / ideal
        count += 1
    if not count:
        raise ValueError("No judgments to evaluate")
    return {
        "queries": count,
        "cutoff": limit,
        "recall": recall / count,
        "mrr": reciprocal / count,
        "ndcg": normalized_gain / count,
    }


def compare_modes(
    database: Path,
    judgments: list[Judgment],
    limit: int,
    provider: EmbeddingProvider,
) -> dict[str, dict[str, int | float]]:
    indexed = load_dense_index(database, provider.embedding_model)
    if not indexed:
        raise ValueError("Index has no vectors from the selected embedding model")
    candidates = min(100, max(20, limit * 5))
    queries = list(dict.fromkeys(case.query for case in judgments))
    scores = {mode: {} for mode in ("lexical", "dense", "hybrid")}
    for batch in batched(queries, 16):
        vectors = provider.embed(list(batch), "query")
        for query, vector in zip(batch, vectors, strict=True):
            lexical = lexical_search(database, query, candidates)
            dense = score_dense(indexed, vector, candidates)
            scores["lexical"][query] = lexical
            scores["dense"][query] = dense
            scores["hybrid"][query] = fuse(lexical, dense)
    return {
        mode: evaluate(judgments, hits.__getitem__, limit)
        for mode, hits in scores.items()
    }
