"""Persistent FTS5 and dense retrieval over versioned evidence snapshots."""

import json
import re
import sqlite3
import unicodedata
from collections import defaultdict
from collections.abc import Iterable
from contextlib import closing
from itertools import batched
from pathlib import Path
from typing import Literal, Protocol

from pydantic import BaseModel

from pdf2rag.evidence import EvidenceChunk
from pdf2rag.providers.nvidia_retrieval import NvidiaRetrieval, unit_vector

SCHEMA = """
CREATE TABLE IF NOT EXISTS evidence (
    id INTEGER PRIMARY KEY,
    chunk_id TEXT NOT NULL UNIQUE,
    document_id TEXT NOT NULL,
    payload TEXT NOT NULL,
    model TEXT,
    vector TEXT
);
CREATE INDEX IF NOT EXISTS evidence_document ON evidence(document_id);
CREATE VIRTUAL TABLE IF NOT EXISTS lexical USING fts5(
    body, headings, tokenize='unicode61 remove_diacritics 0'
);
"""

TURKISH_CASE = str.maketrans({"I": "ı", "İ": "i"})
TURKISH_QUERY_STOPWORDS = {
    "acaba",
    "bir",
    "bu",
    "da",
    "de",
    "en",
    "gibi",
    "hangi",
    "için",
    "ile",
    "mi",
    "mı",
    "mu",
    "mü",
    "nasıl",
    "ne",
    "olan",
    "olarak",
    "ve",
    "veya",
}


class SearchHit(BaseModel):
    chunk: EvidenceChunk
    score: float
    score_type: str = "bm25"


class EmbeddingProvider(Protocol):
    embedding_model: str

    def embed(
        self, texts: list[str], kind: Literal["query", "passage"]
    ) -> list[list[float]]: ...


def normalized(text: str) -> str:
    return unicodedata.normalize("NFC", text).translate(TURKISH_CASE).casefold()


def index_evidence(
    database: Path,
    chunks: Iterable[EvidenceChunk],
    *,
    include_unverified: bool = False,
    provider: EmbeddingProvider | None = None,
    evaluation_corpus: bool = False,
) -> int:
    snapshots = {}
    selected = {}
    identifiers = set()
    for chunk in chunks:
        snapshot = (chunk.run_id, chunk.revision)
        if snapshots.setdefault(chunk.document_id, snapshot) != snapshot:
            raise ValueError("Supply a single snapshot per document")
        if chunk.chunk_id in identifiers:
            raise ValueError("Duplicate chunk ID")
        identifiers.add(chunk.chunk_id)
        if (
            evaluation_corpus
            or chunk.review_status == "verified"
            or (include_unverified and chunk.review_status == "unverified")
        ):
            selected[chunk.chunk_id] = chunk
    if not selected:
        raise ValueError("No eligible chunks to index")
    vectors = {}
    if provider is not None:
        for batch in batched(selected.values(), 16):
            inputs = ["\n".join([*chunk.section_path, chunk.text]) for chunk in batch]
            for chunk, vector in zip(
                batch, provider.embed(inputs, "passage"), strict=True
            ):
                vectors[chunk.chunk_id] = json.dumps(
                    unit_vector(vector), allow_nan=False
                )

    database.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(database)) as connection:
        connection.executescript(SCHEMA)
        with connection:
            for document_id in {chunk.document_id for chunk in selected.values()}:
                connection.execute(
                    "DELETE FROM lexical WHERE rowid IN (SELECT id FROM evidence WHERE document_id = ?)",
                    (document_id,),
                )
                connection.execute(
                    "DELETE FROM evidence WHERE document_id = ?", (document_id,)
                )
            for chunk in selected.values():
                cursor = connection.execute(
                    "INSERT INTO evidence(chunk_id,document_id,payload,model,vector) VALUES(?,?,?,?,?)",
                    (
                        chunk.chunk_id,
                        chunk.document_id,
                        chunk.model_dump_json(),
                        provider.embedding_model if provider else None,
                        vectors.get(chunk.chunk_id),
                    ),
                )
                connection.execute(
                    "INSERT INTO lexical(rowid,body,headings) VALUES(?,?,?)",
                    (
                        cursor.lastrowid,
                        normalized(chunk.text),
                        normalized(" ".join(chunk.section_path)),
                    ),
                )
    return len(selected)


def open_index(database: Path) -> sqlite3.Connection:
    if not database.is_file():
        raise ValueError("Index file does not exist")
    return sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)


def lexical_search(database: Path, query: str, limit: int) -> list[SearchHit]:
    tokens = [
        token
        for token in dict.fromkeys(re.findall(r"[^\W_]+", normalized(query)))
        if token not in TURKISH_QUERY_STOPWORDS
    ][:32]
    if not tokens:
        return []
    expression = " OR ".join(f'"{token}"' for token in tokens)
    with closing(open_index(database)) as connection:
        rows = connection.execute(
            "SELECT payload, bm25(lexical, 1.0, 2.0) AS score "
            "FROM lexical JOIN evidence ON evidence.id = lexical.rowid WHERE lexical MATCH ? "
            "ORDER BY score, chunk_id LIMIT ?",
            (expression, limit),
        )
        return [
            SearchHit(chunk=EvidenceChunk.model_validate_json(payload), score=-score)
            for payload, score in rows
        ]


def dense_search(
    database: Path, query: str, limit: int, provider: EmbeddingProvider
) -> list[SearchHit]:
    rows = load_dense_index(database, provider.embedding_model)
    if not rows:
        return []
    return score_dense(rows, provider.embed([query], "query")[0], limit)


def load_dense_index(
    database: Path, model: str
) -> list[tuple[EvidenceChunk, list[float]]]:
    with closing(open_index(database)) as connection:
        rows = connection.execute(
            "SELECT payload, vector FROM evidence WHERE model = ? AND vector IS NOT NULL",
            (model,),
        )
        return [
            (EvidenceChunk.model_validate_json(payload), json.loads(vector))
            for payload, vector in rows
        ]


def score_dense(
    rows: list[tuple[EvidenceChunk, list[float]]],
    vector: list[float],
    limit: int,
) -> list[SearchHit]:
    query_vector = unit_vector(vector)
    hits = []
    for chunk, indexed_vector in rows:
        score = sum(
            left * right
            for left, right in zip(query_vector, indexed_vector, strict=True)
        )
        hits.append(
            SearchHit(
                chunk=chunk,
                score=score,
                score_type="cosine",
            )
        )
    return sorted(hits, key=lambda hit: (-hit.score, hit.chunk.chunk_id))[:limit]


def fuse(*lists: list[SearchHit]) -> list[SearchHit]:
    scores: dict[str, float] = defaultdict(float)
    chunks = {}
    for hits in lists:
        for rank, hit in enumerate(hits, 1):
            identifier = hit.chunk.chunk_id
            chunks[identifier] = hit.chunk
            scores[identifier] += 1 / (60 + rank)
    return [
        SearchHit(chunk=chunks[identifier], score=scores[identifier], score_type="rrf")
        for identifier in sorted(
            scores, key=lambda identifier: (-scores[identifier], identifier)
        )
    ]


def retrieve(
    database: Path,
    query: str,
    limit: int,
    *,
    mode: str = "lexical",
    provider: EmbeddingProvider | None = None,
    rerank: bool = False,
) -> list[SearchHit]:
    if not query.strip():
        raise ValueError("Enter a search query")
    if mode not in {"lexical", "dense", "hybrid"}:
        raise ValueError("Choose lexical, dense or hybrid")
    if (mode != "lexical" or rerank) and provider is None:
        raise ValueError("This search mode requires a retrieval provider")
    if rerank and not isinstance(provider, NvidiaRetrieval):
        raise ValueError("Reranking requires the NVIDIA retrieval provider")
    candidates = max(20, limit * 2) if mode == "hybrid" or rerank else limit
    lexical = lexical_search(database, query, candidates) if mode != "dense" else []
    dense = (
        dense_search(database, query, candidates, provider) if mode != "lexical" else []
    )
    if mode == "hybrid":
        hits = fuse(lexical, dense)
    else:
        hits = lexical if mode == "lexical" else dense
    if rerank and hits:
        candidates_to_rank = hits[: max(20, limit)]
        texts = [
            "\n".join([*hit.chunk.section_path, hit.chunk.text])
            for hit in candidates_to_rank
        ]
        ordered = provider.rerank(query, texts)
        hits = [
            SearchHit(
                chunk=candidates_to_rank[row.index].chunk,
                score=row.logit,
                score_type="reranker_logit",
            )
            for row in ordered
        ]
    return hits[:limit]
