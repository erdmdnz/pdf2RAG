"""Hosted search scoring providers. Credentials remain in the HTTP client only."""

import math
from typing import Literal

import httpx
from pydantic import BaseModel, Field

EMBED_MODEL = "nvidia/nemotron-3.5-embed-1b"
EMBED_MODELS = {"1b": EMBED_MODEL, "8b": "nvidia/nemotron-3.5-embed-8b"}
EMBED_URL = "https://integrate.api.nvidia.com/v1/embeddings"
EMBED_DIMENSIONS = 512
RERANK_MODEL = "nvidia/nemotron-3.5-rerank-1b"
RERANK_URL = f"https://ai.api.nvidia.com/v1/retrieval/{RERANK_MODEL}/reranking"


class EmbeddingRow(BaseModel):
    index: int = Field(ge=0, strict=True)
    embedding: list[float] = Field(
        min_length=EMBED_DIMENSIONS, max_length=EMBED_DIMENSIONS
    )


class EmbeddingReply(BaseModel):
    data: list[EmbeddingRow]


class Ranking(BaseModel):
    index: int = Field(ge=0, strict=True)
    logit: float = Field(allow_inf_nan=False)


class RerankReply(BaseModel):
    rankings: list[Ranking]


def unit_vector(values: list[float]) -> list[float]:
    length = math.hypot(*values)
    if not math.isfinite(length) or not length:
        raise ValueError("Embedding has zero or invalid magnitude")
    return [value / length for value in values]


class NvidiaRetrieval:
    def __init__(
        self,
        key: str,
        *,
        transport: httpx.BaseTransport | None = None,
        embedding_variant: str = "1b",
    ) -> None:
        if embedding_variant not in EMBED_MODELS:
            raise ValueError("Choose embedding model 1b or 8b")
        self.model_id = EMBED_MODELS[embedding_variant]
        self.embedding_model = f"{self.model_id}:{EMBED_DIMENSIONS}"
        self.http = httpx.Client(
            headers={"Authorization": f"Bearer {key}"},
            timeout=httpx.Timeout(120, connect=10),
            trust_env=False,
            transport=transport,
        )

    def __enter__(self) -> "NvidiaRetrieval":
        return self

    def __exit__(self, *_: object) -> None:
        self.http.close()

    def post(self, url: str, payload: dict) -> bytes:
        try:
            response = self.http.post(url, json=payload)
        except httpx.RequestError:
            raise ValueError("NVIDIA retrieval request failed") from None
        if response.status_code != 200:
            raise ValueError(f"NVIDIA retrieval returned HTTP {response.status_code}")
        return response.content

    def embed(
        self, texts: list[str], kind: Literal["query", "passage"]
    ) -> list[list[float]]:
        body = self.post(
            EMBED_URL,
            {
                "model": self.model_id,
                "input": texts,
                "input_type": kind,
                "modality": "text",
                "encoding_format": "float",
                "truncate": "NONE",
                "dimensions": EMBED_DIMENSIONS,
            },
        )
        try:
            ordered = sorted(
                EmbeddingReply.model_validate_json(body).data, key=lambda row: row.index
            )
            if [row.index for row in ordered] != list(range(len(texts))):
                raise ValueError("Embedding response indices do not match inputs")
            return [unit_vector(row.embedding) for row in ordered]
        except ValueError:
            raise ValueError(
                "NVIDIA embedding response has an invalid schema or vector"
            ) from None

    def rerank(self, query: str, passages: list[str]) -> list[Ranking]:
        body = self.post(
            RERANK_URL,
            {
                "model": RERANK_MODEL,
                "query": {"text": query},
                "passages": [{"text": passage} for passage in passages],
                "truncate": "NONE",
            },
        )
        try:
            rankings = RerankReply.model_validate_json(body).rankings
            if sorted(row.index for row in rankings) != list(range(len(passages))):
                raise ValueError("Invalid reranker indices")
            return sorted(rankings, key=lambda row: (-row.logit, row.index))
        except ValueError:
            raise ValueError(
                "NVIDIA reranking response has an invalid schema"
            ) from None
