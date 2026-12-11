"""Loopback-only dense embeddings for a local Ollama BGE-M3 model."""

from typing import Literal

import httpx
from pydantic import BaseModel, Field

from pdf2rag.providers.nvidia_retrieval import unit_vector

DIMENSIONS = 1024


class EmbeddingReply(BaseModel):
    embeddings: list[list[float]] = Field(min_length=1)


class OllamaEmbedding:
    embedding_model = f"ollama:bge-m3:{DIMENSIONS}"

    def __init__(self, *, transport: httpx.BaseTransport | None = None) -> None:
        self.http = httpx.Client(
            base_url="http://127.0.0.1:11434",
            timeout=180,
            trust_env=False,
            transport=transport,
        )

    def __enter__(self) -> "OllamaEmbedding":
        return self

    def __exit__(self, *_: object) -> None:
        self.http.close()

    def embed(
        self, texts: list[str], kind: Literal["query", "passage"]
    ) -> list[list[float]]:
        try:
            response = self.http.post(
                "/api/embed",
                json={
                    "model": "bge-m3",
                    "input": texts,
                    "truncate": False,
                },
            )
        except httpx.RequestError:
            raise ValueError("Local Ollama embedding request failed") from None
        if response.status_code != 200:
            raise ValueError(
                f"Local Ollama embedding returned HTTP {response.status_code}"
            )
        try:
            rows = EmbeddingReply.model_validate_json(response.content).embeddings
            if len(rows) != len(texts) or any(len(row) != DIMENSIONS for row in rows):
                raise ValueError("Unexpected Ollama embedding shape")
            return [unit_vector(row) for row in rows]
        except ValueError:
            raise ValueError("Local Ollama returned invalid embeddings") from None
