import json

import httpx
import pytest

from pdf2rag.evidence import EvidenceChunk, EvidenceSource
from pdf2rag.providers.completions import ENDPOINTS, generate_draft
from pdf2rag.providers.ollama_embedding import DIMENSIONS, OllamaEmbedding
from pdf2rag.retrieval import dense_search, index_evidence


def evidence():
    return EvidenceChunk(
        chunk_id="chunk",
        document_id="document",
        run_id="run",
        page_number=1,
        section_path=["Heading"],
        text="A source passage.",
        review_status="verified",
        sources=[EvidenceSource(page_number=1)],
    )


def test_local_bge_indexes_and_queries_without_nvidia(tmp_path):
    def handle(request):
        assert request.url.host == "127.0.0.1"
        assert request.url.path == "/api/embed"
        assert "authorization" not in request.headers
        data = json.loads(request.content)
        assert data["model"] == "bge-m3" and data["truncate"] is False
        vectors = [[1.0] + [0.0] * (DIMENSIONS - 1) for _ in data["input"]]
        return httpx.Response(200, json={"embeddings": vectors})

    with OllamaEmbedding(transport=httpx.MockTransport(handle)) as provider:
        index = tmp_path / "bge.sqlite"
        assert index_evidence(index, [evidence()], provider=provider) == 1
        assert dense_search(index, "query", 1, provider)[0].chunk.chunk_id == "chunk"


@pytest.mark.parametrize("provider", ["ollama", "nvidia", "openai"])
def test_completion_adapters_send_the_same_source_package(provider):
    def handle(request):
        assert str(request.url) == ENDPOINTS[provider]
        data = json.loads(request.content)
        assert data["model"] == "fixture"
        assert json.loads(data["messages"][1]["content"])["evidence"][0] == {
            "chunk_id": "chunk",
            "page_number": 1,
            "section_path": ["Heading"],
            "text": "A source passage.",
        }
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"content": '{"abstained":true,"claims":[]}'},
                    }
                ]
            },
        )

    assert generate_draft(
        provider,
        "fixture",
        "Question?",
        [evidence()],
        transport=httpx.MockTransport(handle),
    ).abstained


def test_truncated_answer_is_not_accepted():
    def handle(_):
        return httpx.Response(200, json={"choices": [{"finish_reason": "length"}]})

    with pytest.raises(ValueError, match="invalid draft"):
        generate_draft(
            "ollama",
            "fixture",
            "Question?",
            [evidence()],
            transport=httpx.MockTransport(handle),
        )
