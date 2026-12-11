import json

import httpx
import pytest

from pdf2rag.evidence import (
    EvidenceChunk,
    EvidenceSource,
    read_evidence,
    reviewed_evaluation_evidence,
    write_evidence,
)
from pdf2rag.providers.nvidia_retrieval import EMBED_DIMENSIONS, NvidiaRetrieval
from pdf2rag.retrieval import (
    SearchHit,
    dense_search,
    index_evidence,
    lexical_search,
    retrieve,
)
from pdf2rag.retrieval_eval import Judgment, compare_modes, evaluate
from pdf2rag.review import ReviewDocument, ReviewPage


def sample(identifier, text, status="verified", page=1, title="Ortodonti"):
    return EvidenceChunk(
        chunk_id=identifier,
        document_id="example",
        run_id="run",
        page_number=page,
        section_path=[title],
        text=text,
        review_status=status,
        sources=[EvidenceSource(page_number=page)],
    )


def test_lexical_index_and_adapter(tmp_path):
    evidence = tmp_path / "chunks.jsonl"
    rows = [
        sample("a", "İMPLANT bilgisi"),
        sample("b", "implant bekleyen kayıt", "needs_review"),
    ]
    write_evidence(evidence, iter(rows))
    index = tmp_path / "evidence.sqlite"
    assert index_evidence(index, read_evidence(evidence)) == 1
    assert [
        hit.chunk.chunk_id for hit in lexical_search(index, 'implant " OR *', 4)
    ] == ["a"]
    for adapter, text_key in [("langchain", "page_content"), ("llamaindex", "text")]:
        destination = tmp_path / f"{adapter}.jsonl"
        write_evidence(destination, read_evidence(evidence), adapter)
        item = json.loads(destination.read_bytes().splitlines()[0])
        assert item[text_key] == "İMPLANT bilgisi"
        assert item["metadata"]["sources"][0]["page_number"] == 1


def test_review_overlay_preserves_other_pages(tmp_path):
    document = ReviewDocument(
        document_id="example",
        run_id="run",
        name="test",
        revision=2,
        pages=[
            ReviewPage(
                page_number=1,
                text="## Title\nCorrected",
                images=["page.png"],
                issues=[],
                status="verified",
            ),
        ],
    )
    original = sample("a", "Old", "needs_review")
    untouched = sample("b", "Untouched", "needs_review", page=2)
    chunks = list(reviewed_evaluation_evidence(document, iter([original, untouched])))
    assert [(c.text, c.review_status) for c in chunks] == [
        ("Corrected", "verified"),
        ("Untouched", "needs_review"),
    ]
    assert chunks[0].sources[0].image_paths == ["page.png"]
    assert chunks[1].model_dump(exclude={"revision"}) == untouched.model_dump(
        exclude={"revision"}
    )
    assert (
        index_evidence(tmp_path / "overlay.sqlite", chunks, evaluation_corpus=True) == 2
    )
    with pytest.raises(ValueError, match="different review run"):
        list(
            reviewed_evaluation_evidence(
                document, iter([original.model_copy(update={"run_id": "other"})])
            )
        )


def test_dense_search_reorders_mock_embeddings(tmp_path):
    def handle(request):
        payload = json.loads(request.content)
        items = []
        for index, text in enumerate(payload["input"]):
            first = float("Radyografi" in text or payload["input_type"] == "query")
            items.append(
                {
                    "index": index,
                    "embedding": [first, 1 - first] + [0] * (EMBED_DIMENSIONS - 2),
                }
            )
        return httpx.Response(200, json={"data": list(reversed(items))})

    index = tmp_path / "evidence.sqlite"
    rows = [sample("a", "İmplant"), sample("b", "Radyografi", page=2)]
    with NvidiaRetrieval("fixture", transport=httpx.MockTransport(handle)) as provider:
        assert index_evidence(index, rows, provider=provider) == 2
        hits = dense_search(index, "X ışını", 2, provider)
        scores = compare_modes(
            index,
            [Judgment(query="X ışını", document_id="example", relevant_pages={2})],
            1,
            provider,
        )
    assert [hit.chunk.chunk_id for hit in hits] == ["b", "a"]
    assert hits[0].chunk.sources[0].page_number == 2
    assert scores["dense"]["recall"] == 1.0
    assert scores["lexical"]["recall"] == 0.0


def test_page_judgment_counts_distinct_pages(tmp_path):
    rows = [
        sample("a", "one"),
        sample("b", "also one"),
        sample("c", "two", "needs_review", page=2),
    ]
    hits = [SearchHit(chunk=row, score=1.0) for row in rows]
    case = Judgment(query="two", document_id="example", relevant_pages={2})
    metrics = evaluate([case], lambda _: hits, 2)
    assert metrics["recall"] == 1.0 and metrics["mrr"] == 0.5
    assert (
        index_evidence(tmp_path / "evaluation.sqlite", rows, evaluation_corpus=True)
        == 3
    )


def test_hybrid_reranking_and_metrics(tmp_path):
    rows = [sample("a", "Kanal tedavisi"), sample("b", "Endodontik işlem", page=2)]
    methods = []

    def handle(request):
        payload = json.loads(request.content)
        methods.append(request.url.path)
        if request.url.path.endswith("/reranking"):
            assert payload["query"] == {"text": "Kanal"}
            assert len(payload["passages"]) == 2
            return httpx.Response(
                200,
                json={
                    "rankings": [
                        {
                            "index": index,
                            "logit": 2 if "Endodontik" in passage["text"] else 0,
                        }
                        for index, passage in enumerate(payload["passages"])
                    ]
                },
            )
        return httpx.Response(
            200,
            json={
                "data": [
                    {"index": i, "embedding": [1] + [0] * (EMBED_DIMENSIONS - 1)}
                    for i in range(len(payload["input"]))
                ]
            },
        )

    index = tmp_path / "corpus.sqlite"
    with NvidiaRetrieval("fixture", transport=httpx.MockTransport(handle)) as provider:
        index_evidence(index, rows, provider=provider)
        hits = retrieve(
            index, "Kanal", 2, mode="hybrid", provider=provider, rerank=True
        )
    assert [hit.chunk.chunk_id for hit in hits] == ["b", "a"]
    assert hits[0].score_type == "reranker_logit"
    assert len(methods) == 3
    assert evaluate(
        [Judgment(query="Kanal", relevant_chunk_ids={"b"})], lambda _: hits, 1
    ) == {
        "queries": 1,
        "cutoff": 1,
        "recall": 1.0,
        "mrr": 1.0,
        "ndcg": 1.0,
    }
