import json

import httpx
import pytest

from pdf2rag.audit import audit_run
from pdf2rag.benchmark import summarize, write_comparison
from pdf2rag.chunks import export_chunks
from pdf2rag.config import Settings
from pdf2rag.providers.nvidia_parse import NvidiaParseClient
from pdf2rag.refinement import Refinement
from pdf2rag.runner import run_parse
from pdf2rag.storage import write_json


def test_benchmark_validates_source_identity_and_counts(pdf):
    body = {
        "content": "<x_0><y_0>Sample<x_1><y_1><class_Text>",
        "usage": {"output_tokens": 8},
        "finish_reason": "stop",
    }
    settings = Settings.from_environment()
    with NvidiaParseClient(
        settings,
        "fixture",
        transport=httpx.MockTransport(
            lambda _: httpx.Response(200, json=body),
        ),
    ) as client:
        run, manifest = run_parse(pdf, pdf.parent / "out", "1", settings, client)
    audit_run(run, manifest, pdf)
    report = Refinement(
        document_id=manifest.source.document_id, run_id=manifest.run_id, pages=[]
    )
    target = run / "refinement" / "test"
    write_json(target / "corrections.json", report)
    export_chunks(run, manifest, target, report)
    summary = summarize(run, target)
    assert summary["physical_pages"] == 2
    assert summary["selected_pages"] == 1 and summary["embedded_text_pages"] == 1
    assert summary["omni_valid_pages"] == 0 and summary["rag_chunks"] == 1
    report.run_id = "another-run"
    write_json(target / "corrections.json", report)
    with pytest.raises(ValueError, match="different extraction runs"):
        summarize(run, target)


def test_comparison_uses_matched_cutoffs(tmp_path):
    stats = {"cutoff": 5, "recall": 0.5, "mrr": 0.35, "ndcg": 0.4}
    first = {"document_id": "first", "embedding_1b": {"hybrid": stats}}
    other = {
        "document_id": "second",
        "embedding_1b": {"hybrid": {**stats, "recall": 0.75}},
    }
    target = tmp_path / "report.json"
    write_comparison(target, first, other)
    report = json.loads(target.read_bytes())
    assert report["comparison"]["embedding_1b:hybrid"]["delta"]["recall"] == 0.25
    other["embedding_1b"]["hybrid"]["cutoff"] = 10
    with pytest.raises(ValueError, match="cutoffs"):
        write_comparison(target, first, other)
