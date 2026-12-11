import json
from threading import Barrier

import httpx
import pytest

from pdf2rag.audit import artifact, checked_page
from pdf2rag.chunks import export_chunks
from pdf2rag.config import Settings
from pdf2rag.providers.nvidia_omni import Edit, read_proposals
from pdf2rag.providers.nvidia_parse import NvidiaParseClient, ParseError
from pdf2rag.refinement import (
    PageReview,
    Refinement,
    decide,
    recover_neighbor,
    refine_run,
)
from pdf2rag.runner import run_parse


def test_valid_suggestions_survive_one_invalid_envelope_item():
    payload = {
        "edits": [
            {"block_id": "1", "original": "güyüme", "replacement": "Büyüme"},
            {"block_id": "2", "original": "", "replacement": ""},
        ],
        "missing": [],
    }
    answer = {
        "choices": [
            {"finish_reason": "stop", "message": {"content": json.dumps(payload)}}
        ]
    }
    parsed = read_proposals(httpx.Response(200, json=answer))
    assert len(parsed.edits) == 1
    assert parsed.rejected_items == 1


def test_resume_reuses_intact_omni_response_and_archives_recovery(pdf, monkeypatch):
    settings = Settings.from_environment()
    payload = {
        "content": "<x_0><y_0>Sample<x_1><y_1><class_Text>",
        "finish_reason": "stop",
        "usage": {"output_tokens": 7},
    }
    with NvidiaParseClient(
        settings,
        "fixture",
        transport=httpx.MockTransport(
            lambda _: httpx.Response(200, json=payload),
        ),
    ) as client:
        run, manifest = run_parse(pdf, pdf.parent / "out", "1", settings, client)
    budgets = []

    def respond(*_args, max_tokens, concise, table_check):
        budgets.append(max_tokens)
        assert concise == (len(budgets) > 1)
        assert not table_check
        answer = {
            "finish_reason": "length" if len(budgets) == 1 else "stop",
            "message": {"content": '{"edits":[],"missing":[]'},
        }
        return httpx.Response(200, json={"choices": [answer]})

    monkeypatch.setattr("pdf2rag.refinement.request_proposals", respond)
    target, failed = refine_run(run, manifest, [1], "mock")
    entry = failed.pages[0]
    assert entry.error == "omni_output_limit"
    original = (target / entry.raw_path).read_bytes()
    _, finished = refine_run(run, manifest, [1], "mock", resume_id=target.name)
    assert finished.pages[0].error is None
    assert finished.pages[0].repaired_outer_brace
    assert finished.pages[0].previous_raw_paths == [entry.raw_path]
    assert (target / entry.raw_path).read_bytes() == original
    _, reused = refine_run(run, manifest, [1], "mock", resume_id=target.name)
    assert reused == finished
    assert budgets == [8192, 16384]


def test_parallel_omni_batch_persists_physical_page_order(pdf, monkeypatch):
    settings = Settings.from_environment()
    payload = {
        "content": "<x_0><y_0>Sample<x_1><y_1><class_Text>",
        "finish_reason": "stop",
        "usage": {"output_tokens": 9},
    }
    with NvidiaParseClient(
        settings,
        "fixture",
        transport=httpx.MockTransport(
            lambda _: httpx.Response(200, json=payload),
        ),
    ) as client:
        run, manifest = run_parse(pdf, pdf.parent / "out", "all", settings, client)
    barrier = Barrier(2, timeout=2)

    def respond(*_args, **_kwargs):
        barrier.wait()
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"content": '{"edits":[],"missing":[]}'},
                    }
                ]
            },
        )

    monkeypatch.setattr("pdf2rag.refinement.request_proposals", respond)
    target, report = refine_run(run, manifest, [1, 2], "fixture", workers=2)
    assert [page.page_number for page in report.pages] == [1, 2]
    assert all(page.error is None for page in report.pages)
    assert sorted(path.name.split("_")[1] for path in (target / "raw").glob("*")) == [
        "0001",
        "0002",
    ]


def test_proposals_fail_closed():
    for content in (
        '[{"edits":[],"missing":[]}',
        '{"edits":[]}',
        '{"edits":[],"missing":[],"extra":1}',
        '{"edits":[],"missing":[{"text":"unfinished',
    ):
        with pytest.raises(ParseError, match="invalid_proposals"):
            read_proposals(
                httpx.Response(
                    200,
                    json={
                        "choices": [
                            {"finish_reason": "stop", "message": {"content": content}}
                        ]
                    },
                )
            )
    assert (
        read_proposals(
            httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {"content": '{"edits":[],"missing":[]}'},
                        }
                    ]
                },
            )
        ).edits
        == []
    )


@pytest.mark.parametrize("reason", ["stop", "length"])
def test_only_completed_response_can_recover_missing_outer_brace(reason):
    response = httpx.Response(
        200,
        json={
            "choices": [
                {
                    "finish_reason": reason,
                    "message": {"content": '{"edits":[],"missing":[],"uncertain":[]'},
                }
            ]
        },
    )
    if reason == "length":
        with pytest.raises(ParseError, match="omni_output_limit"):
            read_proposals(response)
    else:
        assert read_proposals(response).repaired_outer_brace
        with pytest.raises(ParseError, match="omni_invalid_proposals"):
            read_proposals(response, repair_outer_brace=False)


def test_chunks_apply_glossary_and_keep_risky_edits_out(pdf):
    settings = Settings.from_environment()
    text = (
        "<x_0><y_0>güyüme ve Gelişim<x_1><y_0.1><class_Title>\n"
        "<x_0><y_0.1>Kullanılmaz, 2 mg.<x_1><y_1><class_Text>"
    )
    payload = {"content": text, "finish_reason": "stop", "usage": {"output_tokens": 9}}
    transport = httpx.MockTransport(lambda _: httpx.Response(200, json=payload))
    with NvidiaParseClient(settings, "fake", transport=transport) as client:
        run, manifest = run_parse(pdf, pdf.parent / "out", "1", settings, client)
    identifier = manifest.source.document_id
    title, paragraph = f"{identifier}:1:1", f"{identifier}:1:2"
    decisions = decide(
        [
            Edit(
                block_id=title,
                original="güyüme ve Gelişim",
                replacement="Büyüme ve Gelişim",
            ),
            Edit(
                block_id=paragraph,
                original="Kullanılmaz, 2 mg.",
                replacement="Kullanılır, 3 mg.",
            ),
        ],
        {title: "güyüme ve Gelişim", paragraph: "Kullanılmaz, 2 mg."},
    )
    report = Refinement(
        document_id=identifier,
        run_id=manifest.run_id,
        pages=[PageReview(page_number=1, edits=decisions)],
    )
    result = export_chunks(run, manifest, run, report)
    rows = [
        json.loads(line) for line in result.read_text(encoding="utf-8").splitlines()
    ]
    assert rows[0]["text"] == "Büyüme ve Gelişim"
    assert rows[1]["text"] == "Kullanılmaz, 2 mg."
    assert rows[1]["section_path"] == ["Büyüme ve Gelişim"]
    assert rows[1]["sources"][0]["block_id"] == paragraph
    assert all(row["review_status"] == "needs_review" for row in rows)
    previous = result.read_bytes()
    assert export_chunks(run, manifest, run, report).read_bytes() == previous
    assert (run / "raw/page_0001.json").is_file()


def test_chart_crop_keeps_full_page_coordinates_and_stays_out_of_chunks(
    pdf, monkeypatch
):
    settings = Settings.from_environment()
    chart = {
        "content": "<x_0.1><y_0.3>chart<x_0.5><y_0.7><class_Chart>",
        "finish_reason": "stop",
        "usage": {"output_tokens": 9},
    }
    found = {
        "content": "<x_0><y_0>Recovered<x_1><y_1><class_Figure>",
        "finish_reason": "stop",
        "usage": {"output_tokens": 9},
    }
    transport = httpx.MockTransport(lambda _: httpx.Response(200, json=chart))
    with NvidiaParseClient(settings, "fake", transport=transport) as client:
        run, manifest = run_parse(pdf, pdf.parent / "out", "1", settings, client)
    page = checked_page(run, manifest, 1)
    monkeypatch.setattr(
        "pdf2rag.refinement.NvidiaParseClient",
        lambda config, key: NvidiaParseClient(
            config,
            key,
            transport=httpx.MockTransport(lambda _: httpx.Response(200, json=found)),
        ),
    )
    review = PageReview(page_number=1)
    target = run / "refinement/test"
    recover_neighbor("fake", target, page, artifact(run, page.image_path), review)
    assert len(review.missing) == 1
    assert review.missing[0].box.x0 == 0.5
    assert review.missing[0].after_block_id == page.blocks[0].block_id
    assert (target / review.recovery["raw_path"]).is_file()
    report = Refinement(
        document_id=manifest.source.document_id, run_id=manifest.run_id, pages=[review]
    )
    result = export_chunks(run, manifest, target, report)
    row = json.loads(result.read_bytes())
    assert row["review_status"] == "needs_review"
    assert row["text"] == "chart"
