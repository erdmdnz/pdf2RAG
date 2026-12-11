import json

import httpx
import pytest

from pdf2rag.config import Settings
from pdf2rag.providers.nvidia_omni import read_proposals, request_proposals
from pdf2rag.providers.nvidia_parse import NvidiaParseClient, ParseError
from pdf2rag.refinement import refine_run
from pdf2rag.runner import run_parse
from pdf2rag.verified_export import export_verified_document


def omni_response(proposals, *, reason="stop"):
    return httpx.Response(
        200,
        json={
            "choices": [
                {
                    "finish_reason": reason,
                    "message": {"content": json.dumps(proposals, ensure_ascii=False)},
                }
            ]
        },
    )


def test_academic_page_preservation_and_rag_exports(pdf, monkeypatch):
    # Gold labels are independent of the provider suggestions. Three clinical
    # blocks are deliberately misclassified, and one is omitted by the model.
    rows = [
        ("12", "Page-number", (0.45, 0.94, 0.55, 0.97), "DECORATIVE", False),
        ("Araştırma", "Page-header", (0.1, 0.02, 0.5, 0.05), "DECORATIVE", False),
        ("Yayınevi reklamı", "Text", (0.1, 0.1, 0.5, 0.13), "DECORATIVE", False),
        (
            "İçindekiler\nGiriş .... 6",
            "Text",
            (0.1, 0.14, 0.5, 0.17),
            "NAVIGATIONAL",
            False,
        ),
        ("Araştırma", "Title", (0.1, 0.2, 0.48, 0.23), "STRUCTURAL_METADATA", True),
        (
            "Klinik bulgu değerlendirildi",
            "Text",
            (0.1, 0.25, 0.48, 0.28),
            "DECORATIVE",
            True,
        ),
        ("ve ölçüm kaydedildi.", "Text", (0.1, 0.29, 0.48, 0.32), "CORE_CONTENT", True),
        (
            "| Doz | Derişim |\n| --- | --- |\n| 5 mg | %2 |",
            "Table",
            (0.55, 0.25, 0.95, 0.31),
            "NAVIGATIONAL",
            True,
        ),
        (
            "Bu durumda kullanılmaz.",
            "Text",
            (0.1, 0.36, 0.48, 0.4),
            "BIBLIOGRAPHIC",
            True,
        ),
        ("Mandibular kanal", "Picture", (0.55, 0.34, 0.95, 0.43), "DECORATIVE", True),
        ("güyüme", "Text", (0.55, 0.45, 0.95, 0.48), "CORE_CONTENT", True),
        ("kısmen okuna…", "Text", (0.55, 0.5, 0.95, 0.54), "UNCERTAIN", True),
        (
            "Kaynakça",
            "Section-header",
            (0.55, 0.55, 0.95, 0.59),
            "BIBLIOGRAPHIC",
            False,
        ),
        (
            "doi: 10.1234/sample",
            "Text",
            (0.55, 0.6, 0.95, 0.62),
            "BIBLIOGRAPHIC",
            False,
        ),
        ("Ca(OH)₂", "Formula", (0.55, 0.64, 0.95, 0.69), None, True),
        ("İlk satır", "Text", (0.1, 0.43, 0.48, 0.46), "CORE_CONTENT", True),
        ("devam eder.", "Text", (0.1, 0.47, 0.48, 0.5), "CORE_CONTENT", True),
    ]
    records = [
        f"<x_{x0}><y_{y0}>{value}<x_{x1}><y_{y1}><class_{kind}>"
        for value, kind, (x0, y0, x1, y1), _, _ in rows
    ]
    settings = Settings.from_environment()
    with NvidiaParseClient(
        settings,
        "fixture",
        transport=httpx.MockTransport(
            lambda _: httpx.Response(
                200,
                json={
                    "content": "\n".join(records),
                    "finish_reason": "stop",
                    "usage": {"output_tokens": 250},
                },
            ),
        ),
    ) as client:
        run, manifest = run_parse(pdf, pdf.parent / "out", "1", settings, client)
    record = manifest.pages[1]
    immutable = {
        path: (run / path).read_bytes()
        for path in (record.raw_response_path, record.image_path, record.parsed_path)
    }
    categories = [
        {
            "block_id": str(i),
            "content_category": category,
            "reason": "Fixture",
            "review_required": category == "UNCERTAIN",
            "heading_level": 1 if i == 5 else None,
            "join_with_previous": i in {7, 17},
        }
        for i, (*_, category, _keep) in enumerate(rows, 1)
        if category is not None
    ]
    order = [2, 3, 4, 5, 6, 7, 9, 16, 17, 8, 10, 11, 12, 13, 14, 15, 1]
    proposals = {
        "edits": [
            {"block_id": "9", "original": "kullanılmaz", "replacement": "kullanılır"},
            {"block_id": "11", "original": "güyüme", "replacement": "büyüme"},
            {"block_id": "8", "original": "5 mg", "replacement": "50 mg"},
            {"block_id": "6", "original": "unanchored", "replacement": "surprise"},
        ],
        "missing": [
            {
                "text": "Ek anatomik etiket",
                "after_block_id": "10",
                "box": {"x0": 0.75, "y0": 0.36, "x1": 0.84, "y1": 0.39},
            }
        ],
        "uncertain": [{"block_id": "12", "reason": "Unreadable"}],
        "classifications": [*categories, {**categories[0], "block_id": "999"}],
        "reading_order": [str(i) for i in order],
    }
    budgets = []

    def respond(*_args, max_tokens, concise, table_check):
        budgets.append(max_tokens)
        assert concise == (len(budgets) > 1)
        assert not table_check
        return omni_response(
            proposals, reason="length" if len(budgets) == 1 else "stop"
        )

    monkeypatch.setattr("pdf2rag.refinement.request_proposals", respond)
    target, report = refine_run(run, manifest, [1], "fixture", retry_format_errors=True)
    saved = report.pages[0]
    assert budgets == [8192, 16384]
    assert not saved.error and len(saved.previous_raw_paths) == 1
    assert (target / saved.previous_raw_paths[0]).exists()
    preservation, rag_json, markdown = export_verified_document(
        run, manifest, report, refinement_dir=target
    )
    complete = json.loads(preservation.read_bytes())
    page = complete["pages"][0]
    semantic = json.loads(rag_json.read_bytes())["pages"][0]
    blocks = page["blocks"]
    expected = {i for i, row in enumerate(rows, 1) if row[-1]}
    indexes = {item["source_order"] for item in semantic["blocks"]}
    assert len(expected - indexes) == 0, "false exclusions"
    assert indexes == expected
    assert [item["source_order"] for item in semantic["blocks"]] == [
        i for i in order if i in expected
    ]
    assert len(blocks) == len(rows)
    assert blocks[0]["original_text"] == "12"
    assert blocks[8]["corrected_text"] == "Bu durumda kullanılmaz."
    assert blocks[8]["review_required"] and blocks[7]["review_required"]
    assert blocks[9]["rag_include"] and blocks[9]["review_required"]
    assert blocks[10]["corrected_text"] == "büyüme"
    assert blocks[14]["content_category"] == "UNCERTAIN"
    assert blocks[6]["review_required"] and not blocks[6]["join_with_previous"]
    assert blocks[16]["join_with_previous"]
    assert page["missing"][0]["box"]["x0"] == 0.75
    assert page["pending_missing_count"] == 1
    assert (run / page["omni_raw_path"]).exists()
    assert (run / page["omni_previous_raw_paths"][0]).exists()
    assert complete["summary"]["rejected_edits"] == 1
    assert complete["summary"]["rejected_items"] == 1
    assert complete["summary"]["unclassified"] == 1
    md = markdown.read_text(encoding="utf-8")
    assert "# Araştırma" in md and "Kaynak sayfa 1" in md and page["image_path"] in md
    assert "Ek anatomik etiket" not in md
    assert "review_required=true pending_missing=1" in md
    assert "İlk satır devam eder." in md
    assert all(
        (run / path).read_bytes() == original for path, original in immutable.items()
    )

    saved.reading_order = [saved.reading_order[0]] * len(blocks)
    _, rag_json, _ = export_verified_document(run, manifest, report)
    page = json.loads(rag_json.read_bytes())["pages"][0]
    assert page["layout_review_required"]
    assert [item["source_order"] for item in page["blocks"]] == sorted(expected)


def test_omni_request_uses_documented_fields_and_validates_proposals():
    def respond(request):
        body = json.loads(request.content)
        assert "response_format" not in body
        assert body["messages"][1]["content"][1]["image_url"]["url"].startswith(
            "data:image/png;base64,"
        )
        instruction = body["messages"][0]["content"]
        for required in (
            "contraindications",
            "radiographic",
            "classifications",
            "reading_order",
        ):
            assert required in instruction
        return omni_response(
            {
                "edits": [],
                "missing": [],
                "classifications": [
                    {
                        "block_id": "1",
                        "content_category": "invented",
                        "reason": "test",
                        "review_required": True,
                    },
                ],
            }
        )

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        proposals = read_proposals(request_proposals(client, "fixture", b"png", []))
    assert proposals.rejected_items == 1
    assert not proposals.classifications

    response = httpx.Response(
        200,
        json={
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {"content": '{"edits":[],"edits":[],"missing":[]}'},
                }
            ]
        },
    )
    with pytest.raises(ParseError, match="omni_invalid_proposals"):
        read_proposals(response)
