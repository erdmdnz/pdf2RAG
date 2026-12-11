import httpx
import pymupdf

from pdf2rag.config import Settings
from pdf2rag.models import ParsedPage
from pdf2rag.providers.nvidia_parse import NvidiaParseClient
from pdf2rag.runner import run_parse


def test_provider_limit_splits_and_preserves_source(pdf, tmp_path):
    requests = []

    def handle(request):
        requests.append(request)
        if len(requests) == 1:
            return httpx.Response(413, json={"object": "error"})
        return httpx.Response(
            200,
            json={
                "content": "<x_0><y_0>Example<x_1><y_1><class_Text>",
                "finish_reason": "stop",
                "usage": {"output_tokens": 9},
            },
        )

    settings = Settings.from_environment()
    with NvidiaParseClient(
        settings, "mock", transport=httpx.MockTransport(handle)
    ) as client:
        run, manifest = run_parse(pdf, tmp_path / "output", "2", settings, client)
        _, resumed = run_parse(
            pdf, tmp_path / "output", "2", settings, client, resume=True
        )
    assert len(requests) == 3
    assert resumed.pages[2].status == "NEEDS_REVIEW"
    assert resumed.pages[2].cached_regions == 2
    record = manifest.pages[2]
    assert record.status == "NEEDS_REVIEW"
    assert len(record.raw_attempt_paths) == 3
    page = ParsedPage.model_validate_json((run / record.parsed_path).read_bytes())
    assert page.page_number == 2
    assert page.rotation == 90
    assert page.regions[0].bounds.x1 == page.regions[1].bounds.x0 == 0.5
    assert sum(region.image_width for region in page.regions) == page.image_width
    assert page.blocks[1].bounding_box.x0 == 0.5
    for region in page.regions:
        image = pymupdf.Pixmap((run / region.image_path).read_bytes())
        assert image.width == region.image_width
        assert (run / region.raw_response_path).is_file()
