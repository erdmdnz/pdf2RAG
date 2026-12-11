import hashlib

import pytest
from pydantic import ValidationError

from pdf2rag.config import Settings
from pdf2rag.ingestion import open_pdf, page_numbers, render, source_metadata
from pdf2rag.models import BoundingBox
from pdf2rag.storage import page_name


def test_source_and_render(pdf):
    data = pdf.read_bytes()
    with open_pdf(data) as document:
        digest = hashlib.sha256(data).hexdigest()
        metadata = source_metadata(
            pdf, digest, len(data), document, Settings.from_environment()
        )
        assert metadata.page_count == 2
        assert metadata.file_size == len(data)
        assert (
            metadata.document_id == metadata.sha256 == hashlib.sha256(data).hexdigest()
        )
        assert (
            source_metadata(
                pdf.with_name("other.pdf"),
                digest,
                len(data),
                document,
                Settings.from_environment(),
            ).document_id
            == metadata.document_id
        )
        page = render(document[1], 150)
        assert page.width == 450
        assert page.height == 300
        assert page.png.startswith(b"\x89PNG")
        assert page.png[25] == 2  # PNG IHDR RGB color type
        with pytest.raises(ValueError, match="17 pixels"):
            render(document[0], 1)
        with pytest.raises(ValueError, match="megapixel"):
            render(document[0], 100000)


def test_page_selection():
    assert page_numbers("5, 1-3, 3", 5) == [1, 2, 3, 5]
    assert page_name(1) == "page_0001"


@pytest.mark.parametrize("selection", ["", "0", "2-1", "1-7", "1,,2", "all"])
def test_invalid_page_selection(selection):
    with pytest.raises(ValueError):
        page_numbers(selection, 5)


def test_bbox_validation():
    with pytest.raises(ValidationError):
        BoundingBox(x0=0.9, y0=0, x1=0.1, y1=1)
