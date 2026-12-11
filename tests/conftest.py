import pymupdf
import pytest


@pytest.fixture
def pdf(tmp_path):
    path = tmp_path / "fixture.pdf"
    with pymupdf.open() as document:
        document.new_page(width=144, height=216).insert_text((20, 30), "Sample")
        document.new_page(width=144, height=216).set_rotation(90)
        document.save(path)
    return path
