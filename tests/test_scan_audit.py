from pdf2rag.models import BoundingBox
from pdf2rag.scan_audit import measure_tsv


def test_independent_scan_coverage_maps_crop_and_drops_low_confidence():
    header = "level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext"
    rows = [
        f"5\t1\t1\t1\t1\t{i}\t{10 if i < 6 else 60}\t10\t5\t9\t{12 if i == 15 else 95}\tword"
        for i in range(16)
    ]
    crop = BoundingBox(x0=0.5, y0=0, x1=1, y1=1)
    result = measure_tsv(
        "\n".join([header, *rows]),
        3,
        100,
        100,
        [BoundingBox(x0=0.5, y0=0, x1=0.75, y1=0.5)],
        crop,
    )
    assert result.reference_words == 15
    assert result.words_in_text_boxes == 6
    assert result.state == "review"
    assert result.suspect_regions[0].uncovered_words == 9
    assert result.suspect_regions[0].box.x0 == 0.8
