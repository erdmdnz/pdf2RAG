"""Optional spatial coverage check for image-only PDFs using local Tesseract."""

import csv
import io
import shutil
import subprocess
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from pydantic import BaseModel, Field

from pdf2rag.audit import CoverageRegion, artifact, checked_page
from pdf2rag.ingestion import sha256
from pdf2rag.models import BoundingBox, Manifest
from pdf2rag.storage import write_json

MIN_CONFIDENCE = 55
REVIEW_THRESHOLD = 0.7


class ScanPage(BaseModel):
    page_number: int
    reference_words: int = 0
    words_in_text_boxes: int = 0
    suspect_regions: list[CoverageRegion] = Field(default_factory=list)
    state: str


class ScanAudit(BaseModel):
    version: str = "1.0"
    document_id: str
    run_id: str
    engine: str = "tesseract"
    languages: str
    min_word_confidence: int = MIN_CONFIDENCE
    pages: list[ScanPage]


def measure_tsv(
    tsv: str,
    number: int,
    width: int,
    height: int,
    boxes: list[BoundingBox],
    bounds: BoundingBox,
) -> ScanPage:
    outside = defaultdict(list)
    total = covered = 0
    for row in csv.DictReader(io.StringIO(tsv), delimiter="\t"):
        if row["level"] != "5" or not (row.get("text") or "").strip():
            continue
        if float(row["conf"]) < MIN_CONFIDENCE:
            continue
        x, y, w, h = (int(row[key]) for key in ("left", "top", "width", "height"))
        if min(x, y) < 0 or min(w, h) <= 0 or x + w > width or y + h > height:
            continue
        dx, dy = bounds.x1 - bounds.x0, bounds.y1 - bounds.y0
        region = (
            bounds.x0 + dx * x / width,
            bounds.y0 + dy * y / height,
            bounds.x0 + dx * (x + w) / width,
            bounds.y0 + dy * (y + h) / height,
        )
        cx, cy = (region[0] + region[2]) / 2, (region[1] + region[3]) / 2
        total += 1
        if any(box.x0 <= cx <= box.x1 and box.y0 <= cy <= box.y1 for box in boxes):
            covered += 1
        else:
            outside[row["block_num"], row["par_num"]].append(region)

    suspect = []
    for group in sorted(outside.values(), key=len, reverse=True)[:5]:
        if len(group) < 5:
            break
        suspect.append(
            CoverageRegion(
                uncovered_words=len(group),
                box=BoundingBox(
                    x0=min(word[0] for word in group),
                    y0=min(word[1] for word in group),
                    x1=max(word[2] for word in group),
                    y1=max(word[3] for word in group),
                ),
            )
        )
    state = (
        "insufficient_reference"
        if total < 12
        else "review"
        if covered / total < REVIEW_THRESHOLD
        else "compared"
    )
    return ScanPage(
        page_number=number,
        reference_words=total,
        words_in_text_boxes=covered,
        suspect_regions=suspect,
        state=state,
    )


def audit_scans(run: Path, manifest: Manifest, languages: str, workers: int) -> Path:
    engine = shutil.which("tesseract")
    if engine is None:
        raise ValueError("Tesseract must be installed to check scan coverage")
    if not 1 <= workers <= 8:
        raise ValueError("Choose 1 to 8 local OCR workers")

    def inspect(number: int) -> ScanPage:
        if manifest.pages[number].status not in {"EXPORTED", "NEEDS_REVIEW"}:
            return ScanPage(page_number=number, state="extraction_unavailable")
        page = checked_page(run, manifest, number)
        boxes = [
            block.bounding_box
            for block in page.blocks
            if block.bounding_box is not None
            and block.raw_text.strip()
            and block.block_type not in {"figure", "chart"}
        ]
        results = []
        for region in page.regions or [page]:
            image = artifact(run, region.image_path)
            if sha256(image) != region.image_sha256:
                raise ValueError(f"Image hash mismatch on page {number}")
            try:
                result = subprocess.run(
                    [
                        engine,
                        "stdin",
                        "stdout",
                        "-l",
                        languages,
                        "--dpi",
                        str(page.render_dpi),
                        "--psm",
                        "11",
                        "tsv",
                    ],
                    input=image,
                    capture_output=True,
                    timeout=45,
                    check=False,
                )
            except subprocess.TimeoutExpired:
                return ScanPage(page_number=number, state="local_ocr_timeout")
            if result.returncode:
                return ScanPage(page_number=number, state="local_ocr_error")
            bounds = (
                region.bounds if page.regions else BoundingBox(x0=0, y0=0, x1=1, y1=1)
            )
            results.append(
                measure_tsv(
                    result.stdout.decode("utf-8"),
                    number,
                    region.image_width,
                    region.image_height,
                    boxes,
                    bounds,
                )
            )
        total = sum(row.reference_words for row in results)
        covered = sum(row.words_in_text_boxes for row in results)
        merged = sorted(
            (box for row in results for box in row.suspect_regions),
            key=lambda box: -box.uncovered_words,
        )[:5]
        state = (
            "insufficient_reference"
            if total < 12
            else "review"
            if covered / total < REVIEW_THRESHOLD
            else "compared"
        )
        return ScanPage(
            page_number=number,
            reference_words=total,
            words_in_text_boxes=covered,
            suspect_regions=merged,
            state=state,
        )

    with ThreadPoolExecutor(max_workers=workers) as pool:
        pages = list(pool.map(inspect, sorted(manifest.pages)))
    destination = run / "scan-coverage.json"
    write_json(
        destination,
        ScanAudit(
            document_id=manifest.source.document_id,
            run_id=manifest.run_id,
            languages=languages,
            pages=pages,
        ),
    )
    return destination
