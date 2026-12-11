from collections.abc import Callable, Iterator
from dataclasses import dataclass

import pymupdf

from pdf2rag.config import MIN_IMAGE_DIMENSION
from pdf2rag.ingestion import MAX_RENDER_PIXELS, RenderedPage, pixel_bounds, render
from pdf2rag.providers.nvidia_parse import ParseError, Prediction

MAX_REGION_DEPTH = 6


@dataclass(frozen=True)
class RegionPrediction:
    region_id: str
    rect: pymupdf.Rect
    image: RenderedPage
    raw_path: str
    raw_hash: str
    prediction: Prediction


def extract_regions(
    page: pymupdf.Page,
    dpi: int,
    request: Callable[[str, RenderedPage], tuple[str, str, Prediction]],
    rect: pymupdf.Rect | None = None,
    suffix: str = "",
) -> Iterator[RegionPrediction]:
    bounds = page.rect if rect is None else rect
    pixels = pixel_bounds(bounds, dpi)
    if pixels.width * pixels.height <= MAX_RENDER_PIXELS:
        try:
            image = render(page, dpi, rect)
        except ValueError as error:
            raise ParseError(str(error)) from None
        except RuntimeError:
            raise ParseError("render_failed_check_dpi_and_pdf") from None
        try:
            raw_path, raw_hash, prediction = request(suffix, image)
        except ParseError as error:
            if error.code != "payload_too_large":
                raise
        else:
            yield RegionPrediction(
                suffix, bounds, image, raw_path, raw_hash, prediction
            )
            return
    if len(suffix) >= MAX_REGION_DEPTH:
        raise ParseError("page_split_limit")
    x0, y0, x1, y1 = bounds
    if pixels.width >= pixels.height:
        middle = (x0 + x1) / 2
        halves = ((x0, y0, middle, y1), (middle, y0, x1, y1))
    else:
        middle = (y0 + y1) / 2
        halves = ((x0, y0, x1, middle), (x0, middle, x1, y1))
    for index, coordinates in enumerate(halves, 1):
        tile = pymupdf.Rect(coordinates)
        size = pixel_bounds(tile, dpi)
        if min(size.width, size.height) < MIN_IMAGE_DIMENSION:
            raise ParseError("page_split_below_minimum_image_size")
        yield from extract_regions(page, dpi, request, tile, suffix + str(index))
