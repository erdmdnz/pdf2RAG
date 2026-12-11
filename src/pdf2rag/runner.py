import json
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from time import monotonic
from uuid import uuid4

import pymupdf
from filelock import FileLock
from filelock import Timeout as LockTimeout

from pdf2rag.checkpoints import Checkpoint
from pdf2rag.config import Settings
from pdf2rag.exporters import export_document, page_markdown
from pdf2rag.ingestion import (
    RenderedPage,
    page_numbers,
    pixel_bounds,
    read_source,
    sha256,
    source_metadata,
)
from pdf2rag.models import (
    BoundingBox,
    DocumentBlock,
    Manifest,
    PageRecord,
    PageRegion,
    ParsedPage,
)
from pdf2rag.parsing import parse_blocks
from pdf2rag.providers.nvidia_parse import (
    NvidiaParseClient,
    ParseError,
    Prediction,
    RawResponse,
)
from pdf2rag.regions import extract_regions
from pdf2rag.retry import request_with_retry
from pdf2rag.storage import atomic_write, page_name, write_json


def run_parse(
    pdf: Path,
    output: Path,
    selection: str,
    settings: Settings,
    client: NvidiaParseClient,
    *,
    batch_pages: int = 20,
    resume: bool = False,
    retries: int = 2,
    staged_source: bool = False,
    report_progress: Callable[[Manifest], None] | None = None,
) -> tuple[Path, Manifest]:
    if batch_pages < 1 or not 0 <= retries <= 5:
        raise ValueError("Invalid batch size or retry count")
    with read_source(pdf, staged=staged_source) as (document, digest, size):
        selected = (
            list(range(1, document.page_count + 1))
            if selection == "all"
            else page_numbers(selection, document.page_count)
        )
        source = source_metadata(pdf, digest, size, document, settings)
        run_id = f"{datetime.now(UTC):%Y%m%dT%H%M%S%fZ}-{uuid4().hex}"
        run = output / source.document_id / run_id
        run.mkdir(parents=True, exist_ok=False)
        manifest = Manifest(
            run_id=run_id,
            source=source,
            processing_options_hash=sha256(settings.model_dump_json().encode("utf-8")),
            pages={page: PageRecord() for page in selected},
            page_batches=[
                selected[i : i + batch_pages]
                for i in range(0, len(selected), batch_pages)
            ],
        )
        write_json(run / "source/metadata.json", source)
        write_json(run / "manifest.json", manifest)
        if report_progress is not None:
            report_progress(manifest)
        for batch in manifest.page_batches:
            for number in batch:
                process_page(
                    document[number - 1],
                    number,
                    settings,
                    run,
                    manifest,
                    client,
                    resume=resume,
                    retries=retries,
                )
                if report_progress is not None:
                    report_progress(manifest)
                if manifest.pages[number].http_status in {401, 403, 404, 429}:
                    break
            else:
                continue
            break
        export_document(run, manifest, regenerate_pages=False)
    return run, manifest


def process_page(
    page: pymupdf.Page,
    number: int,
    settings: Settings,
    run: Path,
    manifest: Manifest,
    client: NvidiaParseClient,
    *,
    resume: bool,
    retries: int,
) -> None:
    name = page_name(number)
    record = manifest.pages[number]
    manifest_path = run / "manifest.json"
    start = monotonic()

    def request(suffix: str, image: RenderedPage) -> tuple[str, str, Prediction]:
        stem = f"{name}_r{suffix}" if suffix else name
        image_path = f"rendered/{stem}.png"
        atomic_write(run / image_path, image.png)
        record.image_path = image_path
        record.status = "RENDERED"
        write_json(manifest_path, manifest)

        def archive(attempt: int, response: RawResponse) -> None:
            record.http_status = response.status_code
            try:
                json.loads(response.body)
                extension = "json"
            except (ValueError, RecursionError):
                extension = "body"
            attempt_suffix = f"_a{attempt + 1}" if attempt else ""
            raw_path = f"raw/{stem}{attempt_suffix}.{extension}"
            atomic_write(run / raw_path, response.body)
            record.raw_response_path = raw_path
            record.raw_attempt_paths.append(raw_path)
            write_json(manifest_path, manifest)

        key = sha256(
            f"{manifest.processing_options_hash}:{stem}:{sha256(image.png)}".encode()
        )
        checkpoint = run.parent / ".checkpoints" / f"{key}.json"
        checkpoint.parent.mkdir(exist_ok=True)
        try:
            with FileLock(checkpoint.with_suffix(".lock"), timeout=5):
                response = Checkpoint.load(checkpoint, key) if resume else None
                if response is None:
                    record.status = "REQUESTING"
                    write_json(manifest_path, manifest)
                    response = request_with_retry(
                        lambda: client.request_page(image.png),
                        archive,
                        retries,
                    )
                    if response.status_code == 413:
                        Checkpoint.save(checkpoint, key, response)
                    prediction = response.prediction()
                    Checkpoint.save(checkpoint, key, response)
                else:
                    if response.status_code == 200:
                        record.cached_regions += 1
                    archive(0, response)
                    prediction = response.prediction()
        except LockTimeout:
            raise ParseError("checkpoint_in_use") from None
        record.status = "API_COMPLETED"
        write_json(manifest_path, manifest)
        return record.raw_attempt_paths[-1], sha256(response.body), prediction

    try:
        blocks: list[DocumentBlock] = []
        regions: list[PageRegion] = []
        contents: list[str] = []
        offset = 0
        for region in extract_regions(page, settings.dpi, request):
            region_id = region.region_id or "full"
            content = region.prediction.content
            bounds = normalize_region(region.rect, page.rect)
            for block in parse_blocks(content, manifest.source.document_id, number):
                order = len(blocks) + 1
                block.block_order = order
                block.block_id = f"{block.document_id}:{number}:{order}"
                block.region_id = region_id
                start_char, end_char = block.source_span
                block.source_span = (offset + start_char, offset + end_char)
                if block.bounding_box is not None:
                    box = block.bounding_box
                    width, height = bounds.x1 - bounds.x0, bounds.y1 - bounds.y0
                    block.bounding_box = BoundingBox(
                        x0=bounds.x0 + box.x0 * width,
                        y0=bounds.y0 + box.y0 * height,
                        x1=bounds.x0 + box.x1 * width,
                        y1=bounds.y0 + box.y1 * height,
                    )
                blocks.append(block)
            contents.append(content)
            regions.append(
                PageRegion(
                    region_id=region_id,
                    bounds=bounds,
                    image_path=record.image_path,
                    image_sha256=sha256(region.image.png),
                    image_width=region.image.width,
                    image_height=region.image.height,
                    raw_response_path=region.raw_path,
                    raw_response_sha256=region.raw_hash,
                    content_span=(offset, offset + len(content)),
                    finish_reason=region.prediction.finish_reason,
                    output_tokens=region.prediction.usage.output_tokens,
                )
            )
            offset += len(content) + 2
        warnings = list(
            dict.fromkeys(warning for block in blocks for warning in block.warnings)
        )
        first = regions[0]
        end_reason = next(
            (
                region.finish_reason
                for region in regions
                if region.finish_reason != "stop"
            ),
            "stop",
        )
        if end_reason != "stop":
            warnings.append("generation_incomplete")
        if first.region_id != "full":
            warnings.append("split_page_verify_boundaries_and_reading_order")
        if not any(block.raw_text.strip() for block in blocks):
            warnings.append("empty_content")
        status = "NEEDS_REVIEW" if warnings else "EXPORTED"
        dimensions = pixel_bounds(page.rect, settings.dpi)
        result = ParsedPage(
            document_id=manifest.source.document_id,
            page_number=number,
            page_width=page.rect.width,
            page_height=page.rect.height,
            rotation=page.rotation,
            image_width=dimensions.width,
            image_height=dimensions.height,
            render_dpi=settings.dpi,
            image_sha256=first.image_sha256,
            image_path=first.image_path,
            processing_status=status,
            raw_response_path=first.raw_response_path,
            raw_response_sha256=first.raw_response_sha256,
            raw_content="\n\n".join(contents),
            blocks=blocks,
            warnings=warnings,
            finish_reason=end_reason,
            output_tokens=sum(region.output_tokens for region in regions),
            processing_duration_seconds=monotonic() - start,
            processing_options_hash=manifest.processing_options_hash,
            regions=regions,
        )
        record.image_path = first.image_path
        record.raw_response_path = first.raw_response_path
        record.parsed_path = f"parsed/{name}.json"
        write_json(run / record.parsed_path, result)
        record.markdown_path = f"markdown/{name}.md"
        atomic_write(run / record.markdown_path, page_markdown(result).encode("utf-8"))
        record.status = status
        record.warnings = warnings
    except ParseError as error:
        record.status = "FAILED"
        record.error = error.code
        record.http_status = error.http_status
    except OSError:
        record.status = "FAILED"
        record.error = "local_write_failed"
    write_json(manifest_path, manifest)


def normalize_region(rect: pymupdf.Rect, page: pymupdf.Rect) -> BoundingBox:
    return BoundingBox(
        x0=(rect.x0 - page.x0) / page.width,
        y0=(rect.y0 - page.y0) / page.height,
        x1=(rect.x1 - page.x0) / page.width,
        y1=(rect.y1 - page.y0) / page.height,
    )
