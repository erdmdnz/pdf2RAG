import re
from pathlib import Path

from pdf2rag.models import Manifest, ParsedPage, StructuredDocument
from pdf2rag.storage import atomic_write, page_name, write_json
from pdf2rag.tables import table_html


def page_markdown(page: ParsedPage) -> str:
    text = []
    for block in page.blocks:
        value = block.normalized_text
        if block.block_type == "table":
            value = table_html(value) or value
        if block.block_type in {"title", "section_heading"} and not re.match(
            r"^\s*#", value
        ):
            value = ("# " if block.block_type == "title" else "## ") + value
        text.append(value)
    marker = f"<!-- pdf2rag page={page.page_number} status={page.processing_status} -->"
    return marker + "\n\n" + "\n\n".join(text) + "\n"


def export_document(
    run: Path,
    manifest: Manifest,
    formats: frozenset[str] = frozenset({"markdown", "json"}),
    *,
    regenerate_pages: bool = True,
) -> None:
    pages = [
        ParsedPage.model_validate_json((run / record.parsed_path).read_bytes())
        for _, record in sorted(manifest.pages.items())
        if record.status in {"EXPORTED", "NEEDS_REVIEW"} and record.parsed_path
    ]
    if "markdown" in formats:
        if regenerate_pages:
            for page in pages:
                path = run / "markdown" / f"{page_name(page.page_number)}.md"
                atomic_write(path, page_markdown(page).encode("utf-8"))
        atomic_write(
            run / "document.full.md",
            "\n".join(map(page_markdown, pages)).encode("utf-8"),
        )
    if "json" in formats:
        write_json(
            run / "document.structured.json",
            StructuredDocument(
                run_id=manifest.run_id,
                source=manifest.source,
                pages=pages,
            ),
        )
