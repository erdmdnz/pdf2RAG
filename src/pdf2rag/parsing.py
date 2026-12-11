import re

from pydantic import ValidationError

from pdf2rag.models import BoundingBox, DocumentBlock

PAIR = r"<x_([^<>]*)><y_([^<>]*)>"
RECORD = re.compile(
    PAIR
    + r"((?:(?!<x_[^<>]*><y_[^<>]*>|<class_[^<>]+>)[\s\S])*)"
    + PAIR
    + r"<class_([^<>]+)>"
)
BLOCK_TYPES = {
    "Title": "title",
    "Section-header": "section_heading",
    "Text": "paragraph",
    "List-item": "list_item",
    "Table": "table",
    "Table-caption": "table_caption",
    "Picture": "figure",
    "Figure": "figure",
    "Caption": "figure_caption",
    "Formula": "formula",
    "Footnote": "footnote",
    "Page-header": "header",
    "Page-footer": "footer",
    "Page-number": "page_number",
    "Chart": "chart",
}


def parse_blocks(content: str, document_id: str, page: int) -> list[DocumentBlock]:
    blocks: list[DocumentBlock] = []

    def append(
        span: tuple[int, int],
        text: str,
        source_class: str | None,
        box: BoundingBox | None,
        warnings: list[str],
    ) -> None:
        order = len(blocks) + 1
        blocks.append(
            DocumentBlock(
                block_id=f"{document_id}:{page}:{order}",
                document_id=document_id,
                page_number=page,
                block_order=order,
                block_type=BLOCK_TYPES.get(source_class, "unknown"),
                source_class=source_class,
                raw_text=text,
                normalized_text=text,
                bounding_box=box,
                source_span=span,
                warnings=warnings,
            )
        )

    cursor = 0
    for match in RECORD.finditer(content):
        gap = content[cursor : match.start()]
        if gap.strip():
            append((cursor, match.start()), gap, None, None, ["unparsed_content"])
        try:
            box = BoundingBox(x0=match[1], y0=match[2], x1=match[4], y1=match[5])
        except ValidationError:
            box = None
        append(
            match.span(),
            match[3],
            match[6],
            box,
            [] if box else ["invalid_coordinates"],
        )
        cursor = match.end()
    if content[cursor:].strip():
        append(
            (cursor, len(content)), content[cursor:], None, None, ["unparsed_content"]
        )
    return blocks
