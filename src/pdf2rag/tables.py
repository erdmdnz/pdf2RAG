"""Conservative rendering for predicted LaTeX tabular blocks."""

import re
from html import escape

TABULAR = re.compile(
    r"\s*\\begin\{tabular\}\{([lcr| ]+)\}(.*?)\\end\{tabular\}\s*", re.S
)
SPAN = re.compile(
    r"\\(multicolumn|multirow)\{([1-9][0-9]?)\}\{([lcr| ]+|\*)\}\{(.*)\}", re.S
)
RULE = re.compile(r"^\s*\\(?:hline|toprule|midrule|bottomrule)\b")
HEADER = re.compile(r"\\thead\{(.*)\}", re.S)


def split_cells(text: str, *, rows: bool) -> list[str] | None:
    """Split only at separators outside braced cell content and escaped tokens."""
    segments = []
    depth = offset = 0
    index = 0
    while index < len(text):
        char = text[index]
        if char == "\\" and index + 1 < len(text):
            if rows and depth == 0 and text[index + 1] == "\\":
                segments.append(text[offset:index])
                offset = index + 2
            index += 2
            continue
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth < 0:
                return None
        elif not rows and char == "&" and depth == 0:
            segments.append(text[offset:index])
            offset = index + 1
        index += 1
    return [*segments, text[offset:]] if depth == 0 else None


def table_html(text: str) -> str | None:
    match = TABULAR.fullmatch(text)
    if not match:
        return None
    columns = sum(char in "lcr" for char in match[1])
    if not columns or columns > 100 or r"\begin" in match[2] or r"\end" in match[2]:
        return None
    rows = split_cells(match[2], rows=True)
    if not rows:
        return None
    # Strip structural row rules and the empty tail after a row terminator.
    rows = [RULE.sub("", row).strip() for row in rows]
    if not rows[-1]:
        rows.pop()
    filled: set[tuple[int, int]] = set()
    output = ["<table>"]
    for y, row in enumerate(rows):
        cells = split_cells(row, rows=False)
        if cells is None:
            return None
        tags = []
        x = 0
        for source in cells:
            content = source.strip()
            if (y, x) in filled and not content:
                x += 1
                continue
            while (y, x) in filled:
                x += 1
            rowspan = colspan = 1
            span = SPAN.fullmatch(content)
            if span:
                if span[1] == "multicolumn":
                    colspan = int(span[2])
                else:
                    rowspan = int(span[2])
                content = span[4]
            header = HEADER.fullmatch(content)
            if header:
                content = header[1]
            if (
                any(
                    token in content
                    for token in (r"\multicolumn", r"\multirow", r"\cline", r"\thead")
                )
                or x + colspan > columns
                or y + rowspan > len(rows)
                or any(
                    (j, i) in filled
                    for j in range(y, y + rowspan)
                    for i in range(x, x + colspan)
                )
            ):
                return None
            filled.update(
                (j, i) for j in range(y, y + rowspan) for i in range(x, x + colspan)
            )
            attributes = f' colspan="{colspan}"' if colspan > 1 else ""
            attributes += f' rowspan="{rowspan}"' if rowspan > 1 else ""
            tag = "th" if header else "td"
            tags.append(f"<{tag}{attributes}>{escape(content)}</{tag}>")
            x += colspan
        if any((y, i) not in filled for i in range(columns)):
            return None
        output.append("<tr>" + "".join(tags) + "</tr>")
    if not rows:
        return None
    output.append("</table>")
    return "\n".join(output)


def table_format(text: str) -> str:
    if table_html(text):
        return "tabular"
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if (
        len(lines) >= 2
        and re.fullmatch(r"\|?\s*:?-+:?\s*(?:\|\s*:?-+:?\s*)+\|?", lines[1])
        and all("|" in line for line in lines)
    ):
        return "markdown"
    return "unparsed"
