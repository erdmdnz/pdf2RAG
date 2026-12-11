from pdf2rag.tables import table_html


def test_explicit_table_headings_preserve_structure_and_text():
    table = (
        r"\begin{tabular}{cc}\thead{Başlık} & \thead{Değer}\\"
        r"Veri & <2 \\ \end{tabular}"
    )
    html = table_html(table)
    assert "<th>Başlık</th><th>Değer</th>" in html
    assert "<td>Veri</td><td>&lt;2</td>" in html


def test_table_spans_and_escaped_cells():
    table = (
        r"\begin{tabular}{cc}\multicolumn{2}{c}{Header}\\"
        r"\multirow{2}{*}{≤ 2 mg}&<safe>\\ &H₂O\\\end{tabular}"
    )
    html = table_html(table)
    assert '<td colspan="2">Header</td>' in html
    assert '<td rowspan="2">≤ 2 mg</td>' in html
    assert "&lt;safe&gt;" in html
    assert "H₂O" in html


def test_table_with_missing_cell_stays_raw():
    assert table_html(r"\begin{tabular}{cc}A & B\\ C\\\end{tabular}") is None
