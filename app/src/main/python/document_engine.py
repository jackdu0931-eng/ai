import csv
import json
import os
import re
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape

OUTPUT = Path(os.environ["HOME"]) / "generated_docs"
OUTPUT.mkdir(parents=True, exist_ok=True)
SUPPORTED = {"pdf", "docx", "xlsx", "csv"}
MAX_ITEMS = 2000
MAX_TEXT = 500000


def _safe_name(value):
    value = re.sub(r'[\\/:*?"<>|]+', "_", str(value)).strip(" ._")
    return (value[:72] or "LocalAI-Document")


def _text(value):
    value = str(value if value is not None else "")
    if len(value) > MAX_TEXT:
        raise ValueError("A text field is too large")
    return value


def _normalise(data):
    if not isinstance(data, dict):
        raise ValueError("Document request must be an object")
    fmt = str(data.get("format", "pdf")).lower()
    if fmt not in SUPPORTED:
        raise ValueError("Supported formats: pdf, docx, xlsx, csv")
    title = _text(data.get("title", "Local AI Document"))[:180]
    paragraphs = data.get("paragraphs", [])
    sections = data.get("sections", [])
    tables = data.get("tables", [])
    if not all(isinstance(x, list) for x in (paragraphs, sections, tables)):
        raise ValueError("paragraphs, sections and tables must be arrays")
    if sum(map(len, (paragraphs, sections, tables))) > MAX_ITEMS:
        raise ValueError("Document contains too many elements")
    for section in sections:
        if not isinstance(section, dict) or not isinstance(section.get("paragraphs", []), list):
            raise ValueError("Invalid section")
    for table in tables:
        if not isinstance(table, dict) or not isinstance(table.get("rows", []), list):
            raise ValueError("Invalid table")
        rows = table.get("rows", [])
        if len(rows) > MAX_ITEMS:
            raise ValueError("Table contains too many rows")
        if any(not isinstance(row, list) or len(row) > 100 for row in rows):
            raise ValueError("Invalid table row")
    return fmt, title, paragraphs, sections, tables


def _markdown(title, paragraphs, sections, tables):
    out = ["# " + title, ""]
    for p in paragraphs:
        out.extend([_text(p), ""])
    for section in sections:
        heading = _text(section.get("heading", "Section"))
        out.extend(["## " + heading, ""])
        for p in section.get("paragraphs", []):
            out.extend([_text(p), ""])
    for table in tables:
        rows = table.get("rows", [])
        if not rows:
            continue
        width = max(len(row) for row in rows)
        normal = [list(row) + [""] * (width - len(row)) for row in rows]
        out.append("| " + " | ".join(_text(v).replace("|", "\\|").replace("\n", " ") for v in normal[0]) + " |")
        out.append("| " + " | ".join("---" for _ in range(width)) + " |")
        for row in normal[1:]:
            out.append("| " + " | ".join(_text(v).replace("|", "\\|").replace("\n", " ") for v in row) + " |")
        out.append("")
    return "\n".join(out).strip() + "\n"


def _xml_text(value):
    return escape(_text(value), {'"': '&quot;'})


def _word_paragraph(text, style=None):
    style_xml = '<w:pPr><w:pStyle w:val="%s"/></w:pPr>' % style if style else ""
    return '<w:p>%s<w:r><w:t xml:space="preserve">%s</w:t></w:r></w:p>' % (style_xml, _xml_text(text))


def _word_table(rows):
    if not rows:
        return ""
    width = max(len(row) for row in rows)
    xml = ['<w:tbl><w:tblPr><w:tblStyle w:val="TableGrid"/></w:tblPr><w:tblGrid>']
    xml.extend('<w:gridCol w:w="2400"/>' for _ in range(width))
    xml.append('</w:tblGrid>')
    for row in rows:
        xml.append('<w:tr>')
        for value in list(row) + [""] * (width - len(row)):
            xml.append('<w:tc><w:tcPr><w:tcW w:w="2400" w:type="dxa"/></w:tcPr>')
            xml.append(_word_paragraph(value))
            xml.append('</w:tc>')
        xml.append('</w:tr>')
    xml.append('</w:tbl>')
    return "".join(xml)


def _make_docx(path, title, paragraphs, sections, tables):
    body = [_word_paragraph(title, "Title")]
    body.extend(_word_paragraph(p) for p in paragraphs)
    for section in sections:
        body.append(_word_paragraph(section.get("heading", "Section"), "Heading1"))
        body.extend(_word_paragraph(p) for p in section.get("paragraphs", []))
    for table in tables:
        body.append(_word_table(table.get("rows", [])))
    document = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        '<w:body>' + "".join(body) +
        '<w:sectPr><w:pgSz w:w="11906" w:h="16838"/>'
        '<w:pgMar w:top="1440" w:right="1440" w:bottom="1440" w:left="1440"/>'
        '</w:sectPr></w:body></w:document>'
    )
    content_types = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
        '</Types>'
    )
    rels = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>'
        '</Relationships>'
    )
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", content_types)
        z.writestr("_rels/.rels", rels)
        z.writestr("word/document.xml", document)


def _column_name(number):
    result = ""
    while number:
        number, remainder = divmod(number - 1, 26)
        result = chr(65 + remainder) + result
    return result


def _cell_xml(value, ref):
    if isinstance(value, bool):
        return '<c r="%s" t="b"><v>%d</v></c>' % (ref, 1 if value else 0)
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return '<c r="%s"><v>%s</v></c>' % (ref, value)
    return '<c r="%s" t="inlineStr"><is><t xml:space="preserve">%s</t></is></c>' % (ref, _xml_text(value))


def _make_xlsx(path, title, tables):
    if not tables:
        tables = [{"name": "Data", "rows": [[title]]}]
    sheet_parts = []
    sheet_names = []
    used = set()
    for index, table in enumerate(tables[:20], 1):
        raw_name = re.sub(r'[\[\]:*?/\\]+', "_", str(table.get("name", "Sheet%d" % index)))
        name = (raw_name[:31] or "Sheet%d" % index)
        base = name
        suffix = 2
        while name.lower() in used:
            tail = "_" + str(suffix)
            name = base[:31-len(tail)] + tail
            suffix += 1
        used.add(name.lower())
        sheet_names.append(name)
        rows = table.get("rows", [])
        row_xml = []
        for r_index, row in enumerate(rows, 1):
            cells = "".join(_cell_xml(value, _column_name(c_index) + str(r_index))
                            for c_index, value in enumerate(row, 1))
            row_xml.append('<row r="%d">%s</row>' % (r_index, cells))
        sheet = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
            '<sheetData>' + "".join(row_xml) + '</sheetData></worksheet>'
        )
        sheet_parts.append(("xl/worksheets/sheet%d.xml" % index, sheet))
    sheets_xml = "".join(
        '<sheet name="%s" sheetId="%d" r:id="rId%d"/>' %
        (_xml_text(name), i, i) for i, name in enumerate(sheet_names, 1)
    )
    workbook = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
        '<sheets>' + sheets_xml + '</sheets></workbook>'
    )
    workbook_rels = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">' +
        "".join('<Relationship Id="rId%d" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet%d.xml"/>' % (i, i)
                for i in range(1, len(sheet_parts)+1)) + '</Relationships>'
    )
    content_overrides = (
        '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
        + "".join('<Override PartName="/xl/worksheets/sheet%d.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>' % i
                  for i in range(1, len(sheet_parts)+1))
    )
    content_types = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        + content_overrides + '</Types>'
    )
    root_rels = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/>'
        '</Relationships>'
    )
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", content_types)
        z.writestr("_rels/.rels", root_rels)
        z.writestr("xl/workbook.xml", workbook)
        z.writestr("xl/_rels/workbook.xml.rels", workbook_rels)
        for name, content in sheet_parts:
            z.writestr(name, content)


def create_document(request_json):
    data = json.loads(request_json)
    fmt, title, paragraphs, sections, tables = _normalise(data)
    filename = _safe_name(title)

    if fmt == "pdf":
        # The app's existing offline Chromium/PdfDocument renderer creates the PDF.
        # Python prepares Markdown so PDF typography, tables and Unicode remain native.
        path = OUTPUT / (filename + ".md")
        path.write_text(_markdown(title, paragraphs, sections, tables), encoding="utf-8")
    elif fmt == "docx":
        path = OUTPUT / (filename + ".docx")
        _make_docx(path, title, paragraphs, sections, tables)
    elif fmt == "xlsx":
        path = OUTPUT / (filename + ".xlsx")
        _make_xlsx(path, title, tables)
    else:
        path = OUTPUT / (filename + ".csv")
        if not tables:
            raise ValueError("CSV requires at least one table")
        with path.open("w", newline="", encoding="utf-8-sig") as stream:
            csv.writer(stream).writerows(tables[0].get("rows", []))

    if not path.is_file() or path.stat().st_size == 0:
        raise RuntimeError("Document generation returned an empty file")
    return str(path)
