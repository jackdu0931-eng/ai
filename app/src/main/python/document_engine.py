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
MAX_TEXT = 500000  # Input limit keeps offline document generation bounded.


def _safe_name(value):
    value = re.sub(r'[\\/:*?"<>|]+', "_", str(value)).strip(" ._")
    return (value[:72] or "LocalAI-Document")


def _text(value):
    value = str(value if value is not None else "")
    if len(value) > MAX_TEXT:
        raise ValueError("A text field is too large")
    return value


def _parse_markdown(markdown, fallback_title):
    """Convert common Markdown blocks into structured document elements."""
    paragraphs, sections, tables = [], [], []
    current_section = None
    lines = str(markdown or "").replace("\r\n", "\n").split("\n")
    i = 0

    def clean(value):
        value = value.strip()
        value = re.sub(r"^\s*[-*+]\s+", "• ", value)
        value = re.sub(r"^\s*\d+[.)]\s+", "• ", value)
        value = re.sub(r"\*\*(.*?)\*\*", r"\1", value)
        value = re.sub(r"(?<!\*)\*(?!\*)(.*?)\*(?!\*)", r"\1", value)
        value = re.sub(r"`{1,3}(.*?)`{1,3}", r"\1", value)
        return value.strip()

    while i < len(lines):
        line = lines[i].strip()
        if not line or line.startswith("```"):
            i += 1
            continue
        if line.startswith("# "):
            if not paragraphs and not sections and not tables:
                fallback_title = clean(line[2:]) or fallback_title
            else:
                current_section = {"heading": clean(line.lstrip("# ").strip()), "paragraphs": []}
                sections.append(current_section)
            i += 1
            continue
        if line.startswith("## ") or line.startswith("### ") or line.startswith("#### "):
            current_section = {"heading": clean(line.lstrip("# ").strip()), "paragraphs": []}
            sections.append(current_section)
            i += 1
            continue
        if line.startswith("|") and i + 1 < len(lines) and re.match(r"^\s*\|?\s*:?-{3,}", lines[i + 1].strip()):
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                cells = [clean(cell) for cell in lines[i].strip().strip("|").split("|")]
                if not all(re.fullmatch(r":?-{3,}:?", cell.replace(" ", "")) for cell in cells):
                    rows.append(cells)
                i += 1
            if rows:
                tables.append({"rows": rows})
            continue
        target = current_section["paragraphs"] if current_section else paragraphs
        target.append(clean(line))
        i += 1
    return fallback_title, paragraphs, sections, tables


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
    markdown = data.get("markdown", "")
    if markdown and not paragraphs and not sections and not tables:
        title, paragraphs, sections, tables = _parse_markdown(markdown, title)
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



def _make_pdf(path, title, paragraphs, sections, tables):
    """Create a real PDF from Python using Android's offline PdfDocument API.

    Android's system font fallback provides Unicode glyphs available on the device.
    This implementation paginates text and simple tables without network access.
    """
    from android.graphics import Paint, Typeface, Color
    from android.graphics.pdf import PdfDocument
    from java.io import FileOutputStream

    page_width, page_height = 595, 842  # A4 points
    left, right, top, bottom = 48, 48, 62, 52
    usable = page_width - left - right
    document = PdfDocument()
    page_number = 0
    page = None
    canvas = None
    y = top

    body = Paint(Paint.ANTI_ALIAS_FLAG)
    body.setARGB(255, 39, 51, 67)
    body.setTextSize(10.5)
    body.setTypeface(Typeface.create("sans-serif", Typeface.NORMAL))

    heading = Paint(Paint.ANTI_ALIAS_FLAG)
    heading.setARGB(255, 24, 65, 108)
    heading.setTextSize(16)
    heading.setTypeface(Typeface.create("sans-serif", Typeface.BOLD))

    title_paint = Paint(Paint.ANTI_ALIAS_FLAG)
    title_paint.setARGB(255, 255, 255, 255)
    title_paint.setTextSize(23)
    title_paint.setTypeface(Typeface.create("sans-serif", Typeface.BOLD))

    small = Paint(Paint.ANTI_ALIAS_FLAG)
    small.setARGB(255, 105, 119, 137)
    small.setTextSize(8)

    def start_page():
        nonlocal page_number, page, canvas, y
        page_number += 1
        info = PdfDocument.PageInfo.Builder(page_width, page_height, page_number).create()
        page = document.startPage(info)
        canvas = page.getCanvas()
        canvas.drawARGB(255, 255, 255, 255)
        canvas.drawRect(0, 0, page_width, 112, Paint(Paint.ANTI_ALIAS_FLAG))
        cover = Paint(Paint.ANTI_ALIAS_FLAG)
        cover.setARGB(255, 24, 57, 91)
        canvas.drawRect(0, 0, page_width, 112, cover)
        y = top + 8

    def finish_page():
        if page is None:
            return
        canvas.drawLine(left, page_height - 35, page_width - right, page_height - 35, small)
        canvas.drawText("LOCAL AI · OFFLINE DOCUMENT", left, page_height - 22, small)
        label = "Page %d" % page_number
        canvas.drawText(label, page_width - right - small.measureText(label), page_height - 22, small)
        document.finishPage(page)

    def ensure_space(height):
        nonlocal y
        if y + height > page_height - bottom:
            finish_page()
            start_page()

    def wrap(text, paint, max_width):
        text = _text(text)
        if not text:
            return [""]
        result = []
        for paragraph in text.splitlines() or [""]:
            words = paragraph.split()
            if not words:
                result.append("")
                continue
            line = ""
            for word in words:
                candidate = word if not line else line + " " + word
                if line and paint.measureText(candidate) > max_width:
                    result.append(line)
                    line = word
                else:
                    line = candidate
                # Split unusually long tokens so they cannot run off the page.
                while paint.measureText(line) > max_width and len(line) > 1:
                    cut = max(1, int(len(line) * max_width / max(paint.measureText(line), 1)))
                    result.append(line[:cut])
                    line = line[cut:]
            if line:
                result.append(line)
        return result

    def draw_lines(text, paint, line_height=15, indent=0):
        nonlocal y
        lines = wrap(text, paint, usable - indent)
        ensure_space(len(lines) * line_height + 4)
        for line in lines:
            canvas.drawText(line, left + indent, y, paint)
            y += line_height
        y += 4

    try:
        start_page()
        # Title is displayed in the dark cover header.
        title_lines = wrap(title, title_paint, usable)
        title_y = 55
        for line in title_lines[:2]:
            canvas.drawText(line, left, title_y, title_paint)
            title_y += 28
        y = 140

        for paragraph in paragraphs:
            draw_lines(paragraph, body, 16)
        for section in sections:
            ensure_space(34)
            draw_lines(section.get("heading", "Section"), heading, 22)
            for paragraph in section.get("paragraphs", []):
                draw_lines(paragraph, body, 16)

        for table in tables:
            rows = table.get("rows", [])
            if not rows:
                continue
            columns = max(1, max(len(row) for row in rows))
            col_width = usable / columns
            cell_paint = Paint(body)
            cell_paint.setTextSize(8)
            for row_index, row in enumerate(rows):
                values = list(row) + [""] * (columns - len(row))
                wrapped = [wrap(value, cell_paint, max(20, col_width - 10)) for value in values]
                row_height = max(22, max(len(lines) for lines in wrapped) * 11 + 10)
                ensure_space(row_height)
                bg = Paint(Paint.ANTI_ALIAS_FLAG)
                if row_index == 0:
                    bg.setARGB(255, 229, 239, 249)
                elif row_index % 2 == 0:
                    bg.setARGB(255, 246, 249, 252)
                else:
                    bg.setARGB(255, 255, 255, 255)
                canvas.drawRect(left, y - 12, page_width - right, y - 12 + row_height, bg)
                border = Paint(Paint.ANTI_ALIAS_FLAG)
                border.setARGB(255, 210, 221, 233)
                border.setStyle(Paint.Style.STROKE)
                for col, lines in enumerate(wrapped):
                    x = left + col * col_width + 4
                    for line_index, line in enumerate(lines):
                        canvas.drawText(line, x, y + line_index * 11, cell_paint)
                    canvas.drawRect(left + col * col_width, y - 12,
                                    left + (col + 1) * col_width, y - 12 + row_height, border)
                y += row_height
            y += 14

        finish_page()
        stream = FileOutputStream(str(path))
        try:
            document.writeTo(stream)
            stream.flush()
        finally:
            stream.close()
    finally:
        document.close()

def create_document(request_json):
    data = json.loads(request_json)
    fmt, title, paragraphs, sections, tables = _normalise(data)
    filename = _safe_name(title)

    if fmt == "pdf":
        path = OUTPUT / (filename + ".pdf")
        _make_pdf(path, title, paragraphs, sections, tables)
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
