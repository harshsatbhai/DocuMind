"""Turns a stored original file into pages for the in-app file viewer.

PDF pages are drawn as images on request (page_image). Everything else becomes simple HTML pages:
Word documents (split at page breaks), PowerPoint slides, Excel sheets, CSV tables and plain text.
All text is HTML-escaped, so a file can't inject markup into the viewer.
"""
import csv
import io
import os
from html import escape

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp")
MAX_TABLE_ROWS = 1000   # rows shown per sheet or CSV; the rest is noted at the end
MAX_TABLE_COLS = 60


def _decode(data: bytes) -> str:
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return data.decode("utf-16", errors="replace")
    if data.startswith(b"\xef\xbb\xbf"):
        data = data[3:]
    for enc in ("utf-8", "cp1252"):
        try:
            return data.decode(enc)
        except UnicodeDecodeError:
            continue
    return data.decode("latin-1")


def _cell(value) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    return escape(str(value))


def _table(rows, total_rows=None) -> str:
    rows = [list(r)[:MAX_TABLE_COLS] for r in rows]
    width = max((len(r) for r in rows), default=0)
    if not width:
        return '<p class="muted">This table is empty.</p>'
    out = ['<div class="table-wrap"><table>']
    for i, r in enumerate(rows):
        tag = "th" if i == 0 else "td"
        out.append("<tr>" + "".join(f"<{tag}>{_cell(v)}</{tag}>" for v in r + [""] * (width - len(r))) + "</tr>")
    out.append("</table></div>")
    if total_rows and total_rows > len(rows):
        out.append(f'<p class="muted">Showing the first {len(rows) - 1:,} of {total_rows - 1:,} rows.</p>')
    return "".join(out)


def _pdf_sizes(data: bytes):
    import pypdfium2 as pdfium
    from .pdf_lock import PDFIUM
    with PDFIUM:
        pdf = pdfium.PdfDocument(data)
        try:
            return [tuple(round(v, 1) for v in pdf[i].get_size()) for i in range(len(pdf))]
        finally:
            pdf.close()


def page_image(data: bytes, index: int, scale: float) -> bytes:
    """One PDF page as a PNG. scale 1 = 72 dpi; the viewer asks for more when zoomed in."""
    import pypdfium2 as pdfium
    from .pdf_lock import PDFIUM
    with PDFIUM:
        pdf = pdfium.PdfDocument(data)
        try:
            if not 0 <= index < len(pdf):
                raise IndexError("No such page.")
            image = pdf[index].render(scale=max(0.5, min(scale, 4.0))).to_pil()
        finally:
            pdf.close()
    buf = io.BytesIO()
    image.save(buf, format="PNG")   # encoding needs no lock
    return buf.getvalue()


def _docx_pages(data: bytes):
    import docx
    from docx.oxml.ns import qn
    document = docx.Document(io.BytesIO(data))
    pages, current = [], []

    def flush():
        if current:
            pages.append("".join(current))
            current.clear()

    body = document.element.body
    for child in body.iterchildren():
        if child.tag == qn("w:p"):
            from docx.text.paragraph import Paragraph
            p = Paragraph(child, document)
            breaks = child.findall(".//" + qn("w:br"))
            page_break = any(b.get(qn("w:type")) == "page" for b in breaks)
            runs = []
            for r in p.runs:
                t = escape(r.text)
                if not t:
                    continue
                if r.bold:
                    t = f"<strong>{t}</strong>"
                if r.italic:
                    t = f"<em>{t}</em>"
                runs.append(t)
            text = "".join(runs) or escape(p.text)
            style = (p.style.name if p.style is not None else "") or ""
            if text.strip():
                if style.lower().startswith("heading"):
                    level = "".join(ch for ch in style if ch.isdigit()) or "2"
                    level = str(min(4, max(1, int(level))))
                    current.append(f"<h{level}>{text}</h{level}>")
                elif style.lower() == "title":
                    current.append(f"<h1>{text}</h1>")
                elif "list" in style.lower():
                    current.append(f'<p class="li">• {text}</p>')
                else:
                    current.append(f"<p>{text}</p>")
            if page_break:
                flush()
        elif child.tag == qn("w:tbl"):
            from docx.table import Table
            table = Table(child, document)
            current.append(_table([[c.text for c in row.cells] for row in table.rows]))
    flush()
    return pages or ['<p class="muted">This document has no text.</p>']


def _pptx_pages(data: bytes):
    import pptx
    deck = pptx.Presentation(io.BytesIO(data))
    pages = []
    for n, slide in enumerate(deck.slides, 1):
        parts = []
        title = slide.shapes.title.text.strip() if slide.shapes.title is not None and slide.shapes.title.has_text_frame else ""
        parts.append(f"<h2>{escape(title) if title else f'Slide {n}'}</h2>")
        for shape in slide.shapes:
            if shape == slide.shapes.title:
                continue
            if getattr(shape, "has_table", False) and shape.has_table:
                parts.append(_table([[c.text for c in row.cells] for row in shape.table.rows]))
            elif shape.has_text_frame:
                for para in shape.text_frame.paragraphs:
                    text = "".join(r.text for r in para.runs).strip()
                    if text:
                        indent = min(para.level, 4)
                        parts.append(f'<p class="li" style="margin-left:{indent * 1.25}em">• {escape(text)}</p>')
            elif shape.shape_type == 13:   # picture
                parts.append('<p class="muted">[Picture]</p>')
        if slide.has_notes_slide and slide.notes_slide.notes_text_frame is not None:
            notes = slide.notes_slide.notes_text_frame.text.strip()
            if notes:
                parts.append(f'<p class="notes"><strong>Notes:</strong> {escape(notes)}</p>')
        pages.append("".join(parts))
    return pages or ['<p class="muted">This presentation has no slides.</p>']


def _xlsx_pages(data: bytes):
    import openpyxl
    book = openpyxl.load_workbook(io.BytesIO(data), read_only=True, data_only=True)
    pages = []
    try:
        for sheet in book.worksheets:
            rows, total = [], 0
            for row in sheet.iter_rows(values_only=True):
                total += 1
                if len(rows) <= MAX_TABLE_ROWS:
                    rows.append(row)
            while rows and all(v is None for v in rows[-1]):
                rows.pop()
            pages.append(f"<h2>{escape(sheet.title)}</h2>" + _table(rows, total))
    finally:
        book.close()
    return pages or ['<p class="muted">This workbook has no sheets.</p>']


def _delimited_page(data: bytes, sep: str):
    text = _decode(data)
    rows, total = [], 0
    for row in csv.reader(io.StringIO(text), delimiter=sep):
        total += 1
        if len(rows) <= MAX_TABLE_ROWS:
            rows.append(row)
    return [_table(rows, total)]


def describe(data: bytes, filename: str) -> dict:
    """What the viewer shows: {"kind": "pdf", "pages": [[w, h], ...]}, {"kind": "image"},
    or {"kind": "html", "pages": ["<html>", ...]}."""
    ext = os.path.splitext(filename.lower())[1]
    if ext == ".pdf":
        return {"kind": "pdf", "pages": _pdf_sizes(data)}
    if ext in IMAGE_EXTS:
        return {"kind": "image", "pages": [None]}
    if ext == ".docx":
        pages = _docx_pages(data)
    elif ext == ".pptx":
        pages = _pptx_pages(data)
    elif ext == ".xlsx":
        pages = _xlsx_pages(data)
    elif ext == ".csv":
        pages = _delimited_page(data, ",")
    elif ext == ".tsv":
        pages = _delimited_page(data, "\t")
    else:
        if b"\x00" in data[:8192]:
            raise ValueError("This file can't be shown as text.")
        pages = [f'<pre class="text">{escape(_decode(data))}</pre>']
    return {"kind": "html", "pages": pages}
