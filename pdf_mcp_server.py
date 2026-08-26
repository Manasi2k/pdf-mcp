"""
Simple MCP server for analyzing PDF content: text, tables, images, and graphs.

Setup:
    pip install mcp pdfplumber pymupdf

Run:
    python pdf_mcp_server.py

Then point your MCP client (e.g. Claude Desktop config) at this script.
Set PDF_DIR env var to the folder containing your PDFs, or edit the default below.
"""

import os
import re
import base64
from fastmcp import FastMCP
import pdfplumber
import fitz  # PyMuPDF

mcp = FastMCP("pdf-analyzer")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PDF_DIR = os.environ.get("PDF_DIR", os.path.join(BASE_DIR, "all_pdfs"))


@mcp.tool()
def list_pdfs() -> list[str]:
    """List all PDF files available in the configured directory."""
    if not os.path.isdir(PDF_DIR):
        return []
    return [f for f in os.listdir(PDF_DIR) if f.lower().endswith(".pdf")]


@mcp.tool()
def extract_text(filename: str, page_range: str = "") -> str:
    """
    Extract raw text from a PDF, page by page.
    page_range: optional, e.g. '1-3' or '2'. Leave empty for all pages.
    """
    path = os.path.join(PDF_DIR, filename)
    parts = []
    with pdfplumber.open(path) as pdf:
        pages = pdf.pages
        if page_range:
            start_s, _, end_s = page_range.partition("-")
            start = int(start_s) - 1
            end = int(end_s) - 1 if end_s else start
            pages = pdf.pages[start:end + 1]
        for i, page in enumerate(pages):
            parts.append(f"--- Page {i + 1} ---\n{page.extract_text() or '(no text found)'}")
    return "\n\n".join(parts)


@mcp.tool()
def extract_tables(filename: str) -> list[dict]:
    """
    Extract all gridded tables from a PDF as structured row data, tagged by
    page. NOTE: this only catches tables with visible/implied grid lines.
    Borderless, whitespace-aligned tables (common in report templates) won't
    be detected here and will come back as 'no_grid_detected' for that page —
    for those, fall back to extract_text (whitespace often preserves column
    alignment) or render_page_as_image (visually read it instead).
    """
    path = os.path.join(PDF_DIR, filename)
    results = []
    with pdfplumber.open(path) as pdf:
        for page_num, page in enumerate(pdf.pages, start=1):
            tables = page.extract_tables()
            if not tables:
                results.append({"page": page_num, "status": "no_grid_detected"})
                continue
            for t_idx, table in enumerate(tables):
                results.append({"page": page_num, "table_index": t_idx, "rows": table})
    return results


@mcp.tool()
def extract_images(filename: str, max_images: int = 10) -> list[dict]:
    """
    Extract embedded raster images from a PDF as base64 PNG/JPEG data.
    Good for photos/scanned figures. For charts/graphs drawn as vectors,
    use render_page_as_image instead.
    """
    path = os.path.join(PDF_DIR, filename)
    doc = fitz.open(path)
    images = []
    for page_index in range(len(doc)):
        if len(images) >= max_images:
            break
        page = doc[page_index]
        for img_index, img in enumerate(page.get_images(full=True)):
            if len(images) >= max_images:
                break
            xref = img[0]
            base_image = doc.extract_image(xref)
            b64 = base64.b64encode(base_image["image"]).decode("utf-8")
            images.append({
                "page": page_index + 1,
                "index": img_index,
                "format": base_image["ext"],
                "base64": b64,
            })
    doc.close()
    return images


@mcp.tool()
def render_page_as_image(filename: str, page_number: int, dpi: int = 150) -> dict:
    """
    Render an entire PDF page as a PNG image. Use this for graphs/charts
    that are drawn as vectors rather than embedded images — this captures
    everything visually so it can be interpreted by a vision-capable model.
    """
    path = os.path.join(PDF_DIR, filename)
    doc = fitz.open(path)
    page = doc[page_number - 1]
    pix = page.get_pixmap(dpi=dpi)
    b64 = base64.b64encode(pix.tobytes("png")).decode("utf-8")
    doc.close()
    return {"page": page_number, "format": "png", "base64": b64}


@mcp.tool()
def extract_key_value_pairs(filename: str, page_range: str = "") -> list[dict]:
    """
    Extract clean 'Label : value' fields from a PDF (e.g. 'Project : abc',
    'Engine Frame : xyz'). Built for template-style reports where the front
    page/summary lists fixed labels with changing values. Returns each match
    tagged with its page number. Tables and free-flowing sentences (e.g. the
    RESULTS narrative section) won't be caught by this — use extract_text for
    those instead.
    """
    path = os.path.join(PDF_DIR, filename)
    pattern = re.compile(r"^([A-Za-z][A-Za-z0-9 ./%°()\-]{2,60}?)\s*:\s*(.+)$")
    results = []
    with pdfplumber.open(path) as pdf:
        pages = pdf.pages
        if page_range:
            start_s, _, end_s = page_range.partition("-")
            start = int(start_s) - 1
            end = int(end_s) - 1 if end_s else start
            pages = pdf.pages[start:end + 1]
        for i, page in enumerate(pages):
            page_num = (pages.index(page) if page_range else i) + 1
            text = page.extract_text() or ""
            for line in text.split("\n"):
                m = pattern.match(line.strip())
                if m:
                    label, value = m.group(1).strip(), m.group(2).strip()
                    if value:
                        results.append({"page": page_num, "label": label, "value": value})
    return results


@mcp.tool()
def search_pdfs(query: str, case_sensitive: bool = False, context_chars: int = 150) -> list[dict]:
    """
    Full-text search across ALL PDFs in the configured folder. Use this when
    the user asks a question but doesn't know which file (or page) has the
    answer. Returns every match with filename, page number, and a text
    snippet around the match so you can see the context before deciding
    which file/page to dig into further with extract_text or extract_tables.
    """
    results = []
    search_query = query if case_sensitive else query.lower()

    for filename in list_pdfs():
        path = os.path.join(PDF_DIR, filename)
        try:
            with pdfplumber.open(path) as pdf:
                for page_num, page in enumerate(pdf.pages, start=1):
                    text = page.extract_text() or ""
                    haystack = text if case_sensitive else text.lower()

                    start = 0
                    while True:
                        idx = haystack.find(search_query, start)
                        if idx == -1:
                            break
                        snippet_start = max(0, idx - context_chars)
                        snippet_end = min(len(text), idx + len(query) + context_chars)
                        snippet = text[snippet_start:snippet_end].strip()
                        results.append({
                            "filename": filename,
                            "page": page_num,
                            "snippet": f"...{snippet}...",
                        })
                        start = idx + len(search_query)
        except Exception as e:
            results.append({"filename": filename, "page": None, "error": str(e)})

    return results


@mcp.tool()
def get_pdf_overview(filename: str) -> dict:
    """
    Quick summary of a PDF: page count, whether it has tables, and how many
    embedded images each page has. Useful first call before deciding what to extract.
    """
    path = os.path.join(PDF_DIR, filename)
    overview = {"filename": filename, "pages": []}
    with pdfplumber.open(path) as pdf:
        doc = fitz.open(path)
        for i, page in enumerate(pdf.pages):
            overview["pages"].append({
                "page": i + 1,
                "has_text": bool(page.extract_text()),
                "table_count": len(page.extract_tables()),
                "image_count": len(doc[i].get_images(full=True)),
            })
        doc.close()
    return overview


if __name__ == "__main__":
    mcp.run( transport="http",
        host="0.0.0.0",
        port=8000,)