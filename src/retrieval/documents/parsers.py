"""Parse supported documents into text with source locations."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterator
from dataclasses import dataclass
from io import BytesIO
from zipfile import ZipFile


SUPPORTED_FORMATS = frozenset({".pdf", ".docx", ".txt", ".md", ".markdown"})
MAX_PDF_PAGES = 2000
MAX_EXPANDED_DOCX_BYTES = 100 * 1024 * 1024
MAX_PDF_PAGE_BYTES = 10 * 1024 * 1024
ATX_HEADING = re.compile(r"^[ ]{0,3}#{1,6}[ \t]+(.+?)\s*#*\s*$")
SETEXT_UNDERLINE = re.compile(r"^[ ]{0,3}(?:=+|-+)[ \t]*$")
FENCE = re.compile(r"^[ ]{0,3}(`{3,}|~{3,})(.*)$")


@dataclass(frozen=True)
class TextBlock:
    text: str
    page_number: int | None = None
    section: str | None = None


class DocumentParseError(ValueError):
    pass


def clean_text(text: str) -> str:
    normalized = unicodedata.normalize("NFC", text.replace("\r\n", "\n").replace("\r", "\n"))
    visible = "".join(
        c for c in normalized if c in "\n\t" or unicodedata.category(c) not in {"Cc", "Cf"}
    )
    lines = "\n".join(line.rstrip() for line in visible.splitlines())
    return re.sub(r"\n{3,}", "\n\n", lines).strip()


def _pdf(content: bytes) -> Iterator[TextBlock]:
    from pypdf import PdfReader
    from pypdf.errors import PyPdfError

    reader = PdfReader(BytesIO(content))
    if reader.is_encrypted:
        raise DocumentParseError("Encrypted PDF files require an unlocked copy.")
    if len(reader.pages) > MAX_PDF_PAGES:
        raise DocumentParseError(f"PDF exceeds the {MAX_PDF_PAGES}-page ingestion limit.")
    sections: dict[int, str] = {}
    try:
        outline = list(reversed(reader.outline))
        while outline:
            entry = outline.pop()
            if isinstance(entry, list):
                outline.extend(reversed(entry))
            else:
                index = reader.get_destination_page_number(entry)
                if index is not None and index >= 0 and entry.title.strip():
                    sections[index + 1] = entry.title
    except (PyPdfError, AttributeError, KeyError, TypeError, ValueError):
        sections.clear()
    section = None
    for number, page in enumerate(reader.pages, 1):
        stream = page.get_contents()
        # pypdf decompresses the page before extraction. Its decoder also applies its own limits.
        if stream is not None and len(stream.get_data()) > MAX_PDF_PAGE_BYTES:
            raise DocumentParseError(f"PDF page {number} exceeds the content limit.")
        section = sections.get(number, section)
        yield TextBlock(page.extract_text() or "", page_number=number, section=section)


def _sections(blocks: Iterator[tuple[str, str | None]]) -> Iterator[TextBlock]:
    section = None
    lines: list[str] = []
    for text, heading in blocks:
        if heading is not None:
            if lines:
                yield TextBlock("\n\n".join(lines), section=section)
            section, lines = heading, []
        lines.append(text)
    if lines:
        yield TextBlock("\n\n".join(lines), section=section)


def _docx(content: bytes) -> Iterator[TextBlock]:
    from docx import Document
    from docx.text.paragraph import Paragraph

    with ZipFile(BytesIO(content)) as archive:
        if sum(entry.file_size for entry in archive.infolist()) > MAX_EXPANDED_DOCX_BYTES:
            raise DocumentParseError("DOCX exceeds the expanded size limit.")

    def blocks() -> Iterator[tuple[str, str | None]]:
        for block in Document(BytesIO(content)).iter_inner_content():
            if isinstance(block, Paragraph):
                style = block.style.name if block.style else ""
                text = block.text.strip()
                yield text, text if text and (style.startswith("Heading ") or style == "Title") else None
            else:
                for row in block.rows:
                    yield " | ".join(cell.text.strip() for cell in row.cells), None

    yield from _sections(blocks())


def _markdown(content: bytes) -> Iterator[TextBlock]:
    lines = content.decode("utf-8-sig").splitlines()
    section = None
    body: list[str] = []
    fence = ""
    i = 0
    while i < len(lines):
        line = lines[i]
        marker = FENCE.match(line)
        heading = None
        if marker:
            if not fence:
                fence = marker[1]
            elif marker[1][0] == fence[0] and len(marker[1]) >= len(fence) and not marker[2].strip():
                fence = ""
        elif not fence:
            atx = ATX_HEADING.match(line)
            if atx:
                heading = atx[1].strip()
            elif line.strip() and i + 1 < len(lines) and SETEXT_UNDERLINE.fullmatch(lines[i + 1]):
                heading = line.strip()
                i += 1
        if heading:
            if body:
                yield TextBlock("\n".join(body), section=section)
            section, body = heading, []
        body.append(line)
        i += 1
    if body:
        yield TextBlock("\n".join(body), section=section)


def parse_document(content: bytes, suffix: str) -> Iterator[TextBlock]:
    """Yield cleaned, nonempty blocks without guessing unavailable locations."""
    try:
        if suffix == ".pdf":
            blocks = _pdf(content)
        elif suffix == ".docx":
            blocks = _docx(content)
        elif suffix in {".md", ".markdown"}:
            blocks = _markdown(content)
        elif suffix == ".txt":
            blocks = iter((TextBlock(content.decode("utf-8-sig")),))
        else:
            raise DocumentParseError(f"Unsupported document format: {suffix}")
        found = False
        for block in blocks:
            text = clean_text(block.text)
            if text:
                found = True
                yield TextBlock(text, block.page_number, clean_text(block.section) if block.section else None)
        if not found:
            raise DocumentParseError("No extractable text was found. Scanned pages require OCR before ingestion.")
    except DocumentParseError:
        raise
    except Exception as exc:
        # Third-party parsers raise a variety of ZIP, XML, PDF, and Unicode errors.
        raise DocumentParseError(f"Could not parse {suffix}: {type(exc).__name__}.") from exc
