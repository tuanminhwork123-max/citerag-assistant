"""Page-preserving PDF, Markdown, and plain-text document ingestion and chunking."""

from __future__ import annotations

import io
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path

from pypdf import PdfReader

from app.models import DocumentChunk, DocumentInfo
from app.retriever import MAX_TOTAL_CHUNKS, tokenize_for_bm25

ALLOWED_EXTENSIONS: set[str] = {".pdf", ".md", ".txt"}
MAX_FILE_SIZE_BYTES: int = 10 * 1024 * 1024  # 10 MB
MAX_PDF_PAGES: int = 100
MAX_CHUNKS_PER_DOCUMENT: int = MAX_TOTAL_CHUNKS

DEFAULT_CHUNK_SIZE: int = 550
DEFAULT_CHUNK_OVERLAP: int = 100

_PAGE_BANNER_LINE_RE = re.compile(r"^[^.!?\n]*\|\s*Page\s+\d+(?:\s+of\s+\d+)?\s*$")


def validate_filename(filename: str) -> tuple[str, str]:
    """Sanitize and validate an uploaded filename and its extension."""
    safe_name = Path(filename or "").name.strip()
    if not safe_name:
        raise ValueError("Uploaded file must include a filename.")

    ext = Path(safe_name).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        allowed_str = ", ".join(sorted(ALLOWED_EXTENSIONS))
        raise ValueError(f"Unsupported file type '{ext or 'none'}'. Allowed: {allowed_str}.")
    return safe_name, ext


def _clean_page_text(raw_text: str) -> str:
    """Normalize extracted text while keeping paragraph breaks and fenced code blocks intact."""
    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [line.strip() for line in text.split("\n")]
    paragraphs: list[str] = []
    buffer: list[str] = []
    in_code_block = False

    for line in lines:
        if line.startswith("```"):
            if not in_code_block:
                if buffer:
                    paragraphs.append(" ".join(buffer))
                    buffer = []
                in_code_block = True
                buffer.append(line)
            else:
                buffer.append(line)
                paragraphs.append("\n".join(buffer))
                buffer = []
                in_code_block = False
            continue

        if in_code_block:
            buffer.append(line)
            continue

        if not line:
            if buffer:
                paragraphs.append(" ".join(buffer))
                buffer = []
            continue

        # Start a new paragraph on markdown headings, section headers, or page banners
        is_standalone = (
            line.startswith("#")
            or bool(re.match(r"^Section\s+\d+\b", line))
            or bool(_PAGE_BANNER_LINE_RE.match(line))
        )
        if is_standalone and buffer:
            paragraphs.append(" ".join(buffer))
            buffer = []

        buffer.append(line)

        if is_standalone:
            paragraphs.append(" ".join(buffer))
            buffer = []

    if buffer:
        paragraphs.append("\n".join(buffer) if in_code_block else " ".join(buffer))

    cleaned = "\n\n".join(
        p if p.startswith("```") else re.sub(r"[ \t]+", " ", p).strip()
        for p in paragraphs
        if p.strip()
    )
    return cleaned.strip()


def _split_into_sentences(text: str) -> list[str]:
    """Split text into clean sentence units while preserving markdown/section headings."""
    segments: list[str] = []
    for paragraph in [p.strip() for p in text.split("\n\n") if p.strip()]:
        if paragraph.startswith(("#", "```")) or re.match(r"^Section\s+\d+\b", paragraph):
            segments.append(paragraph)
            continue
        parts = re.split(r"(?<=[.!?])\s+", paragraph)
        for part in parts:
            part = part.strip()
            if not part:
                continue
            if len(part) <= DEFAULT_CHUNK_SIZE:
                segments.append(part)
            else:
                words = part.split()
                current: list[str] = []
                curr_len = 0
                for word in words:
                    if curr_len + len(word) + 1 > DEFAULT_CHUNK_SIZE and current:
                        segments.append(" ".join(current))
                        current = [word]
                        curr_len = len(word)
                    else:
                        current.append(word)
                        curr_len += len(word) + 1
                if current:
                    segments.append(" ".join(current))
    return segments


def _chunk_text(
    text: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[str]:
    """Split page text into overlapping sentence-boundary chunks (~550 chars, ~100 char overlap)."""
    cleaned = _clean_page_text(text)
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    units = _split_into_sentences(cleaned)
    chunks: list[str] = []
    current_units: list[str] = []
    current_len = 0

    for unit in units:
        is_md_section = unit.startswith("## ")
        addition_len = len(unit) + (2 if current_units else 0)
        if current_units and (
            current_len + addition_len > chunk_size
            or (is_md_section and current_len >= 180)
        ):
            chunks.append("\n\n".join(current_units).strip())

            # Do not bleed overlap across explicit Markdown H2 section boundaries
            if is_md_section:
                overlap_units = []
            else:
                # Carry complete trailing sentence(s) whose combined size stays near overlap
                overlap_units = []
                overlap_len = 0
                for prev_unit in reversed(current_units):
                    if overlap_len >= overlap:
                        break
                    if overlap_units and overlap_len + len(prev_unit) > overlap * 2:
                        break
                    if len(prev_unit) <= chunk_size // 2:
                        overlap_units.insert(0, prev_unit)
                        overlap_len += len(prev_unit) + 2
                    else:
                        break

            current_units = overlap_units + [unit]
            current_len = sum(len(u) for u in current_units) + 2 * max(0, len(current_units) - 1)
        else:
            current_units.append(unit)
            current_len += addition_len

    if current_units:
        final_chunk = "\n\n".join(current_units).strip()
        if final_chunk and (not chunks or final_chunk != chunks[-1]):
            chunks.append(final_chunk)

    return chunks


def _extract_pdf_pages(file_bytes: bytes) -> list[tuple[int, str]]:
    """Extract 1-based (page_number, text) pairs from PDF bytes."""
    try:
        reader = PdfReader(io.BytesIO(file_bytes))
    except Exception as exc:
        raise ValueError(f"Unreadable or corrupted PDF file: {exc}") from exc

    if not reader.pages:
        raise ValueError("PDF contains no readable pages.")
    if len(reader.pages) > MAX_PDF_PAGES:
        raise ValueError(f"PDF exceeds the maximum allowed limit of {MAX_PDF_PAGES} pages.")

    pages: list[tuple[int, str]] = []
    for idx, page in enumerate(reader.pages, start=1):
        try:
            text = page.extract_text() or ""
        except Exception as exc:
            raise ValueError(f"Failed to extract text from PDF page {idx}: {exc}") from exc
        pages.append((idx, text))
    return pages


def _extract_text_pages(file_bytes: bytes) -> list[tuple[int, str]]:
    """Decode UTF-8 Markdown or plain text as page 1."""
    if b"\x00" in file_bytes:
        raise ValueError("Binary content is not supported for text/markdown files.")
    try:
        decoded = file_bytes.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError("Text or Markdown file must be valid UTF-8 encoded.") from exc
    return [(1, decoded)]


def ingest_document(file_bytes: bytes, filename: str) -> tuple[DocumentInfo, list[DocumentChunk]]:
    """Validate, extract page-preserving text, and chunk an uploaded document.

    Raises:
        ValueError: If the file is empty, exceeds 10 MB, has an unsupported
            extension, is corrupted, or yields no extractable text.
    """
    safe_name, ext = validate_filename(filename)

    if not file_bytes or len(file_bytes) == 0:
        raise ValueError("Uploaded file is empty.")

    if len(file_bytes) > MAX_FILE_SIZE_BYTES:
        raise ValueError(
            f"File exceeds maximum allowed size of {MAX_FILE_SIZE_BYTES // (1024 * 1024)} MB."
        )

    if ext == ".pdf":
        pages = _extract_pdf_pages(file_bytes)
    else:
        pages = _extract_text_pages(file_bytes)

    doc_id = uuid.uuid4().hex[:12]
    chunks: list[DocumentChunk] = []
    chunk_counter = 0

    for page_number, page_text in pages:
        page_chunks = _chunk_text(page_text)
        for chunk_text in page_chunks:
            if chunk_counter >= MAX_CHUNKS_PER_DOCUMENT:
                raise ValueError(
                    f"Document exceeds maximum allowed limit of {MAX_CHUNKS_PER_DOCUMENT} sections."
                )
            chunks.append(
                DocumentChunk(
                    chunk_id=f"{doc_id}-p{page_number}-c{chunk_counter}",
                    doc_id=doc_id,
                    filename=safe_name,
                    page_number=page_number,
                    chunk_index=chunk_counter,
                    text=chunk_text,
                )
            )
            chunk_counter += 1

    if not chunks:
        raise ValueError("No extractable text content found in uploaded document.")

    if not any(tokenize_for_bm25(c.text) for c in chunks):
        raise ValueError("Document contains no searchable text tokens.")

    doc_info = DocumentInfo(
        doc_id=doc_id,
        filename=safe_name,
        page_count=len(pages),
        chunk_count=len(chunks),
        uploaded_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
    )
    return doc_info, chunks
