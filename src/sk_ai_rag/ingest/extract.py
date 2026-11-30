"""Text per page from an uploaded file: PDF (pypdf) or plain text / Markdown (one page)."""

from __future__ import annotations

import io

from pypdf import PdfReader


class UnsupportedFileError(ValueError):
    pass


def pages_of(filename: str, data: bytes) -> list[str]:
    name = filename.lower()
    if name.endswith(".pdf"):
        reader = PdfReader(io.BytesIO(data))
        return [page.extract_text() or "" for page in reader.pages]
    if name.endswith((".txt", ".md")):
        return [data.decode("utf-8", errors="replace")]
    raise UnsupportedFileError(f"{filename}: only .pdf, .txt and .md files are supported")
