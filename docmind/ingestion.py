"""Document text extraction (PDF, Markdown, TXT) and overlapping chunker."""

from __future__ import annotations

import re
from pathlib import Path


def extract_text_from_file(path: Path) -> list[tuple[int, str]]:
    """Return a list of (page_number, text) tuples for a supported file."""
    resolved = path.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Document not found: {resolved}")

    suffix = resolved.suffix.lower()
    if suffix == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(str(resolved))
        pages: list[tuple[int, str]] = []
        for idx, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                pages.append((idx, text))
        return pages

    if suffix in {".md", ".txt", ".rst"}:
        content = resolved.read_text(encoding="utf-8", errors="replace").strip()
        return [(1, content)] if content else []

    raise ValueError(f"Unsupported document extension: {suffix}")


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 80) -> list[str]:
    """Split text into overlapping chunks while respecting paragraph/sentence boundaries."""
    cleaned = re.sub(r"\r\n?", "\n", text).strip()
    if not cleaned:
        return []
    if chunk_size <= overlap:
        raise ValueError("chunk_size must be greater than overlap")

    paragraphs = [p.strip() for p in re.split(r"\n{2,}", cleaned) if p.strip()]
    units: list[str] = []
    for para in paragraphs:
        if len(para) <= chunk_size:
            units.append(para)
        else:
            sentences = re.split(r"(?<=[.!?])\s+", para)
            units.extend(s.strip() for s in sentences if s.strip())

    chunks: list[str] = []
    current = ""
    for unit in units:
        candidate = f"{current}\n\n{unit}".strip() if current else unit
        if len(candidate) <= chunk_size:
            current = candidate
            continue

        if current:
            chunks.append(current)
            tail = current[-overlap:].strip() if overlap > 0 else ""
            current = f"{tail} {unit}".strip() if tail and len(tail) + len(unit) + 1 <= chunk_size else unit
        else:
            # Fallback hard-split for single oversized token/sentence
            step = chunk_size - overlap
            for start in range(0, len(unit), step):
                part = unit[start : start + chunk_size].strip()
                if part:
                    chunks.append(part)
            current = ""

    if current:
        chunks.append(current)
    return chunks
