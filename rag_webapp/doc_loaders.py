from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader

try:
    from docx import Document as DocxDocument  # python-docx
    _DOCX_AVAILABLE = True
except ImportError:
    _DOCX_AVAILABLE = False

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class LoadedDoc:
    source_path: str
    page: int | None
    text: str


def load_path(path: str) -> list[LoadedDoc]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(path)

    if p.is_dir():
        docs: list[LoadedDoc] = []
        for child in sorted(p.rglob("*")):
            if child.is_file():
                docs.extend(load_file(child))
        return docs

    return load_file(p)


def _readable(text: str) -> str:
    """Drop control characters; return "" if no letters or digits remain.

    PDFs whose fonts have no Unicode mapping extract as runs of control bytes.
    Indexing those adds chunks that can never match a query.
    """
    cleaned = "".join(ch for ch in text if ch.isprintable() or ch.isspace())
    return cleaned if any(ch.isalnum() for ch in cleaned) else ""


def load_file(p: Path) -> list[LoadedDoc]:
    """Load one file, keeping only readable text. Never raises for a bad file:
    one corrupt or encrypted document must not abort ingestion of the library."""
    try:
        raw = _extract(p)
    except Exception:  # noqa: BLE001
        logger.exception("Skipping unreadable file: %s", p)
        return []
    docs = [LoadedDoc(d.source_path, d.page, t) for d in raw if (t := _readable(d.text))]
    if raw and not docs:
        logger.warning("Skipping %s: no readable text (scanned or broken text layer; needs OCR)", p)
    elif len(docs) < len(raw):
        logger.warning("%s: skipped %d of %d pages with no readable text", p, len(raw) - len(docs), len(raw))
    return docs


def _extract(p: Path) -> list[LoadedDoc]:
    ext = p.suffix.lower()
    if ext in {".txt", ".md"}:
        return [LoadedDoc(source_path=str(p), page=None, text=p.read_text(encoding="utf-8", errors="ignore"))]
    if ext == ".pdf":
        reader = PdfReader(str(p))
        out: list[LoadedDoc] = []
        for i, page in enumerate(reader.pages):
            out.append(LoadedDoc(source_path=str(p), page=i + 1, text=page.extract_text() or ""))
        return out
    if ext == ".docx" and _DOCX_AVAILABLE:
        doc = DocxDocument(str(p))
        paragraphs = [para.text for para in doc.paragraphs if para.text.strip()]
        return [LoadedDoc(source_path=str(p), page=None, text="\n".join(paragraphs))]

    return []

