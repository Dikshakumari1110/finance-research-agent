"""Turn uploaded files into clean text while remembering page boundaries."""

from __future__ import annotations

import bisect
import io
import re
from dataclasses import dataclass, field
from pathlib import Path

from pypdf import PdfReader
from pypdf.errors import PdfReadError

from finance_agent.exceptions import DocumentProcessingError

SUPPORTED_EXTENSIONS = frozenset({".pdf", ".txt", ".md", ".markdown"})

_MULTI_BLANK_LINES = re.compile(r"\n{3,}")
_TRAILING_SPACES = re.compile(r"[ \t]+\n")
_HYPHEN_LINEBREAK = re.compile(r"(\w)-\n(\w)")


@dataclass(frozen=True)
class LoadedDocument:
    """Normalised document text plus page offsets (for PDFs)."""

    text: str
    page_starts: list[int] = field(default_factory=list)

    @property
    def page_count(self) -> int | None:
        return len(self.page_starts) or None

    def page_for_offset(self, offset: int) -> int | None:
        """Return the 1-based page containing character ``offset``."""
        if not self.page_starts:
            return None
        return max(bisect.bisect_right(self.page_starts, offset), 1)


def clean_text(text: str) -> str:
    """Normalise whitespace and repair words hyphenated across line breaks."""
    text = text.replace("\x00", "").replace("\r\n", "\n").replace("\r", "\n")
    text = _HYPHEN_LINEBREAK.sub(r"\1\2", text)
    text = _TRAILING_SPACES.sub("\n", text)
    text = _MULTI_BLANK_LINES.sub("\n\n", text)
    return text.strip()


def load_bytes(content: bytes, filename: str) -> LoadedDocument:
    """Parse raw file bytes according to the file extension.

    Raises:
        DocumentProcessingError: for unsupported, encrypted, corrupt or empty files.
    """
    extension = Path(filename).suffix.lower()
    if extension not in SUPPORTED_EXTENSIONS:
        raise DocumentProcessingError(
            f"Unsupported file type '{extension or 'unknown'}'",
            details={"supported": sorted(SUPPORTED_EXTENSIONS)},
        )
    document = _load_pdf(content) if extension == ".pdf" else _load_text(content)
    if len(document.text) < 20:
        raise DocumentProcessingError(
            "No extractable text found. Scanned PDFs need OCR before ingestion.",
            details={"filename": filename},
        )
    return document


def load_path(path: Path) -> LoadedDocument:
    """Load a document from disk."""
    if not path.is_file():
        raise DocumentProcessingError(f"File not found: {path}")
    return load_bytes(path.read_bytes(), path.name)


def _load_pdf(content: bytes) -> LoadedDocument:
    try:
        reader = PdfReader(io.BytesIO(content))
        if reader.is_encrypted:
            raise DocumentProcessingError("Encrypted PDFs are not supported")
        page_texts = [clean_text(page.extract_text() or "") for page in reader.pages]
    except DocumentProcessingError:
        raise
    except (PdfReadError, ValueError, OSError) as exc:
        raise DocumentProcessingError(f"Could not read PDF: {exc}") from exc

    parts: list[str] = []
    page_starts: list[int] = []
    cursor = 0
    for page_text in page_texts:
        page_starts.append(cursor)
        parts.append(page_text)
        cursor += len(page_text) + 2  # account for the "\n\n" joiner
    return LoadedDocument(text="\n\n".join(parts).strip(), page_starts=page_starts)


def _load_text(content: bytes) -> LoadedDocument:
    for encoding in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            return LoadedDocument(text=clean_text(content.decode(encoding)))
        except UnicodeDecodeError:
            continue
    raise DocumentProcessingError("Could not decode text file")  # pragma: no cover
