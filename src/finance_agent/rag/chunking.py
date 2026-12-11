"""Structure-aware document chunking.

Chunks are produced with LangChain's recursive splitter (paragraph -> line ->
sentence -> word boundaries) and then annotated with the nearest preceding
section heading. Financial filings are highly structured ("Item 1A. Risk
Factors", "Liquidity and Capital Resources"), and knowing the section makes
both retrieval and citations considerably better.
"""

from __future__ import annotations

import bisect
import re
from dataclasses import dataclass

from langchain_text_splitters import RecursiveCharacterTextSplitter

_MARKDOWN_HEADING = re.compile(r"^#{1,6}\s+(?P<title>.{2,120}?)\s*#*\s*$", re.MULTILINE)
_SEC_ITEM_HEADING = re.compile(
    r"^\s*(?P<title>item\s+\d{1,2}[a-c]?\.?\s+[^\n]{3,100})$", re.IGNORECASE | re.MULTILINE
)
_UPPERCASE_HEADING = re.compile(r"^(?P<title>[A-Z][A-Z0-9&,'()\-/ ]{3,80})$", re.MULTILINE)

_MIN_CHUNK_CHARS = 40


@dataclass(frozen=True)
class TextChunk:
    index: int
    text: str
    start: int
    section: str | None


class DocumentChunker:
    """Split text into overlapping chunks annotated with section headings."""

    def __init__(self, chunk_size: int = 1200, chunk_overlap: int = 200) -> None:
        if chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", "; ", ", ", " ", ""],
            keep_separator="end",
            add_start_index=True,
            strip_whitespace=True,
        )

    def split(self, text: str) -> list[TextChunk]:
        headings = find_headings(text)
        heading_positions = [position for position, _ in headings]

        chunks: list[TextChunk] = []
        for document in self._splitter.create_documents([text]):
            content = document.page_content.strip()
            if len(content) < _MIN_CHUNK_CHARS and chunks:
                continue
            start = int(document.metadata.get("start_index", 0))
            chunks.append(
                TextChunk(
                    index=len(chunks),
                    text=content,
                    start=start,
                    section=_section_for(start, len(content), headings, heading_positions),
                )
            )
        return chunks


def find_headings(text: str) -> list[tuple[int, str]]:
    """Return ``(offset, title)`` pairs for headings, sorted by offset."""
    found: dict[int, str] = {}
    for pattern in (_MARKDOWN_HEADING, _SEC_ITEM_HEADING, _UPPERCASE_HEADING):
        for match in pattern.finditer(text):
            title = " ".join(match.group("title").split()).rstrip(".:")
            if pattern is _UPPERCASE_HEADING and len(title.split()) < 2:
                continue  # single shouting words ("NOTE") are rarely real headings
            found.setdefault(match.start(), title)
    return sorted(found.items())


def _section_for(
    start: int,
    length: int,
    headings: list[tuple[int, str]],
    positions: list[int],
) -> str | None:
    """Heading that governs a chunk: the last one before its midpoint."""
    if not headings:
        return None
    midpoint = start + length // 2
    index = bisect.bisect_right(positions, midpoint) - 1
    return headings[index][1] if index >= 0 else None
