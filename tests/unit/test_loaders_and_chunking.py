from __future__ import annotations

import pytest

from finance_agent.exceptions import DocumentProcessingError
from finance_agent.rag.chunking import DocumentChunker, find_headings
from finance_agent.rag.loaders import LoadedDocument, clean_text, load_bytes
from tests.fakes import ACME_NOTE, make_pdf


class TestLoaders:
    def test_text_file(self) -> None:
        document = load_bytes(ACME_NOTE.encode(), "note.md")
        assert "Acme Corporation" in document.text
        assert document.page_count is None

    def test_pdf_tracks_pages(self) -> None:
        pdf = make_pdf(["Acme revenue grew twelve percent.", "Initech margins declined sharply."])
        document = load_bytes(pdf, "report.pdf")

        assert document.page_count == 2
        assert "Acme revenue" in document.text
        second_page_offset = document.text.index("Initech")
        assert document.page_for_offset(0) == 1
        assert document.page_for_offset(second_page_offset) == 2

    def test_unsupported_extension(self) -> None:
        with pytest.raises(DocumentProcessingError, match="Unsupported"):
            load_bytes(b"data", "sheet.xlsx")

    def test_empty_document_is_rejected(self) -> None:
        with pytest.raises(DocumentProcessingError, match="No extractable text"):
            load_bytes(b"   ", "empty.txt")

    def test_corrupt_pdf_is_rejected(self) -> None:
        with pytest.raises(DocumentProcessingError):
            load_bytes(b"%PDF-1.4 not really a pdf", "broken.pdf")

    def test_latin1_fallback(self) -> None:
        document = load_bytes("Société Générale résultats annuels".encode("latin-1"), "fr.txt")
        assert "Société" in document.text

    def test_clean_text(self) -> None:
        raw = "Reve-\nnue grew   \n\n\n\nstrongly\r\n"
        assert clean_text(raw) == "Revenue grew\n\nstrongly"

    def test_page_lookup_without_pages(self) -> None:
        assert LoadedDocument(text="abc").page_for_offset(1) is None


class TestHeadings:
    def test_detects_markdown_and_sec_headings(self) -> None:
        text = (
            "# Annual Report\n\nIntro.\n\nItem 1A. Risk Factors\n\nRisks here.\n\n"
            "LIQUIDITY AND CAPITAL RESOURCES\n\nCash."
        )
        titles = [title for _, title in find_headings(text)]
        assert titles == [
            "Annual Report",
            "Item 1A. Risk Factors",
            "LIQUIDITY AND CAPITAL RESOURCES",
        ]

    def test_ignores_single_uppercase_words(self) -> None:
        assert find_headings("NOTE\n\nSome text") == []


class TestChunker:
    def test_rejects_invalid_overlap(self) -> None:
        with pytest.raises(ValueError, match="overlap"):
            DocumentChunker(chunk_size=200, chunk_overlap=200)

    def test_chunks_respect_size_and_have_offsets(self) -> None:
        text = " ".join(f"Sentence number {i} about revenue and margins." for i in range(200))
        chunks = DocumentChunker(chunk_size=300, chunk_overlap=50).split(text)

        assert len(chunks) > 5
        assert all(len(chunk.text) <= 300 for chunk in chunks)
        assert [chunk.index for chunk in chunks] == list(range(len(chunks)))
        for chunk in chunks:
            assert text[chunk.start : chunk.start + 20] == chunk.text[:20]

    def test_sections_are_assigned(self) -> None:
        chunks = DocumentChunker(chunk_size=250, chunk_overlap=30).split(ACME_NOTE)
        by_section = {chunk.section for chunk in chunks}
        assert "Risk Factors" in by_section
        risk_chunk = next(chunk for chunk in chunks if "contract manufacturer" in chunk.text)
        assert risk_chunk.section == "Risk Factors"

    def test_tiny_trailing_fragments_are_dropped(self) -> None:
        chunks = DocumentChunker(chunk_size=200, chunk_overlap=0).split("A" * 190 + "\n\nok")
        assert all(len(chunk.text) >= 40 for chunk in chunks)
