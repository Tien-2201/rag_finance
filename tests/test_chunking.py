import pytest

from services.chunking import make_chunks, split_text
from services.document_processor import Page


def test_overlap_and_coverage():
    text = "".join(chr(65 + i % 26) for i in range(2100))
    parts = split_text(text, 900, 150)
    assert all(len(p) <= 900 for p in parts)
    assert parts[0][-150:] == parts[1][:150]
    assert parts[0] + "".join(p[150:] for p in parts[1:]) == text


def test_metadata_and_numbers():
    chunks = make_chunks([Page("TOTAL ASSETS\nUSD 1,234 in 2024", 7)], "abc", "report.pdf", "pdf")
    meta = chunks[0].metadata
    assert meta["document_id"] == "abc" and meta["chunk_id"] == "1"
    assert meta["filename"] == "report.pdf" and meta["page"] == 7
    assert meta["section"] == "TOTAL ASSETS" and "1,234" in chunks[0].text


def test_invalid_overlap():
    with pytest.raises(ValueError):
        split_text("abc", 10, 10)
