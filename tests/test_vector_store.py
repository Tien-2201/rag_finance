import pytest

from services.chunking import make_chunks
from services.document_processor import Page
from services.vector_store import VectorStore


def test_persistence_filter_duplicate_delete(tmp_path):
    store = VectorStore(tmp_path / "db")
    a = make_chunks([Page("Assets", 1)], "a", "a.pdf", "pdf")
    b = make_chunks([Page("Risk", 1)], "b", "b.pdf", "pdf")
    store.add(a, [[1.0, 0.0]])
    store.add(b, [[0.0, 1.0]])
    assert len(store.documents()) == 2
    with pytest.raises(ValueError, match="tồn tại"):
        store.add(a, [[1.0, 0.0]])
    reopened = VectorStore(tmp_path / "db")
    assert reopened.search([1.0, 0.0], 5)[0]["metadata"]["document_id"] == "a"
    assert reopened.search([1.0, 0.0], 5, ["b"])[0]["metadata"]["document_id"] == "b"
    reopened.delete("a")
    assert not reopened.contains("a") and reopened.contains("b")
