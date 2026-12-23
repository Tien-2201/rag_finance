from unittest.mock import Mock

import pytest

from services.llm_service import LLMError
from services.rag_pipeline import RAGPipeline


def test_ingest_and_duplicate():
    embed, store = Mock(), Mock()
    store.contains.return_value = False
    embed.embed.return_value = [[1.0]]
    pipeline = RAGPipeline(embed, store, None, None)
    assert pipeline.ingest("a.txt", b"Assets 2024 USD 100") == 1
    chunks, vectors = store.add.call_args.args
    assert chunks[0].text == "Assets 2024 USD 100" and vectors == [[1.0]]
    store.contains.return_value = True
    with pytest.raises(ValueError, match="trùng"):
        pipeline.ingest("a.txt", b"Assets 2024 USD 100")


def test_context_and_no_results():
    retrieval, llm = Mock(), Mock()
    row = {"text": "source", "metadata": {"chunk_id": "1"}, "distance": 0.1}
    retrieval.retrieve.return_value = [row]
    llm.answer.return_value = ("Answer [S1]", [row])
    pipeline = RAGPipeline(None, None, retrieval, llm)
    assert pipeline.ask("Báo cáo?", "English")["answer"] == "Answer [S1]"
    llm.answer.assert_called_once_with("Báo cáo?", [row], "en")
    retrieval.retrieve.return_value = []
    assert not pipeline.ask("Báo cáo?", "Auto Detect")["sources"]
    assert llm.answer.call_count == 1


def test_llm_error_keeps_retrieved_passages():
    retrieval, llm = Mock(), Mock()
    row = {"text": "source", "metadata": {"chunk_id": "1"}, "distance": 0.1}
    retrieval.retrieve.return_value = [row]
    llm.answer.side_effect = LLMError("429")
    result = RAGPipeline(None, None, retrieval, llm).ask("Báo cáo?", "English")
    assert result["error"] and result["retrieved"] == [row]
