"""Opt-in integration test using the user's actual reports and local model."""
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from services.embedding_service import EmbeddingService
from services.llm_service import GroqService
from services.rag_pipeline import RAGPipeline
from services.retrieval_service import RetrievalService
from services.vector_store import VectorStore
from utils.file_utils import document_id


@pytest.mark.skipif(not (os.getenv("RAG_TEST_JPM") and os.getenv("RAG_TEST_BIDV")),
                    reason="Set report paths to run real local embedding integration")
def test_real_reports(tmp_path):
    store = VectorStore(tmp_path / "chroma")
    embedder = EmbeddingService()
    client = Mock()
    client.chat.completions.create.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="Mock response [S1]"))])
    llm = GroqService("mock", "mock", client)
    pipeline = RAGPipeline(embedder, store, RetrievalService(embedder, store), llm)
    files = [Path(os.environ["RAG_TEST_JPM"]), Path(os.environ["RAG_TEST_BIDV"])]
    for file in files:
        assert pipeline.ingest(file.name, file.read_bytes()) > 0
    jpm_id, bidv_id = [document_id(file.read_bytes()) for file in files]
    vi = pipeline.ask("Giải thích các rủi ro tín dụng trong báo cáo JPMorgan.", "Auto Detect",
                      doc_ids=[jpm_id])
    en = pipeline.ask("What are the main financial indicators of BIDV in 2024?", "Auto Detect",
                      doc_ids=[bidv_id])
    assert vi["language"] == "vi" and en["language"] == "en"
    assert vi["sources"][0]["metadata"]["document_id"] == jpm_id
    assert en["sources"][0]["metadata"]["document_id"] == bidv_id
    reopened = VectorStore(tmp_path / "chroma")
    assert reopened.contains(jpm_id) and reopened.contains(bidv_id)
    reopened.delete(jpm_id)
    assert not reopened.contains(jpm_id) and reopened.contains(bidv_id)
