from unittest.mock import patch
from pathlib import Path
from unittest.mock import MagicMock

from streamlit.testing.v1 import AppTest


def test_app_initial_state():
    with patch("services.vector_store.VectorStore") as store:
        store.return_value.documents.return_value = []
        app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=20).run()
        assert not app.exception
        assert app.title[0].value == "Financial RAG Assistant"
        app.selectbox[0].select("English").run()
        assert not app.exception


def test_upload_and_chat():
    import streamlit as st
    st.cache_resource.clear()
    try:
        with patch("services.vector_store.VectorStore") as store, patch("services.rag_pipeline.RAGPipeline") as pipeline:
            store.return_value.documents.return_value = [
                {"document_id": "abc", "filename": "test.txt", "chunks": 1}]
            pipeline.return_value.ingest.return_value = 1
            pipeline.return_value.ask.return_value = {
                "answer": "Mock answer [S1]", "sources": [], "retrieved": []}
            app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=20).run()
            app.file_uploader[0].upload("test.txt", b"Test passage").run()
            next(b for b in app.button if b.label == "Nạp tài liệu").click().run()
            pipeline.return_value.ingest.assert_called_once_with("test.txt", b"Test passage")
            app.chat_input[0].set_value("What is in the report?").run()
            assert not app.exception
            assert app.session_state["messages"][-1]["content"] == "Mock answer [S1]"
    finally:
        st.cache_resource.clear()
