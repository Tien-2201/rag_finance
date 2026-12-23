from pathlib import Path

from services.chunking import make_chunks
from services.document_processor import extract_document
from services.llm_service import LLMError, build_context
from utils.file_utils import document_id, validate_file
from utils.language_utils import answer_language


class RAGPipeline:
    def __init__(self, embedder, store, retrieval, llm):
        self.embedder = embedder
        self.store = store
        self.retrieval = retrieval
        self.llm = llm

    def ingest(self, filename: str, data: bytes) -> int:
        suffix = validate_file(filename, data)
        doc_id = document_id(data)
        if self.store.contains(doc_id):
            raise ValueError("Tài liệu trùng lặp đã có trong cơ sở dữ liệu.")
        pages = extract_document(filename, data)
        chunks = make_chunks(pages, doc_id, Path(filename).name, suffix.lstrip("."))
        vectors = self.embedder.embed([c.text for c in chunks])
        self.store.add(chunks, vectors)
        return len(chunks)

    def ask(self, question: str, mode: str, k: int = 5, doc_ids=None, max_distance=0.65):
        lang = answer_language(question, mode)
        rows = self.retrieval.retrieve(question, k, doc_ids, max_distance)
        if not rows:
            message = ("Không tìm thấy đủ dữ liệu liên quan trong tài liệu." if lang == "vi"
                       else "I could not find sufficient relevant information in the documents.")
            return {"answer": message, "sources": [], "retrieved": [], "language": lang}
        result = {"sources": [], "retrieved": rows, "language": lang, "context": build_context(rows)}
        try:
            result["answer"], result["sources"] = self.llm.answer(question, rows, lang)
        except LLMError as exc:
            # Vẫn giữ kết quả truy xuất để người dùng xem được khi bước sinh câu trả lời lỗi.
            result["answer"], result["error"] = str(exc), True
        return result
