from config import DEFAULT_MAX_DISTANCE
import re


class RetrievalService:
    def __init__(self, embedder, store):
        self.embedder = embedder
        self.store = store

    def retrieve(self, question: str, k: int = 5, doc_ids: list[str] | None = None,
                 max_distance: float = DEFAULT_MAX_DISTANCE) -> list[dict]:
        if not question.strip() or k < 1 or not 0 <= max_distance <= 2:
            return []
        vector = self.embedder.embed([question])[0]
        if re.search(r"\b(compare|comparison|so sánh)\b", question, re.IGNORECASE):
            named = self.store.named_documents(question, doc_ids)
            if len(named) >= 2:
                groups = [self.store.search_hybrid(question, vector, k, [doc], max_distance) for doc in named]
                return [group[i] for i in range(k) for group in groups if i < len(group)][:k]
        return self.store.search_hybrid(question, vector, k, doc_ids, max_distance)
