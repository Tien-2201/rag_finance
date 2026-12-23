from collections import Counter
import math
import re
from functools import lru_cache

import chromadb
from chromadb.config import Settings

from config import CHROMA_DIR
from services.chunking import Chunk
from utils.financial_terms import expand_query

STOP_WORDS = set("what are the is of in and to a an for on about explain compare based using uploaded documents tell me how does do main report reports có của những trong là bao nhiêu các được về và một cho theo năm nào gì".split())


def terms(text: str) -> list[str]:
    words = [w for w in re.findall(r"[^\W_]+", text.lower(), re.UNICODE) if w not in STOP_WORDS]
    return words + [f"{a}_{b}" for a, b in zip(words, words[1:])]


@lru_cache(maxsize=64)
def query_phrases(question: str) -> tuple[tuple[str, int], ...]:
    words = re.findall(r"[^\W_]+", question.lower())
    phrases = []
    for width in (2, 3, 4):
        for start in range(len(words) - width + 1):
            phrase = words[start:start + width]
            if not all(w in STOP_WORDS or w.isdigit() for w in phrase):
                phrases.append((" ".join(phrase), width))
    return tuple(phrases)


def numeric_phrase_bonus(question: str, text: str) -> float:
    normalized = " ".join(re.findall(r"[^\W_]+", text.lower()))
    best = 0
    heading_bonus = 0.0
    for phrase, width in query_phrases(question):
        pos = normalized.find(phrase)
        if pos >= 0 and any(c.isdigit() for c in normalized[pos + len(phrase):pos + len(phrase) + 70]):
            best = max(best, width)
        upper = phrase.upper()
        pos = text.find(upper)
        if pos >= 0:
            if any(c.isdigit() for c in text[pos + len(upper):pos + len(upper) + 40]):
                heading_bonus = max(heading_bonus, 0.25)
            elif width >= 3:
                heading_bonus = max(heading_bonus, 0.15)
    return 0.05 * best + heading_bonus


class VectorStore:
    def __init__(self, path=CHROMA_DIR):
        self.client = chromadb.PersistentClient(path=str(path), settings=Settings(anonymized_telemetry=False))
        self.collection = self.client.get_or_create_collection(
            "financial_chunks_v2", embedding_function=None,
            configuration={"hnsw": {"space": "cosine"}},
        )

    def documents(self) -> list[dict]:
        counts = Counter()
        names = {}
        offset = 0
        while True:
            rows = self.collection.get(limit=1000, offset=offset, include=["metadatas"])
            if not rows["ids"]:
                break
            for meta in rows["metadatas"]:
                key = meta["document_id"]
                counts[key] += 1
                names[key] = meta["filename"]
            offset += len(rows["ids"])
        return [{"document_id": key, "filename": names[key], "chunks": n}
                for key, n in sorted(counts.items(), key=lambda item: names[item[0]].lower())]

    def contains(self, doc_id: str) -> bool:
        return bool(self.collection.get(where={"document_id": doc_id}, limit=1, include=[])["ids"])

    def named_documents(self, question: str, allowed: list[str] | None = None) -> list[str]:
        names = [w.casefold() for w in re.findall(r"[^\W_]+", question)
                 if len(w) >= 4 and any(c.isupper() for c in w) and w.lower() not in STOP_WORDS]
        if not names:
            return []
        first = self.collection.get(where={"chunk_id": {"$in": ["1", "2", "3"]}}, include=["documents", "metadatas"])
        return list(dict.fromkeys(m["document_id"] for text, m in zip(first["documents"], first["metadatas"])
                if (allowed is None or m["document_id"] in allowed)
                and any(name in text.casefold() or name in m["filename"].casefold() for name in names)))

    def add(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        if len(chunks) != len(embeddings) or not chunks:
            raise ValueError("Chunk và embedding không khớp.")
        if self.contains(chunks[0].metadata["document_id"]):
            raise ValueError("Tài liệu đã tồn tại.")
        try:
            for start in range(0, len(chunks), 128):
                batch = chunks[start:start + 128]
                self.collection.add(ids=[c.id for c in batch], documents=[c.text for c in batch],
                                    metadatas=[c.metadata for c in batch],
                                    embeddings=embeddings[start:start + 128])
        except Exception:
            self.delete(chunks[0].metadata["document_id"])
            raise

    def delete(self, doc_id: str) -> None:
        self.collection.delete(where={"document_id": doc_id})

    def search(self, embedding: list[float], k: int, doc_ids: list[str] | None = None) -> list[dict]:
        if doc_ids == []:
            return []
        where = None
        if doc_ids:
            where = {"document_id": {"$in": doc_ids}}
        if not self.collection.count():
            return []
        result = self.collection.query(query_embeddings=[embedding], n_results=k, where=where,
                                       include=["documents", "metadatas", "distances"])
        return [{"id": i, "text": t, "metadata": m, "distance": float(d)}
                for i, t, m, d in zip(result["ids"][0], result["documents"][0],
                                       result["metadatas"][0], result["distances"][0])]

    def search_hybrid(self, question: str, embedding: list[float], k: int,
                      doc_ids: list[str] | None, max_distance: float) -> list[dict]:
        """Combine cosine retrieval with local lexical candidates for names and figures."""
        if doc_ids == [] or not self.collection.count():
            return []
        where = {"document_id": {"$in": doc_ids}} if doc_ids else None
        lexical_question = expand_query(question)
        query_terms = set(terms(lexical_question))
        records = []
        offset = 0
        while query_terms:
            batch = self.collection.get(where=where, limit=1000, offset=offset,
                                        include=["documents", "metadatas"])
            if not batch["ids"]:
                break
            records.extend((i, t, m, Counter(terms(t))) for i, t, m in
                           zip(batch["ids"], batch["documents"], batch["metadatas"]))
            offset += len(batch["ids"])
        frequencies = Counter(term for _, _, _, counts in records for term in query_terms if term in counts)
        avg_length = sum(sum(c.values()) for _, _, _, c in records) / max(1, len(records))
        scores = {}
        for ident, _, _, counts in records:
            length = sum(counts.values())
            score = 0.0
            for term in query_terms:
                frequency = counts[term]
                if frequency:
                    idf = math.log(1 + (len(records) - frequencies[term] + 0.5) / (frequencies[term] + 0.5))
                    score += idf * frequency * 2.2 / (frequency + 1.2 * (0.25 + 0.75 * length / max(avg_length, 1)))
            if score:
                scores[ident] = score
        candidates = {r["id"]: r for r in self.search(embedding, max(40, k * 4), doc_ids)}
        bonuses = {ident: numeric_phrase_bonus(lexical_question, text) for ident, text, _, _ in records}
        lexical_ids = sorted(scores, key=lambda ident: scores[ident] + 20 * bonuses[ident],
                             reverse=True)[:max(40, k * 4)]
        missing = [i for i in lexical_ids if i not in candidates]
        if missing:
            batch = self.collection.get(ids=missing, include=["documents", "metadatas", "embeddings"])
            for ident, text, meta, vector in zip(batch["ids"], batch["documents"], batch["metadatas"], batch["embeddings"]):
                norm = math.sqrt(sum(float(v) ** 2 for v in vector))
                qnorm = math.sqrt(sum(v * v for v in embedding))
                similarity = sum(float(a) * b for a, b in zip(vector, embedding)) / max(norm * qnorm, 1e-12)
                candidates[ident] = {"id": ident, "text": text, "metadata": meta, "distance": 1 - similarity}
        peak = max(scores.values(), default=1)
        ranked = []
        for ident, row in candidates.items():
            if row["distance"] <= max_distance:
                lexical = scores.get(ident, 0) / peak
                row["rank_score"] = (0.55 * (1 - row["distance"]) + 0.45 * lexical
                                     + bonuses.get(ident, 0))
                ranked.append(row)
        return sorted(ranked, key=lambda row: row["rank_score"], reverse=True)[:k]
