"""Local retrieval evaluation. No Groq calls are made."""
import argparse
import json
from pathlib import Path

from services.embedding_service import EmbeddingService
from services.rag_pipeline import RAGPipeline
from services.retrieval_service import RetrievalService
from services.vector_store import VectorStore
from utils.file_utils import document_id


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--jpm", type=Path, required=True)
    parser.add_argument("--bidv", type=Path, required=True)
    parser.add_argument("--db", type=Path, default=Path("work/evaluation-db"))
    args = parser.parse_args()
    store = VectorStore(args.db)
    embedder = EmbeddingService()
    retrieval = RetrievalService(embedder, store)
    pipeline = RAGPipeline(embedder, store, retrieval, None)
    paths = {"jpm": args.jpm, "bidv": args.bidv}
    ids = {}
    for key, path in paths.items():
        data = path.read_bytes()
        ids[key] = document_id(data)
        if not store.contains(ids[key]):
            print(f"Indexing {path.name}", flush=True)
            pipeline.ingest(path.name, data)
    cases = json.loads(Path(__file__).with_name("cases.json").read_text(encoding="utf-8"))
    results = []
    for case in cases:
        scope = [ids[key] for key in case["scope"]]
        rows = retrieval.retrieve(case["question"], 5, scope, 0.65)
        relevant = {(ids[key], page) for key, pages in case["pages"].items() for page in pages}
        hits = [(r["metadata"]["document_id"], r["metadata"].get("page")) for r in rows]
        matching = sum(hit in relevant for hit in hits)
        found = set(hits) & relevant
        results.append({"question": case["question"], "reference": case["reference"],
                        "precision_at_5_page_proxy": matching / len(hits) if hits and relevant else None,
                        "recall_at_5_annotated_pages": len(found) / len(relevant) if relevant else None,
                        "results": [{"filename": r["metadata"]["filename"], "page": r["metadata"].get("page"),
                                     "chunk_id": r["metadata"]["chunk_id"], "distance": r["distance"],
                                     "preview": r["text"][:400]} for r in rows]})
    out = Path("work/evaluation-results.json")
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Results written to {out}")


if __name__ == "__main__":
    main()
