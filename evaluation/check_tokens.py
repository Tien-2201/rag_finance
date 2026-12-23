"""Đếm số chunk vượt giới hạn token của model embedding."""
import sys
from pathlib import Path

import config  # noqa: F401  (đặt thư mục cache model)
from sentence_transformers import SentenceTransformer

from services.chunking import make_chunks
from services.document_processor import extract_document


def main():
    path = Path(sys.argv[1])
    pages = extract_document(path.name, path.read_bytes())
    chunks = make_chunks(pages, "check", path.name, path.suffix.lstrip("."))
    model = SentenceTransformer(config.EMBEDDING_MODEL, device="cpu")
    sizes = [len(model.tokenizer(c.text)["input_ids"]) for c in chunks]
    over = sum(size > model.max_seq_length for size in sizes)
    print(f"{over}/{len(sizes)} chunk vượt {model.max_seq_length} token; dài nhất {max(sizes)} token")


if __name__ == "__main__":
    main()
