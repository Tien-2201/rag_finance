from dataclasses import dataclass
import re

from config import CHUNK_SIZE, CHUNK_OVERLAP
from services.document_processor import Page
from utils.language_utils import detect_language


@dataclass(frozen=True)
class Chunk:
    id: str
    text: str
    metadata: dict


def split_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    if size <= 0 or not 0 <= overlap < size:
        raise ValueError("Chunk size phải lớn hơn overlap.")
    result = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            # Prefer a nearby line or word boundary while preserving overlap.
            floor = start + max(overlap + 1, size * 3 // 4)
            boundary = max(text.rfind("\n", floor, end), text.rfind(" ", floor, end))
            if boundary >= floor:
                end = boundary + 1
        result.append(text[start:end])
        if end == len(text):
            break
        start = end - overlap
    return result


def make_chunks(pages: list[Page], doc_id: str, filename: str, source_type: str) -> list[Chunk]:
    chunks = []
    for page in pages:
        heading = ""
        for part in split_text(page.text):
            lines = [s.strip() for s in part.splitlines() if s.strip()]
            if lines and len(lines[0]) < 100 and (lines[0].isupper() or lines[0].startswith("#")):
                heading = re.sub(r"^#+\s*", "", lines[0])
            index = len(chunks) + 1
            cid = str(index)
            meta = {"document_id": doc_id, "filename": filename, "chunk_id": cid,
                    "source_type": source_type, "language": detect_language(part)}
            if page.page is not None:
                meta["page"] = page.page
            if heading:
                meta["section"] = heading
            chunks.append(Chunk(f"{doc_id}:{cid}", part, meta))
    return chunks
