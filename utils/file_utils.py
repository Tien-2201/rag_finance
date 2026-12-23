import hashlib
from pathlib import PurePath

from config import MAX_FILE_BYTES

SUPPORTED = {".pdf", ".txt", ".md", ".html", ".htm"}


def validate_file(filename: str, data: bytes) -> str:
    suffix = PurePath(filename).suffix.lower()
    if suffix not in SUPPORTED:
        raise ValueError("Định dạng không được hỗ trợ.")
    if not data:
        raise ValueError("File rỗng.")
    if len(data) > MAX_FILE_BYTES:
        raise ValueError("File vượt giới hạn 50 MB.")
    return suffix


def document_id(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()
