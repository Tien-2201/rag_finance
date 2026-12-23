from dataclasses import dataclass
import re
import unicodedata

import pymupdf
from bs4 import BeautifulSoup

from utils.file_utils import validate_file


@dataclass(frozen=True)
class Page:
    text: str
    page: int | None = None


def clean_text(text: str) -> str:
    text = unicodedata.normalize("NFC", text).replace("\x00", "").replace("\u00a0", " ")
    text = re.sub(r"[\t ]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def extract_document(filename: str, data: bytes) -> list[Page]:
    suffix = validate_file(filename, data)
    if suffix == ".pdf":
        try:
            with pymupdf.open(stream=data, filetype="pdf") as pdf:
                if pdf.needs_pass:
                    raise ValueError("PDF được bảo vệ bằng mật khẩu.")
                pages = [Page(clean_text(p.get_text(sort=False)), p.number + 1) for p in pdf]
        except ValueError:
            raise
        except Exception as exc:
            raise ValueError("Không đọc được PDF.") from exc
    else:
        try:
            text = data.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise ValueError("Encoding không hợp lệ. Vui lòng dùng UTF-8.") from exc
        if suffix in {".html", ".htm"}:
            soup = BeautifulSoup(text, "html.parser")
            for tag in soup(["script", "style", "nav", "footer", "noscript"]):
                tag.decompose()
            for cell in soup.find_all(["td", "th"]):
                cell.append(" | ")
            text = soup.get_text("\n")
        pages = [Page(clean_text(text))]
    pages = [p for p in pages if p.text]
    if not pages:
        raise ValueError("Không trích xuất được văn bản. PDF scan cần OCR, hiện chưa hỗ trợ." if suffix == ".pdf" else "File không có nội dung văn bản.")
    return pages
