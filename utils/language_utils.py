import re
import unicodedata

VI_CHARS = set("ăâđêôơưĂÂĐÊÔƠƯ")
VI_CHARS.update(chr(n) for n in range(0x1EA0, 0x1EFA))
VI_WORDS = {"cua", "nhung", "trong", "bao", "cao", "ngan", "hang", "tong", "san", "nam", "la", "bao", "nhieu", "duoc", "ve", "va"}


def detect_language(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    if any(c in VI_CHARS for c in text):
        return "vi"
    words = set(re.findall(r"[a-z]+", text.lower()))
    return "vi" if len(words & VI_WORDS) >= 3 else "en"


def answer_language(question: str, mode: str) -> str:
    if mode == "Vietnamese":
        return "vi"
    if mode == "English":
        return "en"
    return detect_language(question)
