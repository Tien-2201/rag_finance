import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")
DATA_DIR = ROOT / "data"
CHROMA_DIR = ROOT / "chroma_db"
os.environ.setdefault("HF_HOME", str(DATA_DIR / "model-cache"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
# Model embedding chỉ đọc 128 token đầu của mỗi đoạn, nên chunk phải ngắn.
CHUNK_SIZE = 400
CHUNK_OVERLAP = 80
DEFAULT_TOP_K = 8
SAMPLE_FILE = ROOT / "sample_data" / "bao_cao_mau_minh_an_2025.md"
MAX_FILE_BYTES = 50 * 1024 * 1024
DEFAULT_MAX_DISTANCE = 0.65
GROQ_MODEL = os.getenv("GROQ_MODEL", "").strip()
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()
