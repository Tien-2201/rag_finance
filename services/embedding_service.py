from functools import lru_cache

from config import EMBEDDING_MODEL


@lru_cache(maxsize=1)
def get_model():
    import torch
    from sentence_transformers import SentenceTransformer
    torch.set_num_threads(min(4, torch.get_num_threads()))
    return SentenceTransformer(EMBEDDING_MODEL, device="cpu")


class EmbeddingService:
    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        return get_model().encode(texts, batch_size=32, normalize_embeddings=True,
                                  show_progress_bar=False).tolist()
