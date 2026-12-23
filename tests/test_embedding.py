from unittest.mock import MagicMock, patch

from services.embedding_service import EmbeddingService


def test_embedding_uses_local_model():
    model = MagicMock()
    model.encode.return_value.tolist.return_value = [[0.5, 0.5]]
    with patch("services.embedding_service.get_model", return_value=model):
        assert EmbeddingService().embed(["hello"]) == [[0.5, 0.5]]
    assert model.encode.call_args.kwargs["normalize_embeddings"] is True
    assert EmbeddingService().embed([]) == []
