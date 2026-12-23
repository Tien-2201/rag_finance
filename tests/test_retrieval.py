from unittest.mock import Mock

from services.retrieval_service import RetrievalService


def test_threshold_and_empty():
    embed = Mock()
    embed.embed.return_value = [[1, 0]]
    store = Mock()
    store.search_hybrid.return_value = [{"distance": 0.2}]
    service = RetrievalService(embed, store)
    assert service.retrieve("risk", 5, ["a"], 0.5) == [{"distance": 0.2}]
    store.search_hybrid.assert_called_once_with("risk", [1, 0], 5, ["a"], 0.5)
    assert service.retrieve("") == []
    assert service.retrieve("risk", max_distance=-1) == []
