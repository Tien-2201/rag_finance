from types import SimpleNamespace
from unittest.mock import Mock

import groq
import httpx
import pytest

from services.llm_service import GroqService, LLMError, build_context

ROWS = [{"text": "Assets USD 100 in 2024", "metadata": {"filename": "report.pdf", "chunk_id": "12"}, "distance": 0.1}]


def test_context_and_citations():
    client = Mock()
    client.chat.completions.create.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="Assets USD 100 [S1]"))])
    answer, sources = GroqService("test", "test-model", client).answer("Assets?", ROWS, "en")
    prompt = client.chat.completions.create.call_args.kwargs["messages"][1]["content"]
    assert build_context(ROWS) in prompt and "Response language: English" in prompt
    assert answer.endswith("[S1]") and sources[0]["metadata"]["chunk_id"] == "12"


@pytest.mark.parametrize("answer", ["No citation", "Wrong [S99]"])
def test_invalid_citations(answer):
    client = Mock()
    client.chat.completions.create.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=answer))])
    with pytest.raises(LLMError):
        GroqService("test", "test-model", client).answer("q", ROWS, "en")


@pytest.mark.parametrize("kind,expected", [
    ("401", "401"), ("429", "429"), ("timeout", "thời gian"),
    ("model", "model"), ("network", "kết nối"),
])
def test_api_errors(kind, expected):
    request = httpx.Request("POST", "https://example.com")
    response = httpx.Response(int(kind) if kind.isdigit() else 404, request=request)
    errors = {
        "401": groq.AuthenticationError("bad", response=response, body=None),
        "429": groq.RateLimitError("limit", response=response, body=None),
        "timeout": groq.APITimeoutError(request=request),
        "model": groq.NotFoundError("missing", response=response, body=None),
        "network": groq.APIConnectionError(request=request),
    }
    client = Mock()
    client.chat.completions.create.side_effect = errors[kind]
    with pytest.raises(LLMError, match=expected):
        GroqService("secret", "model", client).answer("q", ROWS, "en")


def test_missing_config():
    with pytest.raises(LLMError, match="GROQ_API_KEY"):
        GroqService("", "").answer("q", ROWS, "vi")


def test_insufficient_evidence():
    client = Mock()
    client.chat.completions.create.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="INSUFFICIENT_EVIDENCE"))])
    answer, sources = GroqService("test", "test-model", client).answer("q", ROWS, "vi")
    assert "Không tìm thấy" in answer and sources == []


def test_connection_check():
    client = Mock()
    assert "Groq" in GroqService("test", "model", client).check_connection()
    client.models.retrieve.assert_called_once_with("model")
    client.chat.completions.create.assert_not_called()


@pytest.mark.parametrize("raw", ["Assets 【S1】", "Assets 【S1†L1-L3】", "Assets [S1]"])
def test_citation_variants(raw):
    client = Mock()
    client.chat.completions.create.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=raw))])
    answer, sources = GroqService("test", "model", client).answer("q", ROWS, "en")
    assert answer == "Assets [S1]" and len(sources) == 1
