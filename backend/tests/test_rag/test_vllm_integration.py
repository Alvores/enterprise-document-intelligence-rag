from unittest.mock import MagicMock, patch

import pytest
from llama_index.core.base.llms.types import ChatMessage, ChatResponse, MessageRole
from llama_index.core.schema import NodeWithScore, TextNode

from backend.app.core.config import settings
from backend.app.rag.constants import RAG_SYSTEM_PROMPT
from backend.app.rag.retrieval import (
    build_grounded_messages,
    extract_cached_prompt_tokens,
    format_numbered_sources,
    retrieval_service,
)
from backend.app.services.llm_factory import LLMService, llm_service


def _make_node(text: str, metadata: dict) -> NodeWithScore:
    return NodeWithScore(node=TextNode(text=text, metadata=metadata))


# --- LLMFactory routing ---


def test_vllm_provider(monkeypatch):
    monkeypatch.setattr(settings, "LLM_PROVIDER", "vllm")
    monkeypatch.setattr(settings, "VLLM_MODEL", "rag-dpo")
    monkeypatch.setattr(settings, "VLLM_BASE_URL", "http://localhost:8001/v1")
    monkeypatch.setattr(settings, "VLLM_API_KEY", "EMPTY")
    monkeypatch.setattr(settings, "VLLM_TEMPERATURE", 0.0)
    monkeypatch.setattr(settings, "VLLM_MAX_TOKENS", 320)
    monkeypatch.setattr(settings, "VLLM_CONTEXT_WINDOW", 4096)

    with patch("backend.app.services.llm_factory.OpenAILike") as mock_openai_like:
        service = LLMService()
        service.llm

    mock_openai_like.assert_called_once()
    kwargs = mock_openai_like.call_args.kwargs
    assert kwargs["model"] == "rag-dpo"
    assert kwargs["api_base"] == "http://localhost:8001/v1"
    assert kwargs["api_key"] == "EMPTY"
    assert kwargs["temperature"] == 0.0
    assert kwargs["is_chat_model"] is True
    assert kwargs["is_function_calling_model"] is False
    assert kwargs["context_window"] == 4096
    assert kwargs["max_tokens"] == 320
    extra_body = kwargs["additional_kwargs"]["extra_body"]
    assert extra_body["chat_template_kwargs"]["enable_thinking"] is False
    assert kwargs["additional_kwargs"]["stream_options"] == {"include_usage": True}


def test_vllm_stream_options_only_sent_when_streaming(monkeypatch):
    """OpenAILike strips stream_options on non-streaming calls and preserves it when streaming."""
    monkeypatch.setattr(settings, "LLM_PROVIDER", "vllm")
    monkeypatch.setattr(settings, "VLLM_MODEL", "rag-dpo")
    monkeypatch.setattr(settings, "VLLM_BASE_URL", "http://localhost:8001/v1")
    monkeypatch.setattr(settings, "VLLM_API_KEY", "EMPTY")

    service = LLMService()
    vllm = service.llm

    non_stream_kwargs = vllm._get_model_kwargs()
    assert "stream_options" not in non_stream_kwargs

    stream_kwargs = vllm._get_model_kwargs(stream=True)
    assert stream_kwargs["stream_options"] == {"include_usage": True}


def test_ollama_provider(monkeypatch):
    monkeypatch.setattr(settings, "LLM_PROVIDER", "ollama")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    with patch("backend.app.services.llm_factory.Ollama") as mock_ollama:
        service = LLMService()
        service.llm

    mock_ollama.assert_called_once()


def test_gemini_provider(monkeypatch):
    monkeypatch.setattr(settings, "LLM_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")

    with patch("backend.app.services.llm_factory.Gemini") as mock_gemini:
        service = LLMService()
        service.llm

    mock_gemini.assert_called_once()


def test_auto_detect_gemini_when_key_present(monkeypatch):
    monkeypatch.setattr(settings, "LLM_PROVIDER", None)
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")

    with patch("backend.app.services.llm_factory.Gemini") as mock_gemini:
        service = LLMService()
        service.llm

    mock_gemini.assert_called_once()


def test_auto_detect_ollama_when_key_absent(monkeypatch):
    monkeypatch.setattr(settings, "LLM_PROVIDER", None)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    with patch("backend.app.services.llm_factory.Ollama") as mock_ollama:
        service = LLMService()
        service.llm

    mock_ollama.assert_called_once()


def test_invalid_provider_raises(monkeypatch):
    monkeypatch.setattr(settings, "LLM_PROVIDER", "bogus")

    service = LLMService()
    with pytest.raises(ValueError, match="Valid providers"):
        service.llm


# --- Prompt formatting helpers ---


def test_format_numbered_sources():
    nodes = [
        _make_node("chunk one", {"filename": "doc.pdf", "document_id": "uuid-1", "page": 3}),
        _make_node("chunk two", {"doc_id": "other-id"}),
    ]
    result = format_numbered_sources(nodes)

    assert "[1] (doc_id: doc.pdf, page: 3)\nchunk one" in result
    assert "[2] (doc_id: other-id, page: n/a)\nchunk two" in result
    assert result.index("[1]") < result.index("[2]")


def test_format_numbered_sources_metadata_fallback():
    nodes = [_make_node("no metadata", {})]
    result = format_numbered_sources(nodes)
    assert "[1] (doc_id: unknown, page: n/a)\nno metadata" in result


def test_build_grounded_messages_ordering():
    nodes = [_make_node("chunk one", {"filename": "doc.pdf", "page": 1})]
    messages = build_grounded_messages(nodes, "What is attention?")

    assert len(messages) == 2
    assert messages[0].role == MessageRole.SYSTEM
    assert messages[0].content == RAG_SYSTEM_PROMPT
    assert messages[1].role == MessageRole.USER

    user = messages[1].content
    assert "[1] (doc_id: doc.pdf, page: 1)\nchunk one" in user
    assert user.endswith("Question: What is attention?")
    assert user.index("[1]") < user.index("Question: What is attention?")


# --- cached prompt token extraction ---


def test_extract_cached_prompt_tokens_present():
    class CachedTokens:
        cached_tokens = 42

    class Usage:
        prompt_tokens_details = CachedTokens()

    class Raw:
        usage = Usage()

    class Resp:
        raw = Raw()

    assert extract_cached_prompt_tokens(Resp()) == 42


def test_extract_cached_prompt_tokens_dict():
    class Resp:
        raw = {"usage": {"prompt_tokens_details": {"cached_tokens": 7}}}

    assert extract_cached_prompt_tokens(Resp()) == 7


def test_extract_cached_prompt_tokens_absent():
    class Resp:
        raw = None

    assert extract_cached_prompt_tokens(Resp()) is None


def test_query_returns_clean_answer_without_assistant_prefix():
    node = _make_node("chunk one", {"filename": "doc.pdf", "page": 1})
    chat_response = ChatResponse(
        message=ChatMessage(role=MessageRole.ASSISTANT, content="Answer [1].")
    )

    mock_retriever = MagicMock()
    mock_retriever.retrieve.return_value = [node]
    mock_llm = MagicMock()
    mock_llm.chat.return_value = chat_response

    with (
        patch.object(retrieval_service, "_retriever", mock_retriever),
        patch.object(retrieval_service, "_postprocessors", []),
        patch.object(llm_service, "_llm", mock_llm),
    ):
        result = retrieval_service.query("What is attention?")

    assert result["answer"] == "Answer [1]."
    assert not result["answer"].startswith("assistant: ")
