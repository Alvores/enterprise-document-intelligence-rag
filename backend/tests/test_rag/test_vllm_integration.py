from unittest.mock import MagicMock, patch

import pytest
from llama_index.core import Document as LlamaDocument
from llama_index.core.base.llms.types import ChatMessage, ChatResponse, MessageRole
from llama_index.core.node_parser import SentenceWindowNodeParser
from llama_index.core.schema import NodeWithScore, TextNode
from llama_index.core.vector_stores import FilterOperator
from llama_index.core.vector_stores.utils import node_to_metadata_dict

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


# --- Context-window token budget packing ---


def _prompt_token_count(nodes: list[NodeWithScore], question: str) -> int:
    messages = build_grounded_messages(nodes, question)
    return sum(
        len(retrieval_service.llm_tokenizer.encode(msg.content, add_special_tokens=False))
        for msg in messages
    )


def test_context_budget_fast_path_leaves_normal_nodes_unmodified(monkeypatch):
    monkeypatch.setattr(settings, "VLLM_CONTEXT_WINDOW", 4096)
    monkeypatch.setattr(settings, "VLLM_MAX_TOKENS", 320)

    nodes = [
        NodeWithScore(
            node=TextNode(
                text=f"Normal chunk {i} describing multi-head attention.",
                metadata={"document_id": f"doc-{i}", "filename": "paper.pdf", "page": i},
            ),
            score=0.95 - i * 0.05,
        )
        for i in range(1, 6)
    ]
    mock_retriever = MagicMock()
    mock_retriever.retrieve.return_value = nodes

    with (
        patch.object(retrieval_service, "_retriever", mock_retriever),
        patch.object(retrieval_service, "_postprocessors", []),
    ):
        kept_nodes, kept_citations = retrieval_service._retrieve_and_rerank("What is attention?")

    assert len(kept_nodes) == 5
    assert kept_nodes == nodes
    assert [n.get_content() for n in kept_nodes] == [n.get_content() for n in nodes]
    assert len(kept_citations) == 5
    assert [c["text"] for c in kept_citations] == [n.get_content().strip() for n in kept_nodes]


def test_context_budget_packs_and_truncates_five_oversized_nodes(monkeypatch):
    monkeypatch.setattr(settings, "VLLM_CONTEXT_WINDOW", 4096)
    monkeypatch.setattr(settings, "VLLM_MAX_TOKENS", 320)

    # 5 bullet-heavy chunks of ~1,200 tokens each (~6,000 tokens total >> 3,680 budget).
    long_bullet_block = " ".join(
        f"- Bullet item {n}: enterprise telemetry and vector indexing pipeline details."
        for n in range(110)
    )
    nodes = [
        NodeWithScore(
            node=TextNode(
                text=f"Rank {i} summary: {long_bullet_block}",
                metadata={"document_id": f"doc-{i}", "filename": f"bullets_{i}.pdf", "page": i},
            ),
            score=0.99 - i * 0.05,
        )
        for i in range(1, 6)
    ]
    original_texts = [n.get_content() for n in nodes]

    mock_retriever = MagicMock()
    mock_retriever.retrieve.return_value = nodes

    question = "Summarize the enterprise pipeline details."
    with (
        patch.object(retrieval_service, "_retriever", mock_retriever),
        patch.object(retrieval_service, "_postprocessors", []),
    ):
        kept_nodes, kept_citations = retrieval_service._retrieve_and_rerank(question)

    assert 1 <= len(kept_nodes) < 5
    assert len(kept_citations) == len(kept_nodes)
    assert _prompt_token_count(kept_nodes, question) < (
        settings.VLLM_CONTEXT_WINDOW - settings.VLLM_MAX_TOKENS
    )

    # Citations align 1:1 with kept nodes in rank order and original nodes are untouched.
    for idx, (kept_node, citation) in enumerate(zip(kept_nodes, kept_citations, strict=True)):
        assert citation["document_id"] == f"doc-{idx + 1}"
        assert citation["filename"] == f"bullets_{idx + 1}.pdf"
        assert citation["text"] == kept_node.get_content().strip()
    assert [n.get_content() for n in nodes] == original_texts


def test_context_budget_truncates_single_massive_rank_one_node(monkeypatch):
    monkeypatch.setattr(settings, "VLLM_CONTEXT_WINDOW", 4096)
    monkeypatch.setattr(settings, "VLLM_MAX_TOKENS", 320)

    massive_text = " ".join(
        f"Clause {n}: detailed contractual obligation and compliance requirement."
        for n in range(600)
    )
    node = NodeWithScore(
        node=TextNode(
            text=massive_text,
            metadata={"document_id": "doc-massive", "filename": "contract.pdf", "page": 1},
        ),
        score=0.98,
    )
    mock_retriever = MagicMock()
    mock_retriever.retrieve.return_value = [node]

    question = "What are the compliance requirements?"
    with (
        patch.object(retrieval_service, "_retriever", mock_retriever),
        patch.object(retrieval_service, "_postprocessors", []),
    ):
        kept_nodes, kept_citations = retrieval_service._retrieve_and_rerank(question)

    assert len(kept_nodes) == 1
    assert len(kept_citations) == 1
    assert kept_nodes[0].get_content().endswith("...")
    assert kept_citations[0]["text"] == kept_nodes[0].get_content()
    assert kept_citations[0]["document_id"] == "doc-massive"
    assert node.get_content() == massive_text
    assert _prompt_token_count(kept_nodes, question) < (
        settings.VLLM_CONTEXT_WINDOW - settings.VLLM_MAX_TOKENS
    )


# --- Pre-retrieval document_ids metadata filtering ---


def test_retrieve_and_rerank_document_ids_builds_in_filter_without_mutating_singleton():
    sentinel_retriever = MagicMock()
    fake_index = MagicMock()
    scoped_node = NodeWithScore(
        node=TextNode(
            text="Scoped content from doc A.",
            metadata={"document_id": "doc-a", "filename": "a.pdf", "page": 1},
        ),
        score=0.92,
    )

    mock_scoped_retriever = MagicMock()
    mock_scoped_retriever.retrieve.return_value = [scoped_node]

    with (
        patch.object(retrieval_service, "_retriever", sentinel_retriever),
        patch.object(retrieval_service, "_index", fake_index),
        patch.object(retrieval_service, "_postprocessors", []),
        patch(
            "backend.app.rag.retrieval.VectorIndexRetriever",
            return_value=mock_scoped_retriever,
        ) as mock_retriever_cls,
    ):
        nodes, citations = retrieval_service._retrieve_and_rerank(
            "What is in doc A?", document_ids=["doc-a", "doc-b"]
        )
        # Singleton retriever must remain untouched and unused for scoped queries.
        assert retrieval_service._retriever is sentinel_retriever

    assert len(nodes) == 1
    assert citations[0]["document_id"] == "doc-a"
    sentinel_retriever.retrieve.assert_not_called()

    mock_retriever_cls.assert_called_once()
    kwargs = mock_retriever_cls.call_args.kwargs
    assert kwargs["index"] is fake_index
    assert kwargs["vector_store_query_mode"] == "hybrid"
    filters = kwargs["filters"]
    assert len(filters.filters) == 1
    assert filters.filters[0].key == "document_id"
    assert filters.filters[0].operator == FilterOperator.IN
    assert filters.filters[0].value == ["doc-a", "doc-b"]


def test_retrieve_and_rerank_empty_document_ids_returns_empty_immediately():
    sentinel_retriever = MagicMock()

    with (
        patch.object(retrieval_service, "_retriever", sentinel_retriever),
        patch.object(retrieval_service, "_postprocessors", []),
    ):
        nodes, citations = retrieval_service._retrieve_and_rerank(
            "What is attention?", document_ids=[]
        )

    assert nodes == []
    assert citations == []
    sentinel_retriever.retrieve.assert_not_called()


def test_ingestion_document_id_preserved_in_pgvector_metadata():
    """Passing id_=document_id prevents LlamaIndex from overwriting metadata['document_id']."""
    doc_id = "11111111-1111-1111-1111-111111111111"
    doc = LlamaDocument(
        id_=doc_id,
        text="Attention mechanisms weigh token relevance. Scaled dot-product divides by sqrt(d_k).",
        metadata={"document_id": doc_id, "filename": "paper.pdf", "file_hash": "abc123"},
    )
    parser = SentenceWindowNodeParser.from_defaults(
        window_size=3,
        window_metadata_key="window",
        original_text_metadata_key="original_text",
    )
    nodes = parser.get_nodes_from_documents([doc])

    assert len(nodes) > 0
    for node in nodes:
        meta = node_to_metadata_dict(node)
        assert meta["document_id"] == doc_id
        assert meta["ref_doc_id"] == doc_id
