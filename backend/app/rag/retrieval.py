import time
from collections.abc import Iterator
from typing import Any
from urllib.parse import urlparse

from llama_index.core import Settings as LlamaIndexSettings
from llama_index.core import VectorStoreIndex
from llama_index.core.base.llms.types import ChatMessage, MessageRole
from llama_index.core.callbacks import CallbackManager, TokenCountingHandler
from llama_index.core.postprocessor import (
    MetadataReplacementPostProcessor,
    SentenceTransformerRerank,
)
from llama_index.core.retrievers import VectorIndexRetriever
from llama_index.core.schema import NodeWithScore, TextNode
from llama_index.core.vector_stores import FilterOperator, MetadataFilter, MetadataFilters
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.postgres import PGVectorStore
from transformers import AutoTokenizer

from backend.app.core.config import settings
from backend.app.core.logging import logger
from backend.app.rag.constants import HYBRID_VECTOR_WEIGHT, RAG_SYSTEM_PROMPT
from backend.app.services.llm_factory import llm_service

_DOC_ID_KEYS = ("doc_id", "file_name", "filename", "document_id")
_PAGE_KEYS = ("page", "page_label", "page_number")
_CHAT_TEMPLATE_OVERHEAD_TOKENS = 96
_ELLIPSIS_TOKEN_RESERVE = 4
_MIN_TRUNCATED_CHUNK_TOKENS = 64


def _resolve_metadata(metadata: dict[str, Any], keys: tuple[str, ...], fallback: str) -> str:
    for key in keys:
        value = metadata.get(key)
        if value not in (None, ""):
            return str(value)
    return fallback


def format_numbered_sources(nodes: list[NodeWithScore]) -> str:
    """Format reranked nodes as `[i] (doc_id: ..., page: ...)` blocks joined by blank lines."""
    blocks: list[str] = []
    for idx, node in enumerate(nodes, start=1):
        metadata = getattr(node, "metadata", None) or {}
        doc_id = _resolve_metadata(metadata, _DOC_ID_KEYS, "unknown")
        page = _resolve_metadata(metadata, _PAGE_KEYS, "n/a")
        text = node.get_content().strip()
        blocks.append(f"[{idx}] (doc_id: {doc_id}, page: {page})\n{text}")
    return "\n\n".join(blocks)


def build_grounded_messages(nodes: list[NodeWithScore], query: str) -> list[ChatMessage]:
    """Build [system, user] messages with static prompt -> sources -> question ordering."""
    sources_block = format_numbered_sources(nodes)
    return [
        ChatMessage(role=MessageRole.SYSTEM, content=RAG_SYSTEM_PROMPT),
        ChatMessage(role=MessageRole.USER, content=f"{sources_block}\n\nQuestion: {query}"),
    ]


def extract_cached_prompt_tokens(chat_response: Any) -> int | None:
    """Safely extract vLLM's cached prompt tokens from a chat response raw payload."""
    raw = getattr(chat_response, "raw", None)
    usage = raw.get("usage") if isinstance(raw, dict) else getattr(raw, "usage", None)
    if usage is None:
        return None
    details = (
        usage.get("prompt_tokens_details")
        if isinstance(usage, dict)
        else getattr(usage, "prompt_tokens_details", None)
    )
    if details is None:
        return None
    value = (
        details.get("cached_tokens")
        if isinstance(details, dict)
        else getattr(details, "cached_tokens", None)
    )
    return int(value) if value is not None else None


class RetrievalService:
    """Orchestrates document retrieval and LLM answer generation."""

    def __init__(self):
        # We use the exact same embedding model used in ingestion to ensure vectors match
        self.embed_model = HuggingFaceEmbedding(
            model_name=settings.EMBEDDING_MODEL,
            device="cpu",
            query_instruction="Represent this sentence for searching relevant articles: ",
        )

        # Initialize native tokenizers for exact LLMOps telemetry
        logger.info("Downloading native tokenizers for telemetry...")
        self.embed_tokenizer = AutoTokenizer.from_pretrained(settings.EMBEDDING_TOKENIZER_ID)
        self.llm_tokenizer = AutoTokenizer.from_pretrained(settings.LLM_TOKENIZER_ID)

        # Create persistent token counters and bind CallbackManager once
        self.embed_counter = TokenCountingHandler(tokenizer=self.embed_tokenizer.encode)
        self.llm_counter = TokenCountingHandler(tokenizer=self.llm_tokenizer.encode)
        self.callback_manager = CallbackManager([self.embed_counter, self.llm_counter])
        LlamaIndexSettings.callback_manager = self.callback_manager
        self.embed_model.callback_manager = self.callback_manager

        self._index = None
        self._retriever = None
        self._postprocessors = None

    @property
    def index(self) -> VectorStoreIndex:
        """Lazy-loads the connection to pgvector."""
        if self._index is None:
            url = urlparse(settings.DATABASE_URL)
            vector_store = PGVectorStore.from_params(
                database=url.path[1:],
                host=url.hostname,
                password=url.password,
                port=url.port or 5432,
                user=url.username,
                table_name="enterprise_documents",
                embed_dim=settings.EMBEDDING_DIMENSION,
                hybrid_search=True,
                text_search_config="english",
            )
            self._index = VectorStoreIndex.from_vector_store(
                vector_store=vector_store, embed_model=self.embed_model
            )
        return self._index

    @property
    def retriever(self) -> VectorIndexRetriever:
        """Assembles the hybrid retriever (Top-K candidates)."""
        if self._retriever is None:
            self._retriever = VectorIndexRetriever(
                index=self.index,
                similarity_top_k=settings.TOP_K_RETRIEVAL,
                vector_store_query_mode="hybrid",
                alpha=HYBRID_VECTOR_WEIGHT,
            )
        return self._retriever

    @property
    def postprocessors(self) -> list:
        """Window expansion + cross-encoder reranking to Top-N."""
        if self._postprocessors is None:
            self._postprocessors = [
                MetadataReplacementPostProcessor(target_metadata_key="window"),
                SentenceTransformerRerank(
                    model=settings.RERANKER_MODEL,
                    top_n=settings.RERANK_TOP_N,
                    device="cpu",
                ),
            ]
        return self._postprocessors

    def _fit_nodes_to_context_budget(
        self,
        nodes: list[NodeWithScore],
        citations: list[dict[str, Any]],
        user_question: str,
    ) -> tuple[list[NodeWithScore], list[dict[str, Any]]]:
        """Pack reranked nodes within vLLM's safe prompt token budget, keeping citations 1:1."""
        if not nodes:
            return nodes, citations

        max_prompt_tokens = (
            settings.VLLM_CONTEXT_WINDOW - settings.VLLM_MAX_TOKENS - _CHAT_TEMPLATE_OVERHEAD_TOKENS
        )

        def _count_tokens(text: str) -> int:
            return len(self.llm_tokenizer.encode(text, add_special_tokens=False))

        fixed_tokens = _count_tokens(RAG_SYSTEM_PROMPT) + _count_tokens(
            f"\n\nQuestion: {user_question}"
        )
        remaining = max(0, max_prompt_tokens - fixed_tokens)

        kept_nodes: list[NodeWithScore] = []
        kept_citations: list[dict[str, Any]] = []
        truncated = False

        for idx, (node, citation) in enumerate(zip(nodes, citations, strict=True), start=1):
            metadata = getattr(node, "metadata", None) or {}
            doc_id = _resolve_metadata(metadata, _DOC_ID_KEYS, "unknown")
            page = _resolve_metadata(metadata, _PAGE_KEYS, "n/a")
            header = f"[{idx}] (doc_id: {doc_id}, page: {page})\n"
            prefix = f"\n\n{header}" if idx > 1 else header
            text = node.get_content().strip()
            full_block_tokens = _count_tokens(prefix + text)

            if full_block_tokens <= remaining:
                kept_nodes.append(node)
                kept_citations.append(citation)
                remaining -= full_block_tokens
                continue

            truncated = True
            header_and_sep_tokens = _count_tokens(prefix)
            available_text_tokens = remaining - header_and_sep_tokens - _ELLIPSIS_TOKEN_RESERVE
            if available_text_tokens >= _MIN_TRUNCATED_CHUNK_TOKENS:
                text_ids = self.llm_tokenizer.encode(text, add_special_tokens=False)
                truncated_text = (
                    self.llm_tokenizer.decode(
                        text_ids[:available_text_tokens], skip_special_tokens=True
                    ).rstrip()
                    + "..."
                )
                kept_nodes.append(
                    NodeWithScore(
                        node=TextNode(text=truncated_text, metadata=dict(metadata)),
                        score=node.score,
                    )
                )
                kept_citations.append({**citation, "text": truncated_text})
            break

        if truncated:
            logger.warning(
                "Truncated retrieved context to fit model context window",
                extra={
                    "original_nodes": len(nodes),
                    "kept_nodes": len(kept_nodes),
                    "max_prompt_tokens": max_prompt_tokens,
                },
            )

        return kept_nodes, kept_citations

    def _retrieve_and_rerank(
        self, user_question: str, document_ids: list[str] | None = None
    ) -> tuple[list[NodeWithScore], list[dict[str, Any]]]:
        """Retrieve Top-K candidates, run postprocessors, pack to budget, and build citations."""
        if document_ids is not None:
            if len(document_ids) == 0:
                return [], []
            for doc_id in document_ids:
                if not doc_id or any(ch in doc_id for ch in ("'", ";", "\x00")):
                    raise ValueError(f"Invalid document_id filter value: {doc_id!r}")
            filters = MetadataFilters(
                filters=[
                    MetadataFilter(
                        key="document_id",
                        value=list(document_ids),
                        operator=FilterOperator.IN,
                    )
                ]
            )
            retriever = VectorIndexRetriever(
                index=self.index,
                similarity_top_k=settings.TOP_K_RETRIEVAL,
                vector_store_query_mode="hybrid",
                alpha=HYBRID_VECTOR_WEIGHT,
                filters=filters,
            )
        else:
            retriever = self.retriever

        nodes = retriever.retrieve(user_question)
        for postprocessor in self.postprocessors:
            nodes = postprocessor.postprocess_nodes(nodes, query_str=user_question)

        citations = [
            {
                "document_id": node.metadata.get("document_id", "Unknown"),
                "filename": node.metadata.get("filename", "Unknown"),
                "score": float(node.score) if node.score else 0.0,
                "text": node.get_content().strip(),
            }
            for node in nodes
        ]
        return self._fit_nodes_to_context_budget(nodes, citations, user_question)

    def query(self, user_question: str, document_ids: list[str] | None = None) -> dict[str, Any]:
        """Executes a RAG query, generates a grounded answer, and extracts citations."""
        logger.info(
            "Executing RAG query",
            extra={
                "query": user_question,
                "scoped_document_count": len(document_ids) if document_ids is not None else None,
            },
        )

        # Ensure callback manager is active
        LlamaIndexSettings.callback_manager = self.callback_manager
        self.llm_counter.reset_counts()
        self.embed_counter.reset_counts()

        try:
            # 1. Retrieve candidates, rerank to Top-N window-expanded nodes, and extract citations.
            nodes, citations = self._retrieve_and_rerank(user_question, document_ids=document_ids)

            if not nodes:
                logger.info("Empty retrieval; returning empty response")
                return {"answer": "Empty Response", "sources": []}

            # 2. Build prefix-cache-friendly messages and generate.
            messages = build_grounded_messages(nodes, user_question)
            chat_response = llm_service.llm.chat(messages)

            # 3. Log exact telemetry (including vLLM cached prompt tokens).
            cached_prompt_tokens = extract_cached_prompt_tokens(chat_response)
            logger.info(
                "Exact LLM Telemetry Captured",
                extra={
                    "prompt_tokens": self.llm_counter.prompt_llm_token_count,
                    "completion_tokens": self.llm_counter.completion_llm_token_count,
                    "total_llm_tokens": self.llm_counter.total_llm_token_count,
                    "embedding_tokens": self.embed_counter.total_embedding_token_count,
                    "cached_prompt_tokens": cached_prompt_tokens,
                },
            )
            logger.info("Query successful", extra={"citations_retrieved": len(citations)})

            # 4. Extract the assistant message content cleanly (avoid the
            #    "assistant: " prefix that ChatResponse.__str__() prepends).
            message = getattr(chat_response, "message", None)
            if message is not None:
                answer = (message.content or "").strip()
            else:
                answer = str(chat_response).strip()

            # 5. Return the payload.
            return {"answer": answer, "sources": citations}

        except Exception as e:
            logger.error("RAG query failed", extra={"error": str(e)})
            raise ValueError(f"Failed to process query: {str(e)}")

    def query_stream(
        self, user_question: str, document_ids: list[str] | None = None
    ) -> Iterator[tuple[str, dict[str, Any]]]:
        """Streams citations, incremental answer tokens, and final telemetry as (event, payload)."""
        logger.info(
            "Executing RAG stream query",
            extra={
                "query": user_question,
                "scoped_document_count": len(document_ids) if document_ids is not None else None,
            },
        )

        LlamaIndexSettings.callback_manager = self.callback_manager
        self.llm_counter.reset_counts()
        self.embed_counter.reset_counts()
        t_start = time.perf_counter()

        try:
            nodes, citations = self._retrieve_and_rerank(user_question, document_ids=document_ids)
            retrieval_time_ms = round((time.perf_counter() - t_start) * 1000)
            yield ("citations", {"sources": citations})

            if not nodes:
                logger.info("Empty retrieval; returning empty response")
                yield ("token", {"delta": "Empty Response"})
                yield (
                    "telemetry",
                    {
                        "execution_time_ms": round((time.perf_counter() - t_start) * 1000),
                        "retrieval_time_ms": retrieval_time_ms,
                        "ttft_ms": None,
                        "prompt_tokens": 0,
                        "completion_tokens": 0,
                        "total_llm_tokens": 0,
                        "embedding_tokens": self.embed_counter.total_embedding_token_count,
                        "cached_prompt_tokens": None,
                    },
                )
                return

            messages = build_grounded_messages(nodes, user_question)
            t_llm_start = time.perf_counter()
            stream = llm_service.llm.stream_chat(messages)

            ttft_ms: int | None = None
            cached_prompt_tokens: int | None = None

            for chunk in stream:
                delta = chunk.delta or ""
                if delta:
                    if ttft_ms is None:
                        ttft_ms = round((time.perf_counter() - t_llm_start) * 1000)
                    yield ("token", {"delta": delta})

                chunk_cached = extract_cached_prompt_tokens(chunk)
                if chunk_cached is not None:
                    cached_prompt_tokens = chunk_cached

            execution_time_ms = round((time.perf_counter() - t_start) * 1000)
            logger.info(
                "Exact LLM Telemetry Captured",
                extra={
                    "prompt_tokens": self.llm_counter.prompt_llm_token_count,
                    "completion_tokens": self.llm_counter.completion_llm_token_count,
                    "total_llm_tokens": self.llm_counter.total_llm_token_count,
                    "embedding_tokens": self.embed_counter.total_embedding_token_count,
                    "cached_prompt_tokens": cached_prompt_tokens,
                    "ttft_ms": ttft_ms,
                },
            )
            logger.info("Stream query successful", extra={"citations_retrieved": len(citations)})
            yield (
                "telemetry",
                {
                    "execution_time_ms": execution_time_ms,
                    "retrieval_time_ms": retrieval_time_ms,
                    "ttft_ms": ttft_ms,
                    "prompt_tokens": self.llm_counter.prompt_llm_token_count,
                    "completion_tokens": self.llm_counter.completion_llm_token_count,
                    "total_llm_tokens": self.llm_counter.total_llm_token_count,
                    "embedding_tokens": self.embed_counter.total_embedding_token_count,
                    "cached_prompt_tokens": cached_prompt_tokens,
                },
            )
        except Exception as e:
            logger.error("RAG stream query failed", extra={"error": str(e)})
            yield ("error", {"detail": f"Failed to process query: {e}"})


# Singleton instance for the application
retrieval_service = RetrievalService()
