import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from llama_index.core.base.llms.types import ChatMessage, ChatResponse, MessageRole
from llama_index.core.schema import NodeWithScore, TextNode

from backend.app.core.config import settings
from backend.app.rag.retrieval import retrieval_service
from backend.app.services.llm_factory import llm_service


def _make_node(
    text: str,
    *,
    document_id: str = "doc-uuid-1",
    filename: str = "paper.pdf",
    page: int = 2,
    score: float = 0.91,
) -> NodeWithScore:
    return NodeWithScore(
        node=TextNode(
            text=text,
            metadata={"document_id": document_id, "filename": filename, "page": page},
        ),
        score=score,
    )


def _make_chunk(delta: str, cached_tokens: int | None = None) -> ChatResponse:
    raw = None
    if cached_tokens is not None:
        raw = SimpleNamespace(
            usage=SimpleNamespace(
                prompt_tokens_details=SimpleNamespace(cached_tokens=cached_tokens)
            )
        )
    return ChatResponse(
        message=ChatMessage(role=MessageRole.ASSISTANT, content=delta),
        delta=delta,
        raw=raw,
    )


def _parse_sse_frames(body: str) -> list[tuple[str, dict]]:
    frames: list[tuple[str, dict]] = []
    for raw_frame in body.strip().split("\n\n"):
        if not raw_frame.strip():
            continue
        event_name = None
        data_lines: list[str] = []
        for line in raw_frame.splitlines():
            if line.startswith("event: "):
                event_name = line[len("event: ") :]
            elif line.startswith("data: "):
                data_lines.append(line[len("data: ") :])
        assert event_name is not None, f"Missing event header in frame: {raw_frame!r}"
        frames.append((event_name, json.loads("\n".join(data_lines))))
    return frames


def test_query_stream_missing_api_key_rejected(client):
    """Missing X-API-Key is rejected with 401, matching POST /query."""
    response = client.post("/query/stream", json={"query": "What is attention?"})
    assert response.status_code == 401


def test_query_stream_invalid_api_key_rejected(client):
    """Invalid X-API-Key is rejected with 401, matching POST /query."""
    response = client.post(
        "/query/stream",
        json={"query": "What is attention?"},
        headers={"X-API-Key": "definitely-wrong-key"},
    )
    assert response.status_code == 401


def test_query_stream_validation_error(client):
    """Overly short queries are rejected before streaming begins."""
    response = client.post(
        "/query/stream",
        json={"query": "a"},
        headers={"X-API-Key": settings.API_KEY},
    )
    assert response.status_code == 422


def test_query_stream_headers_and_frame_order(client):
    """POST /query/stream returns SSE headers and emits citations -> tokens -> telemetry."""
    node = _make_node("Attention maps queries to keys and values.")
    mock_retriever = MagicMock()
    mock_retriever.retrieve.return_value = [node]

    mock_llm = MagicMock()
    mock_llm.stream_chat.return_value = iter(
        [
            _make_chunk("Attention "),
            _make_chunk("weights "),
            _make_chunk("relevance [1]."),
            _make_chunk("", cached_tokens=128),
        ]
    )

    with (
        patch.object(retrieval_service, "_retriever", mock_retriever),
        patch.object(retrieval_service, "_postprocessors", []),
        patch.object(llm_service, "_llm", mock_llm),
    ):
        response = client.post(
            "/query/stream",
            json={"query": "What is attention?"},
            headers={"X-API-Key": settings.API_KEY},
        )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.headers["x-accel-buffering"] == "no"
    assert response.headers["cache-control"] == "no-cache"

    frames = _parse_sse_frames(response.text)
    event_names = [name for name, _ in frames]
    assert event_names == ["citations", "token", "token", "token", "telemetry"]

    citations_payload = frames[0][1]
    assert len(citations_payload["sources"]) == 1
    assert citations_payload["sources"][0] == {
        "document_id": "doc-uuid-1",
        "filename": "paper.pdf",
        "score": 0.91,
        "text": "Attention maps queries to keys and values.",
    }

    reconstructed = "".join(payload["delta"] for name, payload in frames if name == "token")
    assert reconstructed == "Attention weights relevance [1]."

    telemetry = frames[-1][1]
    assert isinstance(telemetry["ttft_ms"], int)
    assert isinstance(telemetry["execution_time_ms"], int)
    assert isinstance(telemetry["retrieval_time_ms"], int)
    assert telemetry["cached_prompt_tokens"] == 128
    for key in ("prompt_tokens", "completion_tokens", "total_llm_tokens", "embedding_tokens"):
        assert isinstance(telemetry[key], int)


def test_retrieval_service_query_stream_captures_cached_tokens_from_final_usage_chunk():
    """query_stream captures cached_prompt_tokens from a trailing empty-delta usage chunk."""
    node = _make_node("FP8 KV cache enables prefix caching.")
    mock_retriever = MagicMock()
    mock_retriever.retrieve.return_value = [node]

    final_usage_chunk = ChatResponse(
        message=ChatMessage(role=MessageRole.ASSISTANT, content="Prefix caching."),
        delta="",
        raw={"usage": {"prompt_tokens_details": {"cached_tokens": 512}}},
    )
    mock_llm = MagicMock()
    mock_llm.stream_chat.return_value = iter(
        [
            _make_chunk("Prefix "),
            _make_chunk("caching."),
            final_usage_chunk,
        ]
    )

    with (
        patch.object(retrieval_service, "_retriever", mock_retriever),
        patch.object(retrieval_service, "_postprocessors", []),
        patch.object(llm_service, "_llm", mock_llm),
    ):
        events = list(retrieval_service.query_stream("How does prefix caching work?"))

    assert [name for name, _ in events] == ["citations", "token", "token", "telemetry"]
    telemetry = events[-1][1]
    assert telemetry["cached_prompt_tokens"] == 512
    assert isinstance(telemetry["ttft_ms"], int)


def test_query_stream_empty_retrieval(client):
    """Empty retrieval yields citations([]) -> token('Empty Response') -> telemetry."""
    mock_retriever = MagicMock()
    mock_retriever.retrieve.return_value = []
    mock_llm = MagicMock()

    with (
        patch.object(retrieval_service, "_retriever", mock_retriever),
        patch.object(retrieval_service, "_postprocessors", []),
        patch.object(llm_service, "_llm", mock_llm),
    ):
        response = client.post(
            "/query/stream",
            json={"query": "Unknown topic?"},
            headers={"X-API-Key": settings.API_KEY},
        )

    assert response.status_code == 200
    frames = _parse_sse_frames(response.text)
    assert [name for name, _ in frames] == ["citations", "token", "telemetry"]
    assert frames[0][1] == {"sources": []}
    assert frames[1][1] == {"delta": "Empty Response"}

    telemetry = frames[2][1]
    assert telemetry["ttft_ms"] is None
    assert telemetry["prompt_tokens"] == 0
    assert telemetry["completion_tokens"] == 0
    assert telemetry["total_llm_tokens"] == 0
    assert telemetry["cached_prompt_tokens"] is None
    mock_llm.stream_chat.assert_not_called()


def test_query_stream_mid_stream_exception_yields_error_event(client):
    """A mid-stream LLM failure emits an SSE error frame instead of breaking the stream."""
    node = _make_node("Source context.")
    mock_retriever = MagicMock()
    mock_retriever.retrieve.return_value = [node]

    def failing_stream(_messages):
        yield _make_chunk("Partial ")
        raise RuntimeError("vLLM connection reset")

    mock_llm = MagicMock()
    mock_llm.stream_chat.side_effect = failing_stream

    with (
        patch.object(retrieval_service, "_retriever", mock_retriever),
        patch.object(retrieval_service, "_postprocessors", []),
        patch.object(llm_service, "_llm", mock_llm),
    ):
        response = client.post(
            "/query/stream",
            json={"query": "What is in the source?"},
            headers={"X-API-Key": settings.API_KEY},
        )

    assert response.status_code == 200
    frames = _parse_sse_frames(response.text)
    assert [name for name, _ in frames] == ["citations", "token", "error"]
    assert frames[1][1] == {"delta": "Partial "}
    assert frames[2][1] == {"detail": "Failed to process query: vLLM connection reset"}


def test_query_stream_cors_preflight(client):
    """OPTIONS /query/stream allows Vite localhost origin and X-API-Key / Content-Type headers."""
    response = client.options(
        "/query/stream",
        headers={
            "Origin": "http://localhost:5173",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "X-API-Key, Content-Type",
        },
    )

    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == "http://localhost:5173"
    allowed_headers = {
        h.strip().lower() for h in response.headers["access-control-allow-headers"].split(",")
    }
    assert {"x-api-key", "content-type"}.issubset(allowed_headers)


def test_query_stream_empty_document_ids_returns_empty_retrieval(client):
    """Explicit document_ids=[] short-circuits retrieval without touching DB or LLM."""
    mock_retriever = MagicMock()
    mock_llm = MagicMock()

    with (
        patch.object(retrieval_service, "_retriever", mock_retriever),
        patch.object(retrieval_service, "_postprocessors", []),
        patch.object(llm_service, "_llm", mock_llm),
    ):
        response = client.post(
            "/query/stream",
            json={"query": "What is attention?", "document_ids": []},
            headers={"X-API-Key": settings.API_KEY},
        )

    assert response.status_code == 200
    frames = _parse_sse_frames(response.text)
    assert [name for name, _ in frames] == ["citations", "token", "telemetry"]
    assert frames[0][1] == {"sources": []}
    assert frames[1][1] == {"delta": "Empty Response"}
    mock_retriever.retrieve.assert_not_called()
    mock_llm.stream_chat.assert_not_called()


def test_query_stream_forwards_document_ids_to_service(client):
    """Non-empty document_ids are forwarded to retrieval_service.query_stream."""
    with patch("backend.app.api.queries.retrieval_service.query_stream") as mock_stream:
        mock_stream.return_value = iter(
            [
                ("citations", {"sources": []}),
                ("token", {"delta": "Scoped answer"}),
            ]
        )
        response = client.post(
            "/query/stream",
            json={"query": "What is attention?", "document_ids": ["doc-1", "doc-2"]},
            headers={"X-API-Key": settings.API_KEY},
        )

    assert response.status_code == 200
    mock_stream.assert_called_once_with("What is attention?", document_ids=["doc-1", "doc-2"])
