import json
import time
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import StreamingResponse

from backend.app.core.logging import logger
from backend.app.core.security import verify_api_key
from backend.app.rag.retrieval import retrieval_service
from backend.app.schemas.chat import Citation, QueryRequest, QueryResponse

router = APIRouter(tags=["Query & Retrieval"])


@router.post(
    "/query",
    response_model=QueryResponse,
    status_code=status.HTTP_200_OK,
    dependencies=[Depends(verify_api_key)],
)
def execute_query(request: QueryRequest):
    start_time = time.time()

    try:
        # Handoff to the RAG Engine
        result = (
            retrieval_service.query(request.query, document_ids=request.document_ids)
            if request.document_ids is not None
            else retrieval_service.query(request.query)
        )

        # Calculate execution time
        execution_time_ms = int((time.time() - start_time) * 1000)

        # Map raw dictionary sources to strict Pydantic Citation models
        citations = [
            Citation(
                document_id=source["document_id"],
                filename=source["filename"],
                text=source["text"],
                score=source["score"],
            )
            for source in result.get("sources", [])
        ]

        return QueryResponse(
            answer=result["answer"], sources=citations, execution_time_ms=execution_time_ms
        )

    except ValueError as e:
        logger.warning("RAG query rejected", extra={"error": str(e), "query": request.query})
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        logger.error("Unexpected RAG failure", extra={"error": str(e), "query": request.query})
        raise HTTPException(
            status_code=500, detail="Failed to process query against the document database."
        )


def format_sse(event: str, data: dict[str, Any]) -> str:
    """Serialize a server-sent event frame."""
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


@router.post(
    "/query/stream",
    status_code=status.HTTP_200_OK,
    dependencies=[Depends(verify_api_key)],
)
def execute_query_stream(request: QueryRequest):
    def event_stream():
        stream = (
            retrieval_service.query_stream(request.query, document_ids=request.document_ids)
            if request.document_ids is not None
            else retrieval_service.query_stream(request.query)
        )
        for event, payload in stream:
            yield format_sse(event, payload)

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
