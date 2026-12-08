import { afterEach, describe, expect, it, vi } from "vitest";

import type { CitationSource, TelemetryPayload } from "../types/rag";
import { streamRagQuery } from "./sse";

function createChunkedResponse(
  chunks: string[],
  init: ResponseInit = {
    status: 200,
    headers: { "Content-Type": "text/event-stream" },
  },
): Response {
  const encoder = new TextEncoder();
  const stream = new ReadableStream<Uint8Array>({
    start(controller) {
      for (const chunk of chunks) {
        controller.enqueue(encoder.encode(chunk));
      }
      controller.close();
    },
  });
  return new Response(stream, init);
}

describe("streamRagQuery", () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("parses frames split arbitrarily mid-JSON across multiple TCP chunks", async () => {
    const fullStream = [
      'event: citations\ndata: {"sources":[{"document_id":"doc-1","filename":"paper.pdf","score":0.92,"text":"Multi-head attention uses 8 heads."}]}\n\n',
      'event: token\ndata: {"delta":"The base model "}\n\n',
      'event: token\ndata: {"delta":"uses 8 heads [1]."}\n\n',
      'event: telemetry\ndata: {"execution_time_ms":340,"retrieval_time_ms":85,"ttft_ms":42,"prompt_tokens":410,"completion_tokens":12,"total_llm_tokens":422,"embedding_tokens":9,"cached_prompt_tokens":384}\n\n',
    ].join("");

    // Slice into tiny 11-character fragments to force mid-JSON and mid-delimiter splits.
    const fragmented: string[] = [];
    for (let i = 0; i < fullStream.length; i += 11) {
      fragmented.push(fullStream.slice(i, i + 11));
    }

    const fetchMock = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValue(createChunkedResponse(fragmented));

    let receivedSources: CitationSource[] = [];
    const tokens: string[] = [];
    let receivedTelemetry: TelemetryPayload | undefined;
    const errors: string[] = [];

    await streamRagQuery({
      baseUrl: "/api",
      apiKey: "test-secret",
      query: "How many heads?",
      callbacks: {
        onCitations: (sources) => {
          receivedSources = sources;
        },
        onToken: (delta) => {
          tokens.push(delta);
        },
        onTelemetry: (telemetry) => {
          receivedTelemetry = telemetry;
        },
        onError: (detail) => {
          errors.push(detail);
        },
      },
    });

    expect(fetchMock).toHaveBeenCalledWith(
      "/api/query/stream",
      expect.objectContaining({
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Accept: "text/event-stream",
          "X-API-Key": "test-secret",
        },
      }),
    );
    expect(errors).toEqual([]);
    expect(receivedSources).toHaveLength(1);
    expect(receivedSources[0].filename).toBe("paper.pdf");
    expect(tokens.join("")).toBe("The base model uses 8 heads [1].");
    expect(receivedTelemetry).toEqual({
      execution_time_ms: 340,
      retrieval_time_ms: 85,
      ttft_ms: 42,
      prompt_tokens: 410,
      completion_tokens: 12,
      total_llm_tokens: 422,
      embedding_tokens: 9,
      cached_prompt_tokens: 384,
    });
  });

  it("emits multiple SSE frames arriving in a single chunk in exact order", async () => {
    const singleChunk =
      'event: citations\r\ndata: {"sources":[{"document_id":"d1","filename":"a.pdf","score":0.8,"text":"chunk"}]}\r\n\r\n' +
      'event: token\r\ndata: {"delta":"Hello "}\r\n\r\n' +
      'event: token\r\ndata: {"delta":"world [1]"}\r\n\r\n' +
      'event: telemetry\r\ndata: {"execution_time_ms":100,"retrieval_time_ms":30,"ttft_ms":20,"prompt_tokens":50,"completion_tokens":5,"total_llm_tokens":55,"embedding_tokens":4,"cached_prompt_tokens":null}\r\n\r\n';

    vi.spyOn(globalThis, "fetch").mockResolvedValue(
      createChunkedResponse([singleChunk]),
    );

    const order: string[] = [];
    await streamRagQuery({
      baseUrl: "/api/",
      apiKey: "key",
      query: "Hello?",
      callbacks: {
        onCitations: () => order.push("citations"),
        onToken: (delta) => order.push(`token:${delta}`),
        onTelemetry: () => order.push("telemetry"),
      },
    });

    expect(order).toEqual([
      "citations",
      "token:Hello ",
      "token:world [1]",
      "telemetry",
    ]);
  });

  it("invokes onError when an event: error frame is received", async () => {
    const chunks = [
      'event: citations\ndata: {"sources":[]}\n\n',
      'event: error\ndata: {"detail":"Failed to process query: vLLM timeout"}\n\n',
    ];
    vi.spyOn(globalThis, "fetch").mockResolvedValue(
      createChunkedResponse(chunks),
    );

    const onError = vi.fn();
    await streamRagQuery({
      baseUrl: "/api",
      apiKey: "key",
      query: "Timeout test",
      callbacks: { onError },
    });

    expect(onError).toHaveBeenCalledWith("Failed to process query: vLLM timeout");
  });

  it("throws a clear error on non-200 HTTP responses such as 401", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValue(
      new Response(JSON.stringify({ detail: "Invalid API Key" }), {
        status: 401,
        statusText: "Unauthorized",
        headers: { "Content-Type": "application/json" },
      }),
    );

    await expect(
      streamRagQuery({
        baseUrl: "/api",
        apiKey: "wrong",
        query: "What is attention?",
        callbacks: {},
      }),
    ).rejects.toThrow(/401.*Invalid API Key/i);
  });

  it("exits cleanly without throwing when aborted via AbortController", async () => {
    const controller = new AbortController();
    const encoder = new TextEncoder();

    const stream = new ReadableStream<Uint8Array>({
      start(streamController) {
        streamController.enqueue(
          encoder.encode('event: token\ndata: {"delta":"First "}\n\n'),
        );
      },
    });

    vi.spyOn(globalThis, "fetch").mockResolvedValue(
      new Response(stream, {
        status: 200,
        headers: { "Content-Type": "text/event-stream" },
      }),
    );

    const tokens: string[] = [];
    const onError = vi.fn();

    await streamRagQuery({
      baseUrl: "/api",
      apiKey: "key",
      query: "Abort test",
      signal: controller.signal,
      callbacks: {
        onToken: (delta) => {
          tokens.push(delta);
          controller.abort();
        },
        onError,
      },
    });

    expect(tokens).toEqual(["First "]);
    expect(onError).not.toHaveBeenCalled();
  });

  it("serializes document_ids in the POST body when provided and omits it otherwise", async () => {
    const fetchMock = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValueOnce(
        createChunkedResponse(['event: citations\ndata: {"sources":[]}\n\n']),
      )
      .mockResolvedValueOnce(
        createChunkedResponse(['event: citations\ndata: {"sources":[]}\n\n']),
      );

    await streamRagQuery({
      baseUrl: "/api",
      apiKey: "key",
      query: "Scoped question",
      documentIds: ["doc-1", "doc-2"],
      callbacks: {},
    });

    const firstInit = fetchMock.mock.calls[0][1] as RequestInit;
    expect(JSON.parse(String(firstInit.body))).toEqual({
      query: "Scoped question",
      document_ids: ["doc-1", "doc-2"],
    });

    await streamRagQuery({
      baseUrl: "/api",
      apiKey: "key",
      query: "Unscoped question",
      callbacks: {},
    });

    const secondInit = fetchMock.mock.calls[1][1] as RequestInit;
    expect(JSON.parse(String(secondInit.body))).toEqual({
      query: "Unscoped question",
    });
  });

  it("formats HTML 502 gateway pages as a clean unavailable message without HTML tags", async () => {
    const html502 =
      "<html>\n<head><title>502 Bad Gateway</title></head>\n<body><center><h1>502 Bad Gateway</h1></center></body>\n</html>";

    vi.spyOn(globalThis, "fetch").mockResolvedValue(
      new Response(html502, {
        status: 502,
        statusText: "Bad Gateway",
        headers: { "Content-Type": "text/html" },
      }),
    );

    let caught: Error | undefined;
    try {
      await streamRagQuery({
        baseUrl: "/api",
        apiKey: "key",
        query: "Hello?",
        callbacks: {},
      });
    } catch (err) {
      caught = err as Error;
    }

    expect(caught).toBeInstanceOf(Error);
    expect(caught?.message).toBe(
      "API unavailable (HTTP 502) — backend may still be starting up",
    );
    expect(caught?.message.toLowerCase()).not.toContain("<html");
  });
});
