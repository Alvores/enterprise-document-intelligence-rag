import type {
  CitationSource,
  RagStreamCallbacks,
  TelemetryPayload,
} from "../types/rag";

export interface StreamRagQueryParams {
  baseUrl: string;
  apiKey: string;
  query: string;
  documentIds?: string[];
  signal?: AbortSignal;
  callbacks: RagStreamCallbacks;
}

function isAbortError(error: unknown): boolean {
  if (!error || typeof error !== "object") {
    return false;
  }
  return "name" in error && (error as { name?: string }).name === "AbortError";
}

function isHtmlResponseBody(body: string): boolean {
  return /^<!doctype\b|^<html\b/i.test(body.trim());
}

function extractErrorDetail(rawBody: string, fallback: string, status?: number): string {
  const trimmed = rawBody.trim();
  if (!trimmed) {
    return fallback;
  }
  if (isHtmlResponseBody(trimmed)) {
    const label = status !== undefined ? `HTTP ${status}` : fallback;
    return `API unavailable (${label}) — backend may still be starting up`;
  }
  try {
    const parsed = JSON.parse(trimmed) as {
      detail?: string | Array<{ msg?: string; loc?: Array<string | number> }>;
    };
    if (typeof parsed.detail === "string" && parsed.detail.trim()) {
      return parsed.detail.trim();
    }
    if (Array.isArray(parsed.detail) && parsed.detail.length > 0) {
      return parsed.detail
        .map((item) => item.msg ?? JSON.stringify(item))
        .join("; ");
    }
  } catch {
    // Plain-text response body; fall through.
  }
  return trimmed;
}

function formatHttpError(status: number, statusText: string, rawBody: string): Error {
  if (isHtmlResponseBody(rawBody)) {
    return new Error(
      `API unavailable (HTTP ${status}) — backend may still be starting up`,
    );
  }
  const detail = extractErrorDetail(rawBody, statusText || "Request failed", status);
  if (status === 401) {
    return new Error(`Unauthorized (401): ${detail}`);
  }
  if (status === 422) {
    return new Error(`Validation error (422): ${detail}`);
  }
  return new Error(`HTTP ${status}: ${detail}`);
}

function dispatchSseFrame(rawFrame: string, callbacks: RagStreamCallbacks): void {
  const lines = rawFrame.split("\n");
  let eventName = "message";
  const dataLines: string[] = [];

  for (const line of lines) {
    if (!line || line.startsWith(":")) {
      continue;
    }
    if (line.startsWith("event:")) {
      eventName = line.slice(6).trim();
    } else if (line.startsWith("data:")) {
      const value = line.startsWith("data: ") ? line.slice(6) : line.slice(5);
      dataLines.push(value);
    }
  }

  if (dataLines.length === 0) {
    return;
  }

  const rawData = dataLines.join("\n");
  let payload: unknown;
  try {
    payload = JSON.parse(rawData);
  } catch {
    callbacks.onError?.(`Malformed SSE payload for event "${eventName}".`);
    return;
  }

  switch (eventName) {
    case "citations": {
      const data = payload as { sources?: CitationSource[] };
      callbacks.onCitations?.(Array.isArray(data.sources) ? data.sources : []);
      break;
    }
    case "token": {
      const data = payload as { delta?: string };
      if (typeof data.delta === "string") {
        callbacks.onToken?.(data.delta);
      }
      break;
    }
    case "telemetry": {
      callbacks.onTelemetry?.(payload as TelemetryPayload);
      break;
    }
    case "error": {
      const data = payload as { detail?: string };
      callbacks.onError?.(data.detail ?? "Stream failed.");
      break;
    }
    default:
      break;
  }
}

/**
 * Streams grounded RAG responses over POST /query/stream using Fetch ReadableStream.
 * Returns cleanly without throwing when aborted via the provided AbortSignal.
 */
export async function streamRagQuery({
  baseUrl,
  apiKey,
  query,
  documentIds,
  signal,
  callbacks,
}: StreamRagQueryParams): Promise<void> {
  if (signal?.aborted) {
    return;
  }

  const normalizedBase = baseUrl.replace(/\/+$/, "");
  const requestBody: { query: string; document_ids?: string[] } = { query };
  if (documentIds !== undefined) {
    requestBody.document_ids = documentIds;
  }

  let response: Response;
  try {
    response = await fetch(`${normalizedBase}/query/stream`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Accept: "text/event-stream",
        "X-API-Key": apiKey,
      },
      body: JSON.stringify(requestBody),
      signal,
    });
  } catch (error) {
    if (signal?.aborted || isAbortError(error)) {
      return;
    }
    throw error;
  }

  if (!response.ok) {
    const errorBody = await response.text().catch(() => "");
    throw formatHttpError(response.status, response.statusText, errorBody);
  }

  if (!response.body) {
    throw new Error("Streaming response body is unavailable.");
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";

  const handleAbort = () => {
    void reader.cancel().catch(() => {});
  };
  signal?.addEventListener("abort", handleAbort, { once: true });

  try {
    while (true) {
      if (signal?.aborted) {
        return;
      }
      const { value, done } = await reader.read();
      if (done) {
        buffer += decoder.decode();
        buffer = buffer.replace(/\r\n/g, "\n");
        if (buffer.trim()) {
          for (const frame of buffer.split("\n\n")) {
            if (frame.trim()) {
              dispatchSseFrame(frame, callbacks);
            }
          }
        }
        break;
      }

      buffer += decoder.decode(value, { stream: true });
      buffer = buffer.replace(/\r\n/g, "\n");

      const parts = buffer.split("\n\n");
      buffer = parts.pop() ?? "";
      for (const frame of parts) {
        if (frame.trim()) {
          dispatchSseFrame(frame, callbacks);
        }
      }
    }
  } catch (error) {
    if (signal?.aborted || isAbortError(error)) {
      return;
    }
    throw error;
  } finally {
    signal?.removeEventListener("abort", handleAbort);
    try {
      reader.releaseLock();
    } catch {
      // Lock already released.
    }
  }
}
