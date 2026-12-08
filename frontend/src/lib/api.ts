import type {
  DocumentListResponse,
  DocumentStatusResponse,
  DocumentUploadResponse,
  HealthResponse,
} from "../types/rag";

export class ApiError extends Error {
  readonly status: number;

  constructor(status: number, message: string) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

function normalizeBaseUrl(baseUrl: string): string {
  return baseUrl.replace(/\/+$/, "");
}

async function parseErrorMessage(response: Response): Promise<string> {
  const raw = await response.text().catch(() => "");
  const trimmed = raw.trim();
  if (!trimmed) {
    return response.statusText || `HTTP ${response.status}`;
  }
  if (/^<!doctype\b|^<html\b/i.test(trimmed)) {
    return `API unavailable (HTTP ${response.status}) — backend may still be starting up`;
  }
  try {
    const parsed = JSON.parse(trimmed) as { detail?: unknown };
    if (typeof parsed.detail === "string" && parsed.detail.trim()) {
      return parsed.detail.trim();
    }
    if (Array.isArray(parsed.detail)) {
      return parsed.detail
        .map((item) =>
          typeof item === "object" && item && "msg" in item
            ? String((item as { msg: unknown }).msg)
            : JSON.stringify(item),
        )
        .join("; ");
    }
  } catch {
    // Non-JSON response body.
  }
  return trimmed;
}

export async function checkHealth(
  baseUrl: string,
  signal?: AbortSignal,
): Promise<HealthResponse> {
  const response = await fetch(`${normalizeBaseUrl(baseUrl)}/health`, {
    method: "GET",
    signal,
  });
  if (!response.ok) {
    throw new ApiError(response.status, await parseErrorMessage(response));
  }
  return (await response.json()) as HealthResponse;
}

export async function uploadDocument(
  baseUrl: string,
  apiKey: string,
  file: File,
): Promise<DocumentUploadResponse> {
  const formData = new FormData();
  formData.append("file", file);

  const response = await fetch(`${normalizeBaseUrl(baseUrl)}/documents/upload`, {
    method: "POST",
    headers: {
      "X-API-Key": apiKey,
    },
    body: formData,
  });

  if (!response.ok) {
    const detail = await parseErrorMessage(response);
    if (response.status === 401) {
      throw new ApiError(401, `Unauthorized: ${detail}`);
    }
    if (response.status === 409) {
      throw new ApiError(409, `Duplicate document: ${detail}`);
    }
    if (response.status === 413) {
      throw new ApiError(413, detail || "File exceeds 50MB limit.");
    }
    throw new ApiError(response.status, detail);
  }

  return (await response.json()) as DocumentUploadResponse;
}

export async function listDocuments(
  baseUrl: string,
  apiKey: string,
  signal?: AbortSignal,
): Promise<DocumentListResponse> {
  const response = await fetch(`${normalizeBaseUrl(baseUrl)}/documents`, {
    method: "GET",
    headers: {
      "X-API-Key": apiKey,
    },
    signal,
  });

  if (!response.ok) {
    throw new ApiError(response.status, await parseErrorMessage(response));
  }

  return (await response.json()) as DocumentListResponse;
}

export async function getDocumentStatus(
  baseUrl: string,
  apiKey: string,
  documentId: string,
  signal?: AbortSignal,
): Promise<DocumentStatusResponse> {
  const response = await fetch(
    `${normalizeBaseUrl(baseUrl)}/documents/${encodeURIComponent(documentId)}`,
    {
      method: "GET",
      headers: {
        "X-API-Key": apiKey,
      },
      signal,
    },
  );

  if (!response.ok) {
    throw new ApiError(response.status, await parseErrorMessage(response));
  }

  return (await response.json()) as DocumentStatusResponse;
}
