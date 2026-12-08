export const RAG_REFUSAL_PREFIX =
  "I cannot answer this based on the provided documents.";

export interface CitationSource {
  document_id: string;
  filename: string;
  score: number;
  text: string;
}

export interface TelemetryPayload {
  execution_time_ms: number;
  retrieval_time_ms: number;
  ttft_ms: number | null;
  prompt_tokens: number;
  completion_tokens: number;
  total_llm_tokens: number;
  embedding_tokens: number;
  cached_prompt_tokens: number | null;
}

export interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  sources?: CitationSource[];
  telemetry?: TelemetryPayload;
  error?: string;
  isStreaming?: boolean;
  wasAborted?: boolean;
}

export type DocumentStatus =
  | "PENDING"
  | "PROCESSING"
  | "READY"
  | "FAILED"
  | "skipped_duplicate";

export interface DocumentUploadResponse {
  document_id: string;
  filename: string;
  chunk_count: number;
  status: DocumentStatus;
  uploaded_at: string;
}

export interface DocumentStatusResponse {
  document_id: string;
  filename: string;
  chunk_count: number;
  status: Exclude<DocumentStatus, "skipped_duplicate">;
  error_message: string | null;
  created_at: string;
}

export interface DocumentListResponse {
  documents: DocumentStatusResponse[];
}

export interface DocumentRecord {
  document_id: string;
  filename: string;
  chunk_count: number;
  status: DocumentStatus;
  error_message?: string | null;
  duplicate?: boolean;
  uploaded_at: string;
}

export interface HealthResponse {
  status: string;
  service: string;
}

export interface RagStreamCallbacks {
  onCitations?: (sources: CitationSource[]) => void;
  onToken?: (delta: string) => void;
  onTelemetry?: (telemetry: TelemetryPayload) => void;
  onError?: (detail: string) => void;
}
