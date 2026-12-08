import {
  AlertCircle,
  CheckCircle2,
  Clock,
  FileText,
  Loader2,
  RefreshCw,
  UploadCloud,
  X,
} from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";

import { ApiError, getDocumentStatus, uploadDocument } from "../lib/api";
import type { DocumentRecord, DocumentStatus } from "../types/rag";

const POLL_INTERVAL_MS = 1500;

interface DocumentSidebarProps {
  apiBaseUrl: string;
  apiKey: string;
  documents: DocumentRecord[];
  isLoadingDocuments: boolean;
  loadError: string | null;
  selectedDocIds: Set<string>;
  onRefreshDocuments: () => void;
  onUpsertDocument: (doc: DocumentRecord) => void;
  onUpdateDocument: (
    documentId: string,
    patch: Partial<Pick<DocumentRecord, "status" | "chunk_count" | "error_message">>,
  ) => void;
  onToggleSelectDoc: (documentId: string) => void;
  onSelectAllReady: () => void;
  onSelectNone: () => void;
}

function isTerminalStatus(status: DocumentStatus): boolean {
  return status === "READY" || status === "FAILED";
}

function StatusBadge({ status }: { status: DocumentStatus }) {
  switch (status) {
    case "READY":
      return (
        <span className="inline-flex items-center gap-1 rounded-full border border-emerald-500/30 bg-emerald-500/10 px-2 py-0.5 text-[11px] font-medium text-emerald-300">
          <CheckCircle2 className="h-3 w-3" />
          READY
        </span>
      );
    case "FAILED":
      return (
        <span className="inline-flex items-center gap-1 rounded-full border border-rose-500/30 bg-rose-500/10 px-2 py-0.5 text-[11px] font-medium text-rose-300">
          <AlertCircle className="h-3 w-3" />
          FAILED
        </span>
      );
    case "PROCESSING":
      return (
        <span className="inline-flex items-center gap-1 rounded-full border border-sky-500/30 bg-sky-500/10 px-2 py-0.5 text-[11px] font-medium text-sky-300">
          <Loader2 className="h-3 w-3 animate-spin" />
          PROCESSING
        </span>
      );
    case "skipped_duplicate":
      return (
        <span className="inline-flex items-center gap-1 rounded-full border border-slate-600/50 bg-slate-800 px-2 py-0.5 text-[11px] font-medium text-slate-300">
          <CheckCircle2 className="h-3 w-3" />
          DUPLICATE
        </span>
      );
    case "PENDING":
    default:
      return (
        <span className="inline-flex items-center gap-1 rounded-full border border-amber-500/30 bg-amber-500/10 px-2 py-0.5 text-[11px] font-medium text-amber-300">
          <Clock className="h-3 w-3 animate-pulse" />
          PENDING
        </span>
      );
  }
}

export function DocumentSidebar({
  apiBaseUrl,
  apiKey,
  documents,
  isLoadingDocuments,
  loadError,
  selectedDocIds,
  onRefreshDocuments,
  onUpsertDocument,
  onUpdateDocument,
  onToggleSelectDoc,
  onSelectAllReady,
  onSelectNone,
}: DocumentSidebarProps) {
  const [isDragging, setIsDragging] = useState(false);
  const [isUploading, setIsUploading] = useState(false);
  const [uploadError, setUploadError] = useState<string | null>(null);
  const [uploadNotice, setUploadNotice] = useState<string | null>(null);

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const pollTimersRef = useRef<Map<string, number>>(new Map());
  const mountedRef = useRef(true);
  const apiKeyRef = useRef(apiKey);
  apiKeyRef.current = apiKey;

  const stopPolling = useCallback((documentId: string) => {
    const timer = pollTimersRef.current.get(documentId);
    if (timer !== undefined) {
      window.clearTimeout(timer);
      pollTimersRef.current.delete(documentId);
    }
  }, []);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      for (const timer of pollTimersRef.current.values()) {
        window.clearTimeout(timer);
      }
      pollTimersRef.current.clear();
    };
  }, []);

  const schedulePoll = useCallback(
    (documentId: string, delayMs = POLL_INTERVAL_MS) => {
      stopPolling(documentId);
      const timer = window.setTimeout(async () => {
        pollTimersRef.current.delete(documentId);
        if (!mountedRef.current || !apiKeyRef.current.trim()) {
          return;
        }
        try {
          const latest = await getDocumentStatus(
            apiBaseUrl,
            apiKeyRef.current.trim(),
            documentId,
          );
          if (!mountedRef.current) {
            return;
          }
          onUpdateDocument(documentId, {
            status: latest.status,
            chunk_count: latest.chunk_count,
            error_message: latest.error_message,
          });
          if (!isTerminalStatus(latest.status)) {
            schedulePoll(documentId, POLL_INTERVAL_MS);
          }
        } catch (err) {
          if (!mountedRef.current) {
            return;
          }
          if (err instanceof ApiError && (err.status === 401 || err.status === 404)) {
            setUploadError(`Status polling stopped: ${err.message}`);
            return;
          }
          schedulePoll(documentId, POLL_INTERVAL_MS * 2);
        }
      }, delayMs);
      pollTimersRef.current.set(documentId, timer);
    },
    [apiBaseUrl, onUpdateDocument, stopPolling],
  );

  // Automatically poll any fetched or uploaded document that is still PENDING / PROCESSING.
  useEffect(() => {
    if (!apiKey.trim()) {
      return;
    }
    for (const doc of documents) {
      if (
        (doc.status === "PENDING" || doc.status === "PROCESSING") &&
        !pollTimersRef.current.has(doc.document_id)
      ) {
        schedulePoll(doc.document_id, POLL_INTERVAL_MS);
      }
    }
  }, [apiKey, documents, schedulePoll]);

  const handleFile = useCallback(
    async (file: File) => {
      setUploadError(null);
      setUploadNotice(null);

      if (!file.name.toLowerCase().endsWith(".pdf")) {
        setUploadError("Only PDF files (.pdf) are accepted.");
        return;
      }
      if (!apiKey.trim()) {
        setUploadError("Enter your X-API-Key in the top bar before uploading.");
        return;
      }

      setIsUploading(true);
      try {
        const result = await uploadDocument(apiBaseUrl, apiKey.trim(), file);
        const isDuplicate = result.status === "skipped_duplicate";

        const record: DocumentRecord = {
          document_id: result.document_id,
          filename: result.filename,
          chunk_count: result.chunk_count,
          status: result.status,
          duplicate: isDuplicate,
          uploaded_at: result.uploaded_at,
        };

        onUpsertDocument(record);

        if (isDuplicate) {
          setUploadNotice(
            `"${result.filename}" is already indexed (duplicate skipped).`,
          );
          schedulePoll(result.document_id, 0);
        } else if (!isTerminalStatus(result.status)) {
          schedulePoll(result.document_id, POLL_INTERVAL_MS);
        }
      } catch (err) {
        const message =
          err instanceof Error ? err.message : "Failed to upload PDF.";
        setUploadError(message);
      } finally {
        setIsUploading(false);
        if (fileInputRef.current) {
          fileInputRef.current.value = "";
        }
      }
    },
    [apiBaseUrl, apiKey, onUpsertDocument, schedulePoll],
  );

  const onDrop = (event: React.DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    setIsDragging(false);
    const file = event.dataTransfer.files?.[0];
    if (file) {
      void handleFile(file);
    }
  };

  const readyDocs = documents.filter((doc) => doc.status === "READY");
  const selectedReadyCount = readyDocs.filter((doc) =>
    selectedDocIds.has(doc.document_id),
  ).length;

  return (
    <aside className="flex w-full flex-col border-b border-slate-800 bg-slate-900/50 lg:w-80 lg:shrink-0 lg:border-r lg:border-b-0">
      <div className="border-b border-slate-800 px-4 py-3">
        <h2 className="text-xs font-semibold tracking-wider text-slate-300 uppercase">
          Document Ingestion
        </h2>
        <p className="mt-0.5 text-xs text-slate-500">
          Async PDF staging &amp; pgvector indexing
        </p>
      </div>

      <div className="p-4">
        <div
          role="button"
          tabIndex={0}
          onClick={() => fileInputRef.current?.click()}
          onKeyDown={(event) => {
            if (event.key === "Enter" || event.key === " ") {
              event.preventDefault();
              fileInputRef.current?.click();
            }
          }}
          onDragOver={(event) => {
            event.preventDefault();
            setIsDragging(true);
          }}
          onDragLeave={() => setIsDragging(false)}
          onDrop={onDrop}
          className={`flex cursor-pointer flex-col items-center justify-center rounded-lg border border-dashed px-4 py-6 text-center transition ${
            isDragging
              ? "border-sky-400 bg-sky-500/10"
              : "border-slate-700 bg-slate-950/60 hover:border-slate-500 hover:bg-slate-900/70"
          }`}
        >
          {isUploading ? (
            <Loader2 className="mb-2 h-6 w-6 animate-spin text-sky-400" />
          ) : (
            <UploadCloud className="mb-2 h-6 w-6 text-slate-400" />
          )}
          <span className="text-xs font-medium text-slate-200">
            {isUploading ? "Uploading PDF…" : "Drop a PDF or click to browse"}
          </span>
          <span className="mt-1 text-[11px] text-slate-500">
            PDF only · up to 50 MB
          </span>
          <input
            ref={fileInputRef}
            type="file"
            accept=".pdf,application/pdf"
            className="hidden"
            onChange={(event) => {
              const file = event.target.files?.[0];
              if (file) {
                void handleFile(file);
              }
            }}
          />
        </div>

        {uploadError && (
          <div className="mt-3 flex items-start justify-between gap-2 rounded-md border border-rose-500/30 bg-rose-500/10 px-3 py-2 text-xs text-rose-200">
            <div className="flex items-start gap-2">
              <AlertCircle className="mt-0.5 h-3.5 w-3.5 shrink-0 text-rose-400" />
              <span>{uploadError}</span>
            </div>
            <button
              type="button"
              onClick={() => setUploadError(null)}
              aria-label="Dismiss error"
              className="text-rose-300/70 hover:text-rose-200"
            >
              <X className="h-3.5 w-3.5" />
            </button>
          </div>
        )}

        {uploadNotice && (
          <div className="mt-3 flex items-start justify-between gap-2 rounded-md border border-sky-500/30 bg-sky-500/10 px-3 py-2 text-xs text-sky-200">
            <span>{uploadNotice}</span>
            <button
              type="button"
              onClick={() => setUploadNotice(null)}
              aria-label="Dismiss notice"
              className="text-sky-300/70 hover:text-sky-200"
            >
              <X className="h-3.5 w-3.5" />
            </button>
          </div>
        )}
      </div>

      <div className="flex-1 overflow-y-auto px-4 pb-4">
        <div className="mb-2 flex items-center justify-between gap-2">
          <div className="flex items-center gap-1.5">
            <span className="text-[11px] font-medium tracking-wider text-slate-400 uppercase">
              Indexed Documents
            </span>
            <span className="font-mono text-[11px] text-slate-500">
              ({documents.length})
            </span>
          </div>

          <div className="flex items-center gap-2">
            {readyDocs.length > 0 && (
              <div className="flex items-center gap-1.5 text-[11px]">
                <button
                  type="button"
                  onClick={onSelectAllReady}
                  disabled={selectedReadyCount === readyDocs.length}
                  className="text-sky-400 transition hover:text-sky-300 disabled:cursor-default disabled:text-slate-600"
                >
                  All
                </button>
                <span className="text-slate-700">/</span>
                <button
                  type="button"
                  onClick={onSelectNone}
                  disabled={selectedReadyCount === 0}
                  className="text-sky-400 transition hover:text-sky-300 disabled:cursor-default disabled:text-slate-600"
                >
                  None
                </button>
              </div>
            )}

            <button
              type="button"
              onClick={onRefreshDocuments}
              disabled={!apiKey.trim() || isLoadingDocuments}
              title="Refresh indexed documents"
              aria-label="Refresh indexed documents"
              className="rounded p-1 text-slate-400 transition hover:bg-slate-800 hover:text-slate-200 disabled:cursor-not-allowed disabled:opacity-40"
            >
              <RefreshCw
                className={`h-3 w-3 ${isLoadingDocuments ? "animate-spin" : ""}`}
              />
            </button>
          </div>
        </div>

        {loadError && (
          <div className="mb-2.5 flex items-start gap-2 rounded-md border border-rose-500/30 bg-rose-500/10 px-2.5 py-2 text-[11px] text-rose-200">
            <AlertCircle className="mt-0.5 h-3.5 w-3.5 shrink-0 text-rose-400" />
            <span>{loadError}</span>
          </div>
        )}

        {documents.length === 0 ? (
          <div className="rounded-lg border border-slate-800/80 bg-slate-950/40 px-3 py-4 text-center text-xs text-slate-500">
            {!apiKey.trim()
              ? "Enter your X-API-Key to load indexed documents."
              : isLoadingDocuments
                ? "Loading indexed documents…"
                : "No indexed documents yet. Upload a PDF above to get started."}
          </div>
        ) : (
          <ul className="space-y-2">
            {documents.map((doc) => {
              const isReady = doc.status === "READY";
              const isSelected = isReady && selectedDocIds.has(doc.document_id);

              return (
                <li
                  key={doc.document_id}
                  onClick={
                    isReady
                      ? () => onToggleSelectDoc(doc.document_id)
                      : undefined
                  }
                  className={`rounded-lg border p-3 transition ${
                    isReady
                      ? isSelected
                        ? "cursor-pointer border-sky-500/40 bg-slate-950/90 hover:border-sky-500/60"
                        : "cursor-pointer border-slate-800/80 bg-slate-950/40 opacity-70 hover:border-slate-700 hover:opacity-100"
                      : "border-slate-800 bg-slate-950/70"
                  }`}
                >
                  <div className="flex items-start justify-between gap-2">
                    <div className="flex min-w-0 items-center gap-2">
                      {isReady ? (
                        <input
                          type="checkbox"
                          checked={isSelected}
                          onChange={() => onToggleSelectDoc(doc.document_id)}
                          onClick={(event) => event.stopPropagation()}
                          aria-label={`Include ${doc.filename} in search scope`}
                          className="h-3.5 w-3.5 shrink-0 cursor-pointer rounded border-slate-600 bg-slate-900 accent-sky-500"
                        />
                      ) : (
                        <FileText className="h-4 w-4 shrink-0 text-slate-400" />
                      )}
                      <span
                        title={doc.filename}
                        className="truncate text-xs font-medium text-slate-200"
                      >
                        {doc.filename}
                      </span>
                    </div>
                    <StatusBadge status={doc.status} />
                  </div>

                  <div className="mt-2 flex items-center justify-between font-mono text-[11px] text-slate-500">
                    <span title={doc.document_id}>
                      id: {doc.document_id.slice(0, 8)}
                    </span>
                    {doc.chunk_count > 0 && (
                      <span className="text-slate-400">
                        {doc.chunk_count} chunks
                      </span>
                    )}
                  </div>

                  {doc.error_message && (
                    <p className="mt-1.5 text-[11px] text-rose-300">
                      {doc.error_message}
                    </p>
                  )}
                </li>
              );
            })}
          </ul>
        )}
      </div>
    </aside>
  );
}
