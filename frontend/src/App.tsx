import {
  AlertTriangle,
  ArrowUp,
  Filter,
  MessageSquareText,
  Square,
  Trash2,
} from "lucide-react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";

import { DocumentSidebar } from "./components/DocumentSidebar";
import { HeaderBar, type HealthState } from "./components/HeaderBar";
import { MessageBubble } from "./components/MessageBubble";
import { checkHealth, listDocuments } from "./lib/api";
import { streamRagQuery } from "./lib/sse";
import type { ChatMessage, DocumentRecord } from "./types/rag";

const API_BASE_URL = (import.meta.env.VITE_API_BASE_URL || "/api").trim();
const SESSION_API_KEY_STORAGE = "rag_workbench_api_key";

const SAMPLE_QUERIES = [
  {
    label: "Attention heads",
    query: "How many attention heads does the base Transformer model use?",
    tag: "Grounded",
  },
  {
    label: "Scaled dot-product",
    query: "What is scaled dot-product attention?",
    tag: "Grounded",
  },
  {
    label: "Out-of-corpus refusal",
    query: "What was Apple's Q4 2025 revenue?",
    tag: "Refusal test",
  },
];

function getInitialApiKey(): string {
  try {
    const saved = window.sessionStorage.getItem(SESSION_API_KEY_STORAGE);
    if (saved !== null) {
      return saved;
    }
  } catch {
    // sessionStorage may be unavailable in restricted contexts.
  }
  return import.meta.env.VITE_API_KEY || "";
}

function makeMessageId(): string {
  return `${Date.now()}-${Math.random().toString(36).slice(2, 8)}`;
}

export default function App() {
  const [apiKey, setApiKey] = useState<string>(getInitialApiKey);
  const [health, setHealth] = useState<HealthState>("checking");
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [input, setInput] = useState("");
  const [isStreaming, setIsStreaming] = useState(false);

  const [documents, setDocuments] = useState<DocumentRecord[]>([]);
  const [isLoadingDocuments, setIsLoadingDocuments] = useState(false);
  const [documentsError, setDocumentsError] = useState<string | null>(null);
  const [selectedDocIds, setSelectedDocIds] = useState<Set<string>>(
    () => new Set(),
  );

  const knownReadyIdsRef = useRef<Set<string>>(new Set());
  const isFirstKeyEffectRef = useRef(true);
  const abortControllerRef = useRef<AbortController | null>(null);
  const messagesEndRef = useRef<HTMLDivElement | null>(null);

  const handleApiKeyChange = (value: string) => {
    setApiKey(value);
    try {
      if (value) {
        window.sessionStorage.setItem(SESSION_API_KEY_STORAGE, value);
      } else {
        window.sessionStorage.removeItem(SESSION_API_KEY_STORAGE);
      }
    } catch {
      // Ignore storage failures.
    }
  };

  const refreshHealth = useCallback(async () => {
    setHealth("checking");
    try {
      const data = await checkHealth(API_BASE_URL);
      setHealth(data.status === "ok" ? "online" : "offline");
    } catch {
      setHealth("offline");
    }
  }, []);

  const syncReadySelection = useCallback((records: DocumentRecord[]) => {
    const currentReadyIds = new Set(
      records.filter((doc) => doc.status === "READY").map((doc) => doc.document_id),
    );
    const newlyReady: string[] = [];
    for (const id of currentReadyIds) {
      if (!knownReadyIdsRef.current.has(id)) {
        newlyReady.push(id);
        knownReadyIdsRef.current.add(id);
      }
    }
    for (const id of Array.from(knownReadyIdsRef.current)) {
      if (!currentReadyIds.has(id)) {
        knownReadyIdsRef.current.delete(id);
      }
    }

    setSelectedDocIds((prev) => {
      const next = new Set<string>();
      for (const id of prev) {
        if (currentReadyIds.has(id)) {
          next.add(id);
        }
      }
      for (const id of newlyReady) {
        next.add(id);
      }
      return next;
    });
  }, []);

  const fetchDocumentLibrary = useCallback(
    async (keyToUse: string, signal?: AbortSignal) => {
      const trimmed = keyToUse.trim();
      if (!trimmed) {
        setDocuments([]);
        setDocumentsError(null);
        knownReadyIdsRef.current.clear();
        setSelectedDocIds(new Set());
        return;
      }

      setIsLoadingDocuments(true);
      setDocumentsError(null);
      try {
        const res = await listDocuments(API_BASE_URL, trimmed, signal);
        if (signal?.aborted) {
          return;
        }
        const mapped: DocumentRecord[] = res.documents.map((doc) => ({
          document_id: doc.document_id,
          filename: doc.filename,
          chunk_count: doc.chunk_count,
          status: doc.status,
          error_message: doc.error_message,
          uploaded_at: doc.created_at,
        }));
        setDocuments(mapped);
        syncReadySelection(mapped);
      } catch (err) {
        if (signal?.aborted) {
          return;
        }
        const detail =
          err instanceof Error ? err.message : "Failed to load documents.";
        setDocumentsError(detail);
      } finally {
        if (!signal?.aborted) {
          setIsLoadingDocuments(false);
        }
      }
    },
    [syncReadySelection],
  );

  // Auto-load indexed documents on mount (immediately if key restored) or after key edit (debounced).
  useEffect(() => {
    const controller = new AbortController();
    const delayMs = isFirstKeyEffectRef.current ? 0 : 400;
    isFirstKeyEffectRef.current = false;

    const timer = window.setTimeout(() => {
      void fetchDocumentLibrary(apiKey, controller.signal);
    }, delayMs);

    return () => {
      window.clearTimeout(timer);
      controller.abort();
    };
  }, [apiKey, fetchDocumentLibrary]);

  useEffect(() => {
    void refreshHealth();
    return () => {
      abortControllerRef.current?.abort();
    };
  }, [refreshHealth]);

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages]);

  const handleUpsertDocument = useCallback(
    (record: DocumentRecord) => {
      setDocuments((prev) => {
        const next = [
          record,
          ...prev.filter((doc) => doc.document_id !== record.document_id),
        ];
        syncReadySelection(next);
        return next;
      });
    },
    [syncReadySelection],
  );

  const handleUpdateDocument = useCallback(
    (
      documentId: string,
      patch: Partial<
        Pick<DocumentRecord, "status" | "chunk_count" | "error_message">
      >,
    ) => {
      setDocuments((prev) => {
        const next = prev.map((doc) =>
          doc.document_id === documentId ? { ...doc, ...patch } : doc,
        );
        syncReadySelection(next);
        return next;
      });
    },
    [syncReadySelection],
  );

  const readyDocs = useMemo(
    () => documents.filter((doc) => doc.status === "READY"),
    [documents],
  );

  const selectedReadyDocs = useMemo(
    () => readyDocs.filter((doc) => selectedDocIds.has(doc.document_id)),
    [readyDocs, selectedDocIds],
  );

  const noDocsSelected =
    readyDocs.length > 0 && selectedReadyDocs.length === 0;

  const handleToggleSelectDoc = useCallback((documentId: string) => {
    setSelectedDocIds((prev) => {
      const next = new Set(prev);
      if (next.has(documentId)) {
        next.delete(documentId);
      } else {
        next.add(documentId);
      }
      return next;
    });
  }, []);

  const handleSelectAllReady = useCallback(() => {
    setSelectedDocIds(new Set(readyDocs.map((doc) => doc.document_id)));
  }, [readyDocs]);

  const handleSelectNone = useCallback(() => {
    setSelectedDocIds(new Set());
  }, []);

  const updateAssistantMessage = useCallback(
    (id: string, updater: (msg: ChatMessage) => ChatMessage) => {
      setMessages((prev) =>
        prev.map((msg) => (msg.id === id ? updater(msg) : msg)),
      );
    },
    [],
  );

  const sendQuery = useCallback(
    async (rawQuery: string) => {
      const trimmed = rawQuery.trim();
      if (!trimmed || isStreaming || noDocsSelected) {
        return;
      }

      const userId = makeMessageId();
      const assistantId = makeMessageId();

      setMessages((prev) => [
        ...prev,
        { id: userId, role: "user", content: trimmed },
        { id: assistantId, role: "assistant", content: "", isStreaming: true },
      ]);
      setInput("");

      if (!apiKey.trim()) {
        updateAssistantMessage(assistantId, (msg) => ({
          ...msg,
          isStreaming: false,
          error: "Missing API key. Enter your X-API-Key in the top bar.",
        }));
        return;
      }

      const scopedDocumentIds =
        readyDocs.length > 0 && selectedReadyDocs.length < readyDocs.length
          ? selectedReadyDocs.map((doc) => doc.document_id)
          : undefined;

      const controller = new AbortController();
      abortControllerRef.current = controller;
      setIsStreaming(true);

      try {
        await streamRagQuery({
          baseUrl: API_BASE_URL,
          apiKey: apiKey.trim(),
          query: trimmed,
          documentIds: scopedDocumentIds,
          signal: controller.signal,
          callbacks: {
            onCitations: (sources) => {
              updateAssistantMessage(assistantId, (msg) => ({
                ...msg,
                sources,
              }));
            },
            onToken: (delta) => {
              updateAssistantMessage(assistantId, (msg) => ({
                ...msg,
                content: msg.content + delta,
              }));
            },
            onTelemetry: (telemetry) => {
              updateAssistantMessage(assistantId, (msg) => ({
                ...msg,
                telemetry,
              }));
            },
            onError: (detail) => {
              updateAssistantMessage(assistantId, (msg) => ({
                ...msg,
                error: detail,
              }));
            },
          },
        });

        if (controller.signal.aborted) {
          updateAssistantMessage(assistantId, (msg) => ({
            ...msg,
            wasAborted: true,
          }));
        }
      } catch (err) {
        const detail =
          err instanceof Error ? err.message : "Failed to stream response.";
        updateAssistantMessage(assistantId, (msg) => ({
          ...msg,
          error: detail,
        }));
      } finally {
        if (abortControllerRef.current === controller) {
          abortControllerRef.current = null;
        }
        setIsStreaming(false);
        updateAssistantMessage(assistantId, (msg) => ({
          ...msg,
          isStreaming: false,
        }));
      }
    },
    [
      apiKey,
      isStreaming,
      noDocsSelected,
      readyDocs.length,
      selectedReadyDocs,
      updateAssistantMessage,
    ],
  );

  const handleStop = () => {
    abortControllerRef.current?.abort();
  };

  const handleSubmit = (event: React.FormEvent) => {
    event.preventDefault();
    void sendQuery(input);
  };

  const handleKeyDown = (event: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      void sendQuery(input);
    }
  };

  const scopeLabel = useMemo(() => {
    if (readyDocs.length === 0) {
      return null;
    }
    if (selectedReadyDocs.length === 0) {
      return null;
    }
    if (selectedReadyDocs.length === readyDocs.length) {
      return `Scope: All indexed documents (${readyDocs.length})`;
    }
    if (selectedReadyDocs.length === 1) {
      return `Scope: ${selectedReadyDocs[0].filename}`;
    }
    return `Scope: ${selectedReadyDocs[0].filename} + ${selectedReadyDocs.length - 1} more (${selectedReadyDocs.length}/${readyDocs.length})`;
  }, [readyDocs.length, selectedReadyDocs]);

  return (
    <div className="flex h-full flex-col bg-slate-950 text-slate-100">
      <HeaderBar
        health={health}
        onRefreshHealth={() => void refreshHealth()}
        apiKey={apiKey}
        onApiKeyChange={handleApiKeyChange}
      />

      <div className="flex min-h-0 flex-1 flex-col lg:flex-row">
        <DocumentSidebar
          apiBaseUrl={API_BASE_URL}
          apiKey={apiKey}
          documents={documents}
          isLoadingDocuments={isLoadingDocuments}
          loadError={documentsError}
          selectedDocIds={selectedDocIds}
          onRefreshDocuments={() => void fetchDocumentLibrary(apiKey)}
          onUpsertDocument={handleUpsertDocument}
          onUpdateDocument={handleUpdateDocument}
          onToggleSelectDoc={handleToggleSelectDoc}
          onSelectAllReady={handleSelectAllReady}
          onSelectNone={handleSelectNone}
        />

        <main className="flex min-h-0 flex-1 flex-col">
          <div className="flex items-center justify-between border-b border-slate-800/80 px-4 py-2.5">
            <span className="text-xs font-medium text-slate-400">
              Grounded Q&amp;A Stream
            </span>
            {messages.length > 0 && !isStreaming && (
              <button
                type="button"
                onClick={() => setMessages([])}
                className="inline-flex items-center gap-1.5 rounded-md px-2 py-1 text-xs text-slate-400 transition hover:bg-slate-900 hover:text-slate-200"
              >
                <Trash2 className="h-3.5 w-3.5" />
                Clear
              </button>
            )}
          </div>

          <div className="flex-1 overflow-y-auto px-4 py-6 sm:px-6">
            {messages.length === 0 ? (
              <div className="mx-auto flex h-full max-w-2xl flex-col items-center justify-center text-center">
                <div className="mb-3 flex h-11 w-11 items-center justify-center rounded-xl border border-slate-800 bg-slate-900 text-sky-400">
                  <MessageSquareText className="h-5 w-5" />
                </div>
                <h2 className="text-base font-semibold text-slate-100">
                  Ask your indexed enterprise documents
                </h2>
                <p className="mt-1 max-w-md text-xs leading-relaxed text-slate-400">
                  Answers stream token-by-token with verifiable inline citations
                  and live latency, KV prefix-cache, and token telemetry.
                </p>

                <div className="mt-6 grid w-full gap-2.5 sm:grid-cols-3">
                  {SAMPLE_QUERIES.map((sample) => (
                    <button
                      key={sample.query}
                      type="button"
                      disabled={noDocsSelected}
                      onClick={() => void sendQuery(sample.query)}
                      className="flex flex-col items-start rounded-lg border border-slate-800 bg-slate-900/60 p-3 text-left transition hover:border-sky-500/40 hover:bg-slate-900 disabled:cursor-not-allowed disabled:opacity-50"
                    >
                      <span className="rounded bg-slate-800 px-1.5 py-0.5 text-[10px] font-medium text-slate-300">
                        {sample.tag}
                      </span>
                      <span className="mt-2 text-xs leading-snug text-slate-200">
                        {sample.query}
                      </span>
                    </button>
                  ))}
                </div>
              </div>
            ) : (
              <div className="mx-auto flex max-w-4xl flex-col gap-5">
                {messages.map((message) => (
                  <MessageBubble key={message.id} message={message} />
                ))}
                <div ref={messagesEndRef} />
              </div>
            )}
          </div>

          <form
            onSubmit={handleSubmit}
            className="border-t border-slate-800 bg-slate-900/70 px-4 py-3 sm:px-6"
          >
            <div className="mx-auto max-w-4xl">
              {noDocsSelected ? (
                <div className="mb-2 flex items-center gap-1.5 text-xs text-amber-300">
                  <AlertTriangle className="h-3.5 w-3.5 shrink-0" />
                  <span>
                    No documents selected — select at least one document to
                    query
                  </span>
                </div>
              ) : scopeLabel ? (
                <div className="mb-2 flex items-center gap-1.5 text-xs text-slate-400">
                  <Filter className="h-3 w-3 shrink-0 text-sky-400" />
                  <span className="truncate">{scopeLabel}</span>
                </div>
              ) : null}

              <div className="flex items-end gap-2.5 rounded-xl border border-slate-800 bg-slate-950 p-2 focus-within:border-sky-500/60">
                <textarea
                  rows={1}
                  value={input}
                  onChange={(event) => setInput(event.target.value)}
                  onKeyDown={handleKeyDown}
                  placeholder="Ask a question about your uploaded documents… (Enter to send, Shift+Enter for newline)"
                  disabled={isStreaming}
                  className="max-h-40 min-h-[38px] flex-1 resize-none bg-transparent px-2 py-1.5 text-sm text-slate-100 placeholder-slate-500 focus:outline-none disabled:opacity-60"
                />
                {isStreaming ? (
                  <button
                    type="button"
                    onClick={handleStop}
                    className="inline-flex h-9 shrink-0 items-center gap-1.5 rounded-lg border border-rose-500/40 bg-rose-500/15 px-3 text-xs font-medium text-rose-200 transition hover:bg-rose-500/25"
                  >
                    <Square className="h-3.5 w-3.5 fill-current" />
                    Stop
                  </button>
                ) : (
                  <button
                    type="submit"
                    disabled={input.trim().length < 2 || noDocsSelected}
                    className="inline-flex h-9 shrink-0 items-center gap-1.5 rounded-lg bg-sky-500 px-3.5 text-xs font-semibold text-slate-950 transition hover:bg-sky-400 disabled:cursor-not-allowed disabled:bg-slate-800 disabled:text-slate-500"
                  >
                    <ArrowUp className="h-3.5 w-3.5" />
                    Send
                  </button>
                )}
              </div>
            </div>
          </form>
        </main>
      </div>
    </div>
  );
}
