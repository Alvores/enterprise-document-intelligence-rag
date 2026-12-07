import { ArrowUp, MessageSquareText, Square, Trash2 } from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";

import { DocumentSidebar } from "./components/DocumentSidebar";
import { HeaderBar, type HealthState } from "./components/HeaderBar";
import { MessageBubble } from "./components/MessageBubble";
import { checkHealth } from "./lib/api";
import { streamRagQuery } from "./lib/sse";
import type { ChatMessage } from "./types/rag";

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

  useEffect(() => {
    void refreshHealth();
    return () => {
      abortControllerRef.current?.abort();
    };
  }, [refreshHealth]);

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages]);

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
      if (!trimmed || isStreaming) {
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

      const controller = new AbortController();
      abortControllerRef.current = controller;
      setIsStreaming(true);

      try {
        await streamRagQuery({
          baseUrl: API_BASE_URL,
          apiKey: apiKey.trim(),
          query: trimmed,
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
    [apiKey, isStreaming, updateAssistantMessage],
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

  return (
    <div className="flex h-full flex-col bg-slate-950 text-slate-100">
      <HeaderBar
        health={health}
        onRefreshHealth={() => void refreshHealth()}
        apiKey={apiKey}
        onApiKeyChange={handleApiKeyChange}
      />

      <div className="flex min-h-0 flex-1 flex-col lg:flex-row">
        <DocumentSidebar apiBaseUrl={API_BASE_URL} apiKey={apiKey} />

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
                      onClick={() => void sendQuery(sample.query)}
                      className="flex flex-col items-start rounded-lg border border-slate-800 bg-slate-900/60 p-3 text-left transition hover:border-sky-500/40 hover:bg-slate-900"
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
            <div className="mx-auto flex max-w-4xl items-end gap-2.5 rounded-xl border border-slate-800 bg-slate-950 p-2 focus-within:border-sky-500/60">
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
                  disabled={input.trim().length < 2}
                  className="inline-flex h-9 shrink-0 items-center gap-1.5 rounded-lg bg-sky-500 px-3.5 text-xs font-semibold text-slate-950 transition hover:bg-sky-400 disabled:cursor-not-allowed disabled:bg-slate-800 disabled:text-slate-500"
                >
                  <ArrowUp className="h-3.5 w-3.5" />
                  Send
                </button>
              )}
            </div>
          </form>
        </main>
      </div>
    </div>
  );
}
