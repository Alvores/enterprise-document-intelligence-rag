import { AlertTriangle, ShieldAlert, Sparkles, User } from "lucide-react";
import { useState } from "react";

import { RAG_REFUSAL_PREFIX, type ChatMessage } from "../types/rag";
import { SourcesDrawer } from "./SourcesDrawer";
import { TelemetryBar } from "./TelemetryBar";

interface MessageBubbleProps {
  message: ChatMessage;
}

function renderContentWithCitations(
  content: string,
  sourceCount: number,
  activeCitation: number | null,
  onCitationClick: (rank: number) => void,
) {
  const parts = content.split(/(\[[1-9]\d*\])/g);
  return parts.map((part, idx) => {
    const match = /^\[([1-9]\d*)\]$/.exec(part);
    if (!match) {
      return <span key={idx}>{part}</span>;
    }
    const rank = Number(match[1]);
    const valid = rank >= 1 && rank <= sourceCount;
    if (!valid) {
      return <span key={idx}>{part}</span>;
    }
    const isActive = activeCitation === rank;
    return (
      <button
        key={idx}
        type="button"
        onClick={() => onCitationClick(rank)}
        title={`Inspect source [${rank}]`}
        className={`mx-0.5 inline-flex items-center rounded px-1.5 py-0.5 align-baseline font-mono text-[11px] font-semibold transition ${
          isActive
            ? "bg-sky-500 text-slate-950"
            : "bg-sky-500/20 text-sky-300 hover:bg-sky-500/35"
        }`}
      >
        [{rank}]
      </button>
    );
  });
}

export function MessageBubble({ message }: MessageBubbleProps) {
  const [sourcesOpen, setSourcesOpen] = useState(false);
  const [highlightedSource, setHighlightedSource] = useState<number | null>(
    null,
  );

  if (message.role === "user") {
    return (
      <div className="flex justify-end">
        <div className="flex max-w-2xl items-start gap-2.5">
          <div className="rounded-xl border border-sky-500/30 bg-sky-500/15 px-4 py-2.5 text-sm leading-relaxed text-slate-100">
            <p className="whitespace-pre-wrap">{message.content}</p>
          </div>
          <div className="mt-0.5 flex h-7 w-7 shrink-0 items-center justify-center rounded-lg border border-slate-700 bg-slate-800 text-slate-300">
            <User className="h-3.5 w-3.5" />
          </div>
        </div>
      </div>
    );
  }

  const isRefusal = message.content.trimStart().startsWith(RAG_REFUSAL_PREFIX);
  const sources = message.sources;
  const sourceCount = sources?.length ?? 0;

  const handleCitationClick = (rank: number) => {
    setSourcesOpen(true);
    setHighlightedSource((prev) => (prev === rank ? null : rank));
  };

  return (
    <div className="flex justify-start">
      <div className="flex w-full max-w-3xl items-start gap-2.5">
        <div
          className={`mt-0.5 flex h-7 w-7 shrink-0 items-center justify-center rounded-lg border ${
            isRefusal
              ? "border-amber-500/40 bg-amber-500/15 text-amber-300"
              : "border-slate-700 bg-slate-900 text-sky-400"
          }`}
        >
          {isRefusal ? (
            <ShieldAlert className="h-3.5 w-3.5" />
          ) : (
            <Sparkles className="h-3.5 w-3.5" />
          )}
        </div>

        <div
          className={`min-w-0 flex-1 rounded-xl border px-4 py-3 ${
            isRefusal
              ? "border-amber-500/35 bg-amber-950/20"
              : "border-slate-800 bg-slate-900/80"
          }`}
        >
          {isRefusal && (
            <div className="mb-2 inline-flex items-center gap-1.5 rounded-full border border-amber-500/30 bg-amber-500/10 px-2.5 py-0.5 text-[11px] font-medium text-amber-300">
              <ShieldAlert className="h-3 w-3" />
              Grounded Refusal
            </div>
          )}

          <div className="whitespace-pre-wrap text-sm leading-relaxed text-slate-100">
            {message.content ? (
              renderContentWithCitations(
                message.content,
                sourceCount,
                highlightedSource,
                handleCitationClick,
              )
            ) : message.isStreaming ? (
              <span className="inline-flex items-center gap-2 text-xs text-slate-400">
                <span className="h-2 w-2 animate-pulse rounded-full bg-sky-400" />
                {sources !== undefined
                  ? "Generating grounded answer…"
                  : "Retrieving & reranking sources…"}
              </span>
            ) : null}
            {message.isStreaming && message.content && (
              <span className="ml-0.5 inline-block h-4 w-1.5 animate-pulse bg-sky-400 align-text-bottom" />
            )}
          </div>

          {message.wasAborted && (
            <p className="mt-2 text-xs text-slate-400 italic">
              Generation stopped by user.
            </p>
          )}

          {message.error && (
            <div className="mt-2.5 flex items-start gap-2 rounded-md border border-rose-500/30 bg-rose-500/10 px-3 py-2 text-xs text-rose-200">
              <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0 text-rose-400" />
              <span>{message.error}</span>
            </div>
          )}

          {sources !== undefined && (
            <SourcesDrawer
              sources={sources}
              isOpen={sourcesOpen}
              onToggle={() => setSourcesOpen((prev) => !prev)}
              highlightedIndex={highlightedSource}
              onSelectSource={(rank) =>
                setHighlightedSource((prev) => (prev === rank ? null : rank))
              }
            />
          )}

          {message.telemetry && <TelemetryBar telemetry={message.telemetry} />}
        </div>
      </div>
    </div>
  );
}
