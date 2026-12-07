import { BookOpen, ChevronDown, ChevronRight } from "lucide-react";

import type { CitationSource } from "../types/rag";

interface SourcesDrawerProps {
  sources: CitationSource[];
  isOpen: boolean;
  onToggle: () => void;
  highlightedIndex: number | null;
  onSelectSource: (index: number) => void;
}

export function SourcesDrawer({
  sources,
  isOpen,
  onToggle,
  highlightedIndex,
  onSelectSource,
}: SourcesDrawerProps) {
  return (
    <div className="mt-3 rounded-lg border border-slate-800 bg-slate-950/70">
      <button
        type="button"
        onClick={onToggle}
        className="flex w-full items-center justify-between px-3 py-2 text-left text-xs font-medium text-slate-300 transition hover:bg-slate-900/80"
      >
        <span className="inline-flex items-center gap-2">
          <BookOpen className="h-3.5 w-3.5 text-sky-400" />
          <span>Sources ({sources.length})</span>
        </span>
        {isOpen ? (
          <ChevronDown className="h-3.5 w-3.5 text-slate-400" />
        ) : (
          <ChevronRight className="h-3.5 w-3.5 text-slate-400" />
        )}
      </button>

      {isOpen && (
        <div className="border-t border-slate-800 p-2.5">
          {sources.length === 0 ? (
            <p className="px-1 py-1 text-xs text-slate-500">
              No matching document chunks were retrieved for this query.
            </p>
          ) : (
            <ol className="space-y-2">
              {sources.map((source, idx) => {
                const rank = idx + 1;
                const isHighlighted = highlightedIndex === rank;
                return (
                  <li
                    key={`${source.document_id}-${rank}`}
                    onClick={() => onSelectSource(rank)}
                    className={`cursor-pointer rounded-md border p-2.5 transition ${
                      isHighlighted
                        ? "border-sky-500/70 bg-sky-500/10 ring-1 ring-sky-500/30"
                        : "border-slate-800/90 bg-slate-900/60 hover:border-slate-700"
                    }`}
                  >
                    <div className="flex flex-wrap items-center justify-between gap-2 text-[11px]">
                      <div className="flex min-w-0 items-center gap-2">
                        <span className="inline-flex h-5 min-w-5 items-center justify-center rounded bg-sky-500/20 px-1.5 font-mono font-semibold text-sky-300">
                          [{rank}]
                        </span>
                        <span
                          title={source.filename}
                          className="truncate font-medium text-slate-200"
                        >
                          {source.filename}
                        </span>
                      </div>
                      <span className="font-mono text-slate-400">
                        score: {source.score.toFixed(3)}
                      </span>
                    </div>
                    <p className="mt-1.5 whitespace-pre-wrap text-xs leading-relaxed text-slate-300">
                      {source.text}
                    </p>
                  </li>
                );
              })}
            </ol>
          )}
        </div>
      )}
    </div>
  );
}
