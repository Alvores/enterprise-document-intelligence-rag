import { Eye, EyeOff, KeyRound, RefreshCw, ShieldCheck } from "lucide-react";
import { useState } from "react";

export type HealthState = "checking" | "online" | "offline";

interface HeaderBarProps {
  health: HealthState;
  onRefreshHealth: () => void;
  apiKey: string;
  onApiKeyChange: (value: string) => void;
}

export function HeaderBar({
  health,
  onRefreshHealth,
  apiKey,
  onApiKeyChange,
}: HeaderBarProps) {
  const [showKey, setShowKey] = useState(false);

  const statusMeta = {
    checking: {
      dot: "bg-amber-400 animate-pulse",
      label: "Checking API…",
      text: "text-amber-300",
    },
    online: {
      dot: "bg-emerald-400",
      label: "API Online",
      text: "text-emerald-300",
    },
    offline: {
      dot: "bg-rose-500",
      label: "API Unreachable",
      text: "text-rose-300",
    },
  }[health];

  return (
    <header className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-800 bg-slate-900/90 px-4 py-3 backdrop-blur">
      <div className="flex items-center gap-3">
        <div className="flex h-8 w-8 items-center justify-center rounded-lg border border-sky-500/30 bg-sky-500/10 text-sky-400">
          <ShieldCheck className="h-4 w-4" />
        </div>
        <div>
          <h1 className="text-sm font-semibold tracking-tight text-slate-100 sm:text-base">
            Enterprise Document Intelligence
          </h1>
          <p className="text-xs text-slate-400">
            Grounded RAG Workbench · Streaming SSE &amp; Citations
          </p>
        </div>
      </div>

      <div className="flex flex-wrap items-center gap-3">
        <button
          type="button"
          onClick={onRefreshHealth}
          title="Recheck backend /health"
          className="inline-flex items-center gap-2 rounded-md border border-slate-800 bg-slate-950/70 px-2.5 py-1.5 text-xs font-medium transition hover:border-slate-700 hover:bg-slate-900"
        >
          <span className={`h-2 w-2 rounded-full ${statusMeta.dot}`} />
          <span className={statusMeta.text}>{statusMeta.label}</span>
          <RefreshCw className="h-3 w-3 text-slate-500" />
        </button>

        <label className="flex items-center gap-2 rounded-md border border-slate-800 bg-slate-950/80 px-2.5 py-1.5 focus-within:border-sky-500/70">
          <KeyRound className="h-3.5 w-3.5 shrink-0 text-slate-400" />
          <span className="sr-only">X-API-Key</span>
          <input
            type={showKey ? "text" : "password"}
            value={apiKey}
            onChange={(event) => onApiKeyChange(event.target.value)}
            placeholder="X-API-Key"
            autoComplete="off"
            spellCheck={false}
            className="w-36 bg-transparent font-mono text-xs text-slate-100 placeholder-slate-500 focus:outline-none sm:w-44"
          />
          <button
            type="button"
            onClick={() => setShowKey((prev) => !prev)}
            aria-label={showKey ? "Hide API key" : "Show API key"}
            className="text-slate-500 transition hover:text-slate-300"
          >
            {showKey ? (
              <EyeOff className="h-3.5 w-3.5" />
            ) : (
              <Eye className="h-3.5 w-3.5" />
            )}
          </button>
        </label>
      </div>
    </header>
  );
}
