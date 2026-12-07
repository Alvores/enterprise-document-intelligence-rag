import { Activity, Cpu, DatabaseZap, Timer } from "lucide-react";

import type { TelemetryPayload } from "../types/rag";

interface TelemetryBarProps {
  telemetry: TelemetryPayload;
}

export function TelemetryBar({ telemetry }: TelemetryBarProps) {
  const cacheLabel = (() => {
    if (telemetry.cached_prompt_tokens === null) {
      return null;
    }
    const promptTokens = telemetry.prompt_tokens;
    if (promptTokens > 0) {
      const pct = Math.min(
        100,
        Math.round((telemetry.cached_prompt_tokens / promptTokens) * 100),
      );
      return `${telemetry.cached_prompt_tokens}/${promptTokens} (${pct}%)`;
    }
    return `${telemetry.cached_prompt_tokens}`;
  })();

  return (
    <div className="mt-3 flex flex-wrap items-center gap-x-4 gap-y-1.5 rounded-md border border-slate-800/80 bg-slate-950/60 px-3 py-1.5 font-mono text-[11px] text-slate-400">
      <span className="inline-flex items-center gap-1">
        <Activity className="h-3 w-3 text-slate-500" />
        Retrieval:{" "}
        <strong className="font-medium text-slate-200">
          {telemetry.retrieval_time_ms}ms
        </strong>
      </span>

      <span className="inline-flex items-center gap-1">
        <Timer className="h-3 w-3 text-slate-500" />
        TTFT:{" "}
        <strong className="font-medium text-slate-200">
          {telemetry.ttft_ms !== null ? `${telemetry.ttft_ms}ms` : "—"}
        </strong>
      </span>

      <span>
        Total:{" "}
        <strong className="font-medium text-slate-200">
          {telemetry.execution_time_ms}ms
        </strong>
      </span>

      {cacheLabel !== null && (
        <span className="inline-flex items-center gap-1 text-emerald-300/90">
          <DatabaseZap className="h-3 w-3 text-emerald-400" />
          Cache: <strong className="font-medium">{cacheLabel}</strong>
        </span>
      )}

      <span className="inline-flex items-center gap-1">
        <Cpu className="h-3 w-3 text-slate-500" />
        Tokens:{" "}
        <strong className="font-medium text-slate-200">
          {telemetry.prompt_tokens} / {telemetry.completion_tokens}
        </strong>
      </span>
    </div>
  );
}
