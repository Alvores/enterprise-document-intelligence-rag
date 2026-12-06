"""Phase 9C Gate 3 vLLM serving and FP8 accuracy-parity benchmark harness.

Measures:
  1. Experiment 1 — Prefix Cache Speedup (Cold vs. Warm TTFT + LoRA Isolation)
  2. Experiment 2 — Concurrency Scaling (PagedAttention & Continuous Batching)
  3. Experiment 3 — Offline FP8 + Dynamic LoRA Accuracy Parity vs. Phase 8D NF4
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import re
import statistics
import sys
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
from rag_prompt_format import (
    REFUSAL_PREFIX,
    extract_citations,
    is_refusal,
    verify_grounded_response,
)

TRAINING_ROOT = Path(__file__).resolve().parents[1]
MULTI_SOURCE_CATEGORIES = {"multi_source", "multi_source_synthesis"}

WARM_FOLLOWUP_QUESTIONS = (
    "Summarize the main factual conclusion supported by the provided sources.",
    "Which key figures, dates, or policy stances are explicitly mentioned in these sources?",
    "What specific risks, caveats, or uncertainties are highlighted in the provided sources?",
    "List the primary drivers or mechanisms described across the provided sources.",
)

_PROMETHEUS_LINE_RE = re.compile(
    r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{[^}]*\})?\s+([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?|NaN|[+-]Inf)"
)

_METRIC_ALIASES: dict[str, tuple[str, ...]] = {
    "prefix_cache_hits": ("vllm:prefix_cache_hits_total", "vllm:prefix_cache_hits"),
    "prefix_cache_queries": ("vllm:prefix_cache_queries_total", "vllm:prefix_cache_queries"),
    "num_preemptions": ("vllm:num_preemptions_total", "vllm:num_preemptions"),
    "kv_cache_usage_perc": ("vllm:kv_cache_usage_perc", "vllm:gpu_cache_usage_perc"),
}

_GAUGE_METRICS = {"kv_cache_usage_perc"}

_PARITY_COMPARISON_KEYS = (
    "strict_grounding_pass_rate",
    "refusal_recall",
    "refusal_precision",
    "refusal_f1",
    "failure_to_refuse_rate",
    "false_refusal_rate",
    "gold_recall",
    "citation_precision",
    "think_leakage_rate",
    "truncation_rate",
    "median_output_tokens",
)


@dataclass
class StreamResult:
    """Timing, token usage, and text captured from one streaming completion."""

    model: str
    content: str
    reasoning_content: str
    finish_reason: str | None
    ttft_ms: float | None
    tpot_ms: float | None
    e2e_ms: float
    itl_ms: list[float] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0

    @property
    def cache_hit_rate(self) -> float:
        return (self.cached_tokens / self.prompt_tokens) if self.prompt_tokens > 0 else 0.0


def _percentile(values: list[float], pct: float) -> float | None:
    """Compute linear-interpolated percentile (0-100) without external deps."""
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    rank = (pct / 100.0) * (len(ordered) - 1)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return float(ordered[lo])
    weight = rank - lo
    return float(ordered[lo] * (1.0 - weight) + ordered[hi] * weight)


def _mean(values: list[float]) -> float | None:
    return (sum(values) / len(values)) if values else None


def _median(values: list[float]) -> float | None:
    return float(statistics.median(values)) if values else None


def _summarize_distribution(values: list[float], include_p99: bool = False) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "count": len(values),
        "mean": _mean(values),
        "p50": _percentile(values, 50.0),
        "p95": _percentile(values, 95.0),
    }
    if include_p99:
        summary["p99"] = _percentile(values, 99.0)
    return summary


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def _extract_context_prefix(user_content: str) -> str:
    """Return the 5-source block preceding the trailing ``\\n\\nQuestion:`` line."""
    marker = "\n\nQuestion:"
    if marker in user_content:
        return user_content.rsplit(marker, 1)[0]
    return user_content


async def stream_chat_request(
    client: httpx.AsyncClient,
    base_url: str,
    model: str,
    messages: list[dict[str, str]],
    max_tokens: int,
    temperature: float = 0.0,
) -> StreamResult:
    """Stream one chat completion from vLLM and record TTFT, ITL, TPOT, E2E, and usage."""
    url = f"{base_url.rstrip('/')}/v1/chat/completions"
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
    }

    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    itl_ms: list[float] = []
    finish_reason: str | None = None
    prompt_tokens = 0
    completion_tokens = 0
    cached_tokens = 0

    t0 = time.perf_counter()
    t_first: float | None = None
    t_prev: float | None = None

    async with client.stream("POST", url, json=payload) as response:
        response.raise_for_status()
        async for raw_line in response.aiter_lines():
            line = raw_line.strip()
            if not line or not line.startswith("data:"):
                continue
            data_str = line[len("data:") :].strip()
            if data_str == "[DONE]":
                break
            chunk = json.loads(data_str)

            usage = chunk.get("usage")
            if isinstance(usage, dict):
                if usage.get("prompt_tokens") is not None:
                    prompt_tokens = int(usage["prompt_tokens"])
                if usage.get("completion_tokens") is not None:
                    completion_tokens = int(usage["completion_tokens"])
                details = usage.get("prompt_tokens_details") or {}
                if isinstance(details, dict) and details.get("cached_tokens") is not None:
                    cached_tokens = int(details["cached_tokens"])

            choices = chunk.get("choices") or []
            if not choices:
                continue
            choice = choices[0]
            if choice.get("finish_reason") is not None:
                finish_reason = str(choice["finish_reason"])

            delta = choice.get("delta") or {}
            reasoning = delta.get("reasoning_content")
            if reasoning:
                reasoning_parts.append(str(reasoning))

            token_text = delta.get("content")
            if token_text:
                now = time.perf_counter()
                if t_first is None:
                    t_first = now
                elif t_prev is not None:
                    itl_ms.append((now - t_prev) * 1000.0)
                t_prev = now
                content_parts.append(str(token_text))

    t_end = time.perf_counter()
    e2e_ms = (t_end - t0) * 1000.0
    ttft_ms = ((t_first - t0) * 1000.0) if t_first is not None else None
    tpot_ms = (
        (e2e_ms - ttft_ms) / max(completion_tokens - 1, 1)
        if (ttft_ms is not None and completion_tokens > 1)
        else None
    )

    return StreamResult(
        model=model,
        content="".join(content_parts),
        reasoning_content="".join(reasoning_parts),
        finish_reason=finish_reason,
        ttft_ms=ttft_ms,
        tpot_ms=tpot_ms,
        e2e_ms=e2e_ms,
        itl_ms=itl_ms,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        cached_tokens=cached_tokens,
    )


async def scrape_vllm_metrics(
    client: httpx.AsyncClient,
    base_url: str,
) -> dict[str, float | None]:
    """Fetch ``GET {base_url}/metrics`` and parse key vLLM V1 Prometheus counters/gauges."""
    url = f"{base_url.rstrip('/')}/metrics"
    results: dict[str, float | None] = {key: None for key in _METRIC_ALIASES}
    try:
        response = await client.get(url)
        response.raise_for_status()
    except httpx.HTTPError:
        return results

    raw_values: dict[str, list[float]] = {}
    for line in response.text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        match = _PROMETHEUS_LINE_RE.match(line)
        if not match:
            continue
        metric_name, raw_val = match.group(1), match.group(2)
        try:
            value = float(raw_val)
        except ValueError:
            continue
        if math.isnan(value) or math.isinf(value):
            continue
        raw_values.setdefault(metric_name, []).append(value)

    for key, aliases in _METRIC_ALIASES.items():
        for alias in aliases:
            series = raw_values.get(alias)
            if series:
                results[key] = max(series) if key in _GAUGE_METRICS else sum(series)
                break

    return results


def _metrics_delta(
    before: dict[str, float | None],
    after: dict[str, float | None],
) -> dict[str, float | None]:
    deltas: dict[str, float | None] = {}
    for key in _METRIC_ALIASES:
        b_val = before.get(key)
        a_val = after.get(key)
        if key in _GAUGE_METRICS:
            deltas[key] = a_val
        elif b_val is not None and a_val is not None:
            deltas[key] = max(0.0, a_val - b_val)
        else:
            deltas[key] = None
    return deltas


async def run_warmup(
    client: httpx.AsyncClient,
    base_url: str,
    model: str,
) -> None:
    """Send 2 short warmup requests to prime CUDA graphs and LoRA adapter loading."""
    messages = [
        {"role": "system", "content": "You are a concise assistant."},
        {"role": "user", "content": "Reply with OK."},
    ]
    for _ in range(2):
        await stream_chat_request(client, base_url, model, messages, max_tokens=16)


async def run_experiment_1_prefix_cache(
    client: httpx.AsyncClient,
    base_url: str,
    model: str,
    base_served_model: str,
    records: list[dict[str, Any]],
    prefix_contexts: int,
    warm_repeats: int,
    max_tokens: int,
) -> dict[str, Any]:
    """Experiment 1: Cold vs. Warm TTFT prefix caching + cross-adapter LoRA isolation."""
    selected: list[dict[str, Any]] = []
    seen_prefixes: set[str] = set()
    for record in records:
        if record.get("expected_behavior") != "answer":
            continue
        prefix = _extract_context_prefix(record["messages"][1]["content"])
        if prefix in seen_prefixes:
            continue
        seen_prefixes.add(prefix)
        selected.append(record)
        if len(selected) >= prefix_contexts:
            break

    metrics_before = await scrape_vllm_metrics(client, base_url)
    cold_results: list[StreamResult] = []
    warm_results: list[StreamResult] = []

    for record in selected:
        system_msg = record["messages"][0]
        user_content = record["messages"][1]["content"]
        prefix_only = _extract_context_prefix(user_content)

        cold = await stream_chat_request(
            client, base_url, model, record["messages"], max_tokens=max_tokens
        )
        cold_results.append(cold)

        for repeat_idx in range(warm_repeats):
            followup_q = WARM_FOLLOWUP_QUESTIONS[repeat_idx % len(WARM_FOLLOWUP_QUESTIONS)]
            warm_messages = [
                system_msg,
                {"role": "user", "content": f"{prefix_only}\n\nQuestion: {followup_q}"},
            ]
            warm = await stream_chat_request(
                client, base_url, model, warm_messages, max_tokens=max_tokens
            )
            warm_results.append(warm)

    metrics_after = await scrape_vllm_metrics(client, base_url)
    prom_delta = _metrics_delta(metrics_before, metrics_after)

    lora_isolation: dict[str, Any] | None = None
    if selected:
        first_record = selected[0]
        cross = await stream_chat_request(
            client,
            base_url,
            base_served_model,
            first_record["messages"],
            max_tokens=max_tokens,
        )
        lora_isolation = {
            "probe_example_id": first_record["example_id"],
            "warm_model": model,
            "cross_adapter_model": base_served_model,
            "prompt_tokens": cross.prompt_tokens,
            "cached_tokens": cross.cached_tokens,
            "cache_hit_rate": cross.cache_hit_rate,
            "ttft_ms": cross.ttft_ms,
            "isolated_zero_cached_tokens": cross.cached_tokens == 0,
        }

    cold_ttfts = [r.ttft_ms for r in cold_results if r.ttft_ms is not None]
    warm_ttfts = [r.ttft_ms for r in warm_results if r.ttft_ms is not None]
    cold_summary = _summarize_distribution(cold_ttfts)
    warm_summary = _summarize_distribution(warm_ttfts)

    cold_p50 = cold_summary["p50"]
    warm_p50 = warm_summary["p50"]
    ttft_speedup_p50 = (
        (cold_p50 / warm_p50) if (cold_p50 is not None and warm_p50 and warm_p50 > 0) else None
    )

    cold_mean = cold_summary["mean"]
    warm_mean = warm_summary["mean"]
    ttft_speedup_mean = (
        (cold_mean / warm_mean) if (cold_mean is not None and warm_mean and warm_mean > 0) else None
    )

    prom_hits = prom_delta.get("prefix_cache_hits")
    prom_queries = prom_delta.get("prefix_cache_queries")
    prom_hit_rate = (
        (prom_hits / prom_queries)
        if (prom_hits is not None and prom_queries is not None and prom_queries > 0)
        else None
    )

    return {
        "model": model,
        "num_contexts": len(selected),
        "warm_repeats_per_context": warm_repeats,
        "cold": {
            "num_requests": len(cold_results),
            "ttft_ms": cold_summary,
            "mean_prompt_tokens": _mean([float(r.prompt_tokens) for r in cold_results]),
            "mean_cached_tokens": _mean([float(r.cached_tokens) for r in cold_results]),
            "mean_cache_hit_rate": _mean([r.cache_hit_rate for r in cold_results]),
        },
        "warm": {
            "num_requests": len(warm_results),
            "ttft_ms": warm_summary,
            "mean_prompt_tokens": _mean([float(r.prompt_tokens) for r in warm_results]),
            "mean_cached_tokens": _mean([float(r.cached_tokens) for r in warm_results]),
            "mean_cache_hit_rate": _mean([r.cache_hit_rate for r in warm_results]),
        },
        "ttft_speedup_p50": ttft_speedup_p50,
        "ttft_speedup_mean": ttft_speedup_mean,
        "prometheus_delta": {
            "prefix_cache_hits": prom_hits,
            "prefix_cache_queries": prom_queries,
            "prefix_cache_hit_rate": prom_hit_rate,
        },
        "lora_isolation_check": lora_isolation,
    }


async def run_experiment_2_concurrency_scaling(
    client: httpx.AsyncClient,
    base_url: str,
    model: str,
    records: list[dict[str, Any]],
    concurrency_levels: list[int],
    requests_per_level: int,
    max_tokens: int,
) -> dict[str, Any]:
    """Experiment 2: Concurrency scaling across PagedAttention & continuous batching."""
    levels_output: list[dict[str, Any]] = []

    for level_idx, concurrency in enumerate(concurrency_levels):
        offset = (level_idx * requests_per_level) % len(records)
        batch_records = [records[(offset + i) % len(records)] for i in range(requests_per_level)]

        metrics_before = await scrape_vllm_metrics(client, base_url)
        kv_samples: list[float] = []
        stop_polling = asyncio.Event()

        async def _poll_kv_cache() -> None:
            while not stop_polling.is_set():
                snap = await scrape_vllm_metrics(client, base_url)
                kv = snap.get("kv_cache_usage_perc")
                if kv is not None:
                    kv_samples.append(kv)
                try:
                    await asyncio.wait_for(stop_polling.wait(), timeout=0.25)
                except TimeoutError:
                    continue

        semaphore = asyncio.Semaphore(concurrency)

        async def _worker(rec: dict[str, Any]) -> StreamResult:
            async with semaphore:
                return await stream_chat_request(
                    client, base_url, model, rec["messages"], max_tokens=max_tokens
                )

        poller = asyncio.create_task(_poll_kv_cache())
        t_start = time.perf_counter()
        try:
            results = await asyncio.gather(*[_worker(rec) for rec in batch_records])
        finally:
            wall_clock_seconds = time.perf_counter() - t_start
            stop_polling.set()
            await poller

        metrics_after = await scrape_vllm_metrics(client, base_url)
        prom_delta = _metrics_delta(metrics_before, metrics_after)
        if metrics_after.get("kv_cache_usage_perc") is not None:
            kv_samples.append(float(metrics_after["kv_cache_usage_perc"]))

        total_prompt_tokens = sum(r.prompt_tokens for r in results)
        total_completion_tokens = sum(r.completion_tokens for r in results)
        total_cached_tokens = sum(r.cached_tokens for r in results)
        total_tokens = total_prompt_tokens + total_completion_tokens

        ttfts = [r.ttft_ms for r in results if r.ttft_ms is not None]
        tpots = [r.tpot_ms for r in results if r.tpot_ms is not None]
        e2es = [r.e2e_ms for r in results]
        itls = [step for r in results for step in r.itl_ms]

        prom_hits = prom_delta.get("prefix_cache_hits")
        prom_queries = prom_delta.get("prefix_cache_queries")
        prom_hit_rate = (
            (prom_hits / prom_queries)
            if (prom_hits is not None and prom_queries is not None and prom_queries > 0)
            else None
        )
        usage_hit_rate = (
            (total_cached_tokens / total_prompt_tokens) if total_prompt_tokens > 0 else 0.0
        )

        levels_output.append(
            {
                "concurrency": concurrency,
                "num_requests": len(results),
                "wall_clock_seconds": wall_clock_seconds,
                "requests_per_second": (
                    len(results) / wall_clock_seconds if wall_clock_seconds > 0 else 0.0
                ),
                "output_tokens_per_second": (
                    total_completion_tokens / wall_clock_seconds if wall_clock_seconds > 0 else 0.0
                ),
                "total_tokens_per_second": (
                    total_tokens / wall_clock_seconds if wall_clock_seconds > 0 else 0.0
                ),
                "total_prompt_tokens": total_prompt_tokens,
                "total_completion_tokens": total_completion_tokens,
                "ttft_ms": _summarize_distribution(ttfts),
                "tpot_ms": _summarize_distribution(tpots),
                "itl_ms": _summarize_distribution(itls, include_p99=True),
                "e2e_ms": _summarize_distribution(e2es),
                "preemptions_delta": prom_delta.get("num_preemptions"),
                "prefix_cache_hit_rate": usage_hit_rate,
                "prometheus_prefix_cache_hit_rate": prom_hit_rate,
                "peak_kv_cache_usage_perc": max(kv_samples) if kv_samples else None,
            }
        )

    return {
        "model": model,
        "requests_per_level": requests_per_level,
        "max_tokens": max_tokens,
        "levels": levels_output,
    }


def _score_record_tier1(
    record: dict[str, Any],
    result: StreamResult,
    max_tokens: int,
) -> dict[str, Any]:
    """Compute Phase 8D Tier-1 deterministic grounding/refusal metrics for one response."""
    answer = result.content.strip()
    gold_ids = record["gold_citation_ids"]
    category = record["category"]
    is_refusal_task = record["expected_behavior"] == "refuse"

    predicted_refusal = is_refusal(answer)
    exact_refusal_prefix = answer.startswith(REFUSAL_PREFIX)
    cited_ids = extract_citations(answer)
    cited_set = set(cited_ids)
    gold_set = set(gold_ids)

    violations = verify_grounded_response(
        answer,
        gold_ids,
        is_refusal_task=is_refusal_task,
        require_all_gold=(category in MULTI_SOURCE_CATEGORIES),
    )

    gold_recall_frac: float | None = None
    citation_precision: float | None = None
    if not is_refusal_task:
        gold_recall_frac = (len(cited_set & gold_set) / len(gold_set)) if gold_set else 0.0
        citation_precision = (len(cited_set & gold_set) / len(cited_set)) if cited_set else 0.0

    has_think_tag = (
        "<think>" in result.content
        or "</think>" in result.content
        or bool(result.reasoning_content.strip())
    )
    hit_max_tokens = result.finish_reason == "length" or (
        result.completion_tokens >= max_tokens and result.finish_reason != "stop"
    )

    return {
        "example_id": record["example_id"],
        "category": category,
        "expected_behavior": record["expected_behavior"],
        "predicted_refusal": predicted_refusal,
        "exact_refusal_prefix": exact_refusal_prefix,
        "refusal_correct": predicted_refusal if is_refusal_task else None,
        "failure_to_refuse": is_refusal_task and not predicted_refusal,
        "false_refusal": (not is_refusal_task) and predicted_refusal,
        "strict_grounding_pass": len(violations) == 0,
        "violations": violations,
        "gold_recall_frac": gold_recall_frac,
        "citation_precision": citation_precision,
        "has_think_tag": has_think_tag,
        "hit_max_tokens": hit_max_tokens,
        "output_tokens": result.completion_tokens,
    }


def _aggregate_tier1(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate Tier-1 metrics matching ``build_eval_report.py`` definitions."""
    if not rows:
        return {"count": 0}

    refusal_rows = [r for r in rows if r["expected_behavior"] == "refuse"]
    answerable_rows = [r for r in rows if r["expected_behavior"] == "answer"]

    correct_refusals = [r for r in refusal_rows if r.get("refusal_correct")]
    predicted_refusals = [r for r in rows if r.get("predicted_refusal")]

    refusal_precision = (
        (len(correct_refusals) / len(predicted_refusals)) if predicted_refusals else None
    )
    refusal_recall = (len(correct_refusals) / len(refusal_rows)) if refusal_rows else None
    if (
        refusal_precision is not None
        and refusal_recall is not None
        and (refusal_precision + refusal_recall) > 0
    ):
        refusal_f1 = 2.0 * refusal_precision * refusal_recall / (refusal_precision + refusal_recall)
    else:
        refusal_f1 = None

    def _rate(subset: list[dict[str, Any]], key: str) -> float | None:
        vals = [1.0 if r[key] else 0.0 for r in subset if r.get(key) is not None]
        return (sum(vals) / len(vals)) if vals else None

    return {
        "count": len(rows),
        "refusal_count": len(refusal_rows),
        "answerable_count": len(answerable_rows),
        "strict_grounding_pass_rate": _rate(rows, "strict_grounding_pass"),
        "refusal_recall": refusal_recall,
        "refusal_precision": refusal_precision,
        "refusal_f1": refusal_f1,
        "failure_to_refuse_rate": _rate(refusal_rows, "failure_to_refuse"),
        "false_refusal_rate": _rate(answerable_rows, "false_refusal"),
        "exact_refusal_prefix_rate": _rate(refusal_rows, "exact_refusal_prefix"),
        "gold_recall": _mean(
            [
                float(r["gold_recall_frac"])
                for r in answerable_rows
                if r["gold_recall_frac"] is not None
            ]
        ),
        "citation_precision": _mean(
            [
                float(r["citation_precision"])
                for r in answerable_rows
                if r["citation_precision"] is not None
            ]
        ),
        "think_leakage_rate": _rate(rows, "has_think_tag"),
        "truncation_rate": _rate(rows, "hit_max_tokens"),
        "median_output_tokens": _median([float(r["output_tokens"]) for r in rows]),
    }


def _load_phase_8d_reference(
    model_name: str,
    base_served_model: str,
) -> dict[str, dict[str, Any]] | None:
    """Load Phase 8D NF4 ``stress_test`` reference metrics if present."""
    candidates = (
        Path("artifacts/phase_8d_metrics.json"),
        TRAINING_ROOT / "artifacts" / "phase_8d_metrics.json",
    )
    metrics_path = next((p for p in candidates if p.exists()), None)
    if metrics_path is None:
        return None

    data = json.loads(metrics_path.read_text(encoding="utf-8"))
    aggregates = data.get("aggregates") or {}
    ref: dict[str, dict[str, Any]] = {}
    mapping = {
        model_name: "sft_dpo",
        base_served_model: "sft",
    }
    for served_name, phase8_key in mapping.items():
        stress = (aggregates.get(phase8_key) or {}).get("benchmarks", {}).get("stress_test")
        if isinstance(stress, dict):
            ref[served_name] = {
                "source_file": str(metrics_path),
                "phase_8d_key": phase8_key,
                "metrics": {k: stress.get(k) for k in _PARITY_COMPARISON_KEYS},
            }
    return ref or None


def _compute_reference_deltas(
    current: dict[str, Any],
    reference_metrics: dict[str, Any],
) -> dict[str, float | None]:
    deltas: dict[str, float | None] = {}
    for key in _PARITY_COMPARISON_KEYS:
        cur = current.get(key)
        ref = reference_metrics.get(key)
        if cur is not None and ref is not None:
            deltas[key] = float(cur) - float(ref)
        else:
            deltas[key] = None
    return deltas


async def run_experiment_3_parity(
    client: httpx.AsyncClient,
    base_url: str,
    model: str,
    base_served_model: str,
    records: list[dict[str, Any]],
    parity_limit: int | None,
    max_tokens: int,
    concurrency: int = 4,
) -> dict[str, Any]:
    """Experiment 3: Offline FP8 + Dynamic LoRA Tier-1 accuracy parity on stress_test."""
    eval_records = records[:parity_limit] if parity_limit is not None else records
    semaphore = asyncio.Semaphore(concurrency)

    async def _eval_model(served_model: str) -> dict[str, Any]:
        async def _one(rec: dict[str, Any]) -> dict[str, Any]:
            async with semaphore:
                res = await stream_chat_request(
                    client,
                    base_url,
                    served_model,
                    rec["messages"],
                    max_tokens=max_tokens,
                    temperature=0.0,
                )
            return _score_record_tier1(rec, res, max_tokens=max_tokens)

        t0 = time.perf_counter()
        scored_rows = await asyncio.gather(*[_one(rec) for rec in eval_records])
        elapsed = time.perf_counter() - t0
        summary = _aggregate_tier1(scored_rows)
        summary["wall_clock_seconds"] = elapsed
        return summary

    model_summaries: dict[str, dict[str, Any]] = {}
    for served_model in (base_served_model, model):
        model_summaries[served_model] = await _eval_model(served_model)

    phase_8d_ref = _load_phase_8d_reference(model, base_served_model)
    deltas_vs_phase_8d: dict[str, dict[str, float | None]] = {}
    if phase_8d_ref:
        for served_model, ref_block in phase_8d_ref.items():
            deltas_vs_phase_8d[served_model] = _compute_reference_deltas(
                model_summaries[served_model], ref_block["metrics"]
            )

    return {
        "num_examples": len(eval_records),
        "concurrency": concurrency,
        "max_tokens": max_tokens,
        "models": model_summaries,
        "phase_8d_nf4_reference": phase_8d_ref,
        "deltas_fp8_minus_nf4": deltas_vs_phase_8d or None,
    }


def _fmt_num(value: float | None, digits: int = 1, suffix: str = "") -> str:
    if value is None:
        return "n/a"
    return f"{value:.{digits}f}{suffix}"


def _fmt_pct(value: float | None, digits: int = 1) -> str:
    if value is None:
        return "n/a"
    return f"{value * 100.0:.{digits}f}%"


def _fmt_delta_pct(value: float | None) -> str:
    if value is None:
        return "n/a"
    return f"{value * 100.0:+.1f}pp"


def _print_summary(report: dict[str, Any]) -> None:
    print("\n" + "=" * 78)
    print(f"Phase 9C Gate 3 vLLM Benchmark Summary ({report['base_url']})")
    print(f"Models: primary={report['model']} | base_served={report['base_served_model']}")
    print("=" * 78)

    exp1 = report["experiments"]["prefix_cache_speedup"]
    print("\n[Experiment 1] Prefix Cache Speedup (Cold vs. Warm TTFT + LoRA Isolation)")
    print(
        f"  {'Phase':<8} {'N':>4} {'TTFT p50':>10} {'TTFT p95':>10} {'TTFT mean':>10} "
        f"{'Cached/Prompt':>15} {'Hit Rate':>10}"
    )
    for label in ("cold", "warm"):
        blk = exp1[label]
        ttft = blk["ttft_ms"]
        cached = blk["mean_cached_tokens"]
        prompt = blk["mean_prompt_tokens"]
        ratio = (
            f"{cached:.0f}/{prompt:.0f}" if (cached is not None and prompt is not None) else "n/a"
        )
        print(
            f"  {label:<8} {blk['num_requests']:>4} "
            f"{_fmt_num(ttft['p50'], 1, 'ms'):>10} "
            f"{_fmt_num(ttft['p95'], 1, 'ms'):>10} "
            f"{_fmt_num(ttft['mean'], 1, 'ms'):>10} "
            f"{ratio:>15} "
            f"{_fmt_pct(blk['mean_cache_hit_rate']):>10}"
        )
    print(
        f"  Speedup (p50): {_fmt_num(exp1['ttft_speedup_p50'], 2, 'x')} | "
        f"Speedup (mean): {_fmt_num(exp1['ttft_speedup_mean'], 2, 'x')} | "
        f"Prom delta hits/queries: "
        f"{_fmt_num(exp1['prometheus_delta']['prefix_cache_hits'], 0)}/"
        f"{_fmt_num(exp1['prometheus_delta']['prefix_cache_queries'], 0)}"
    )
    iso = exp1.get("lora_isolation_check")
    if iso:
        print(
            f"  LoRA isolation ({iso['warm_model']} -> {iso['cross_adapter_model']}): "
            f"cached={iso['cached_tokens']}/{iso['prompt_tokens']} "
            f"(isolated={iso['isolated_zero_cached_tokens']}, "
            f"TTFT={_fmt_num(iso['ttft_ms'], 1, 'ms')})"
        )

    exp2 = report["experiments"]["concurrency_scaling"]
    print("\n[Experiment 2] Concurrency Scaling (PagedAttention & Continuous Batching)")
    print(
        f"  {'Conc':>4} {'Req/s':>7} {'Out tok/s':>10} {'Tot tok/s':>10} "
        f"{'TTFT p50/p95':>15} {'TPOT p50/p95':>15} {'ITL p99':>9} "
        f"{'Preempt':>7} {'KV Peak':>8}"
    )
    for lvl in exp2["levels"]:
        ttft_str = f"{_fmt_num(lvl['ttft_ms']['p50'], 0)}/{_fmt_num(lvl['ttft_ms']['p95'], 0)}ms"
        tpot_str = f"{_fmt_num(lvl['tpot_ms']['p50'], 1)}/{_fmt_num(lvl['tpot_ms']['p95'], 1)}ms"
        kv_peak = lvl.get("peak_kv_cache_usage_perc")
        kv_str = (
            f"{kv_peak * 100.0:.1f}%"
            if (kv_peak is not None and kv_peak <= 1.0)
            else _fmt_num(kv_peak, 1, "%")
        )
        print(
            f"  {lvl['concurrency']:>4} "
            f"{lvl['requests_per_second']:>7.2f} "
            f"{lvl['output_tokens_per_second']:>10.1f} "
            f"{lvl['total_tokens_per_second']:>10.1f} "
            f"{ttft_str:>15} "
            f"{tpot_str:>15} "
            f"{_fmt_num(lvl['itl_ms']['p99'], 1, 'ms'):>9} "
            f"{_fmt_num(lvl['preemptions_delta'], 0):>7} "
            f"{kv_str:>8}"
        )

    exp3 = report["experiments"].get("accuracy_parity")
    if exp3 is None:
        print("\n[Experiment 3] Accuracy Parity: skipped (--skip-parity)")
        return

    print(
        f"\n[Experiment 3] Offline FP8 + Dynamic LoRA Accuracy Parity "
        f"(n={exp3['num_examples']}, max_tokens={exp3['max_tokens']})"
    )
    ref = exp3.get("phase_8d_nf4_reference") or {}
    deltas = exp3.get("deltas_fp8_minus_nf4") or {}

    for served_model, metrics in exp3["models"].items():
        ref_metrics = (ref.get(served_model) or {}).get("metrics") or {}
        delta_metrics = deltas.get(served_model) or {}
        print(f"\n  Model: {served_model} (wall={metrics['wall_clock_seconds']:.1f}s)")
        print(f"  {'Metric':<30} {'FP8 (vLLM)':>12} {'NF4 (Ph 8D)':>12} {'Delta':>10}")
        for key in (
            "strict_grounding_pass_rate",
            "refusal_recall",
            "refusal_precision",
            "refusal_f1",
            "failure_to_refuse_rate",
            "false_refusal_rate",
            "exact_refusal_prefix_rate",
            "gold_recall",
            "citation_precision",
            "think_leakage_rate",
            "truncation_rate",
        ):
            print(
                f"  {key:<30} "
                f"{_fmt_pct(metrics.get(key)):>12} "
                f"{_fmt_pct(ref_metrics.get(key)):>12} "
                f"{_fmt_delta_pct(delta_metrics.get(key)):>10}"
            )
        cur_tok = metrics.get("median_output_tokens")
        ref_tok = ref_metrics.get("median_output_tokens")
        d_tok = delta_metrics.get("median_output_tokens")
        d_tok_str = f"{d_tok:+.1f}" if d_tok is not None else "n/a"
        print(
            f"  {'median_output_tokens':<30} "
            f"{_fmt_num(cur_tok, 1):>12} "
            f"{_fmt_num(ref_tok, 1):>12} "
            f"{d_tok_str:>10}"
        )


def _parse_concurrency_levels(raw: str) -> list[int]:
    levels = [int(item.strip()) for item in raw.split(",") if item.strip()]
    if not levels or any(lvl <= 0 for lvl in levels):
        raise argparse.ArgumentTypeError("--concurrency-levels must contain positive integers")
    return levels


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Phase 9C Gate 3 vLLM serving and FP8 accuracy-parity benchmarks."
    )
    parser.add_argument("--base-url", default="http://127.0.0.1:8001")
    parser.add_argument("--model", default="rag-dpo")
    parser.add_argument("--base-served-model", default="rag-sft")
    parser.add_argument("--data-path", default="data/eval_stress_test.jsonl")
    parser.add_argument("--output", default="artifacts/phase_9c_vllm_benchmark.json")
    parser.add_argument(
        "--concurrency-levels",
        type=_parse_concurrency_levels,
        default=[1, 4, 8],
        help="Comma-separated concurrency levels for Experiment 2 (default: 1,4,8).",
    )
    parser.add_argument(
        "--requests-per-level",
        type=int,
        default=24,
        help="Requests dispatched per concurrency level in Experiment 2 (default: 24).",
    )
    parser.add_argument(
        "--prefix-contexts",
        type=int,
        default=10,
        help="Distinct 5-chunk contexts for Experiment 1 (default: 10).",
    )
    parser.add_argument(
        "--warm-repeats",
        type=int,
        default=2,
        help="Warm follow-up questions per context in Experiment 1 (default: 2).",
    )
    parser.add_argument(
        "--parity-limit",
        type=int,
        default=None,
        help="Optional cap on eval_stress_test rows for Experiment 3 (default: all rows).",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=180,
        help="Max output tokens for serving latency benchmarks (Experiments 1 & 2, default: 180).",
    )
    parser.add_argument(
        "--parity-max-tokens",
        type=int,
        default=320,
        help="Max output tokens for Experiment 3 parity eval (default: 320, matching Phase 8D).",
    )
    parser.add_argument(
        "--skip-parity",
        action="store_true",
        default=False,
        help="Skip Experiment 3 (accuracy parity evaluation).",
    )
    return parser.parse_args(argv)


async def _run_all(args: argparse.Namespace) -> dict[str, Any]:
    data_path = Path(args.data_path)
    if not data_path.exists():
        candidate = TRAINING_ROOT / args.data_path
        if candidate.exists():
            data_path = candidate
    records = _load_jsonl(data_path)
    if not records:
        raise RuntimeError(f"No records loaded from {data_path}")

    timeout = httpx.Timeout(connect=10.0, read=180.0, write=30.0, pool=30.0)
    limits = httpx.Limits(max_connections=64, max_keepalive_connections=32)

    async with httpx.AsyncClient(timeout=timeout, limits=limits) as client:
        print(f"Warming up {args.model} at {args.base_url} ...")
        await run_warmup(client, args.base_url, args.model)

        print("Running Experiment 1: Prefix Cache Speedup + LoRA Isolation ...")
        exp1 = await run_experiment_1_prefix_cache(
            client=client,
            base_url=args.base_url,
            model=args.model,
            base_served_model=args.base_served_model,
            records=records,
            prefix_contexts=args.prefix_contexts,
            warm_repeats=args.warm_repeats,
            max_tokens=args.max_tokens,
        )

        print(
            f"Running Experiment 2: Concurrency Scaling {args.concurrency_levels} "
            f"({args.requests_per_level} req/level) ..."
        )
        exp2 = await run_experiment_2_concurrency_scaling(
            client=client,
            base_url=args.base_url,
            model=args.model,
            records=records,
            concurrency_levels=args.concurrency_levels,
            requests_per_level=args.requests_per_level,
            max_tokens=args.max_tokens,
        )

        exp3: dict[str, Any] | None = None
        if not args.skip_parity:
            n_eval = args.parity_limit or len(records)
            print(
                f"Running Experiment 3: FP8 + Dynamic LoRA Accuracy Parity "
                f"(n={n_eval}, models={args.base_served_model}, {args.model}) ..."
            )
            exp3 = await run_experiment_3_parity(
                client=client,
                base_url=args.base_url,
                model=args.model,
                base_served_model=args.base_served_model,
                records=records,
                parity_limit=args.parity_limit,
                max_tokens=args.parity_max_tokens,
                concurrency=4,
            )

    return {
        "timestamp": datetime.now(UTC).isoformat(),
        "base_url": args.base_url,
        "model": args.model,
        "base_served_model": args.base_served_model,
        "data_path": str(data_path),
        "config": {
            "concurrency_levels": args.concurrency_levels,
            "requests_per_level": args.requests_per_level,
            "prefix_contexts": args.prefix_contexts,
            "warm_repeats": args.warm_repeats,
            "parity_limit": args.parity_limit,
            "max_tokens": args.max_tokens,
            "parity_max_tokens": args.parity_max_tokens,
            "skip_parity": args.skip_parity,
        },
        "experiments": {
            "prefix_cache_speedup": exp1,
            "concurrency_scaling": exp2,
            "accuracy_parity": exp3,
        },
    }


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    report = asyncio.run(_run_all(args))

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    _print_summary(report)
    print(f"\nSaved benchmark report to {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
