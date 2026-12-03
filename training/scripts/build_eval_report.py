"""Aggregate Phase 8D scores into a metrics JSON and a gate Markdown report."""

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

TRAINING_ROOT = Path(__file__).resolve().parents[1]

ALL_CATEGORIES = (
    "exact_numeric_citation",
    "gold_dropped_unanswerable",
    "premise_or_period_trap_unanswerable",
    "multi_source_synthesis",
    "single_source",
    "multi_source",
    "hard_negative_refusal",
)

PAIRWISE_METRICS = (
    "end_to_end_pass",
    "strict_grounding_pass",
    "refusal_correct",
    "failure_to_refuse",
    "false_refusal",
    "is_faithful",
)

MODEL_PAIRS = (("base", "sft"), ("sft", "sft_dpo"), ("base", "sft_dpo"))


def _load_jsonl(path: Path) -> list[dict]:
    records: list[dict] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            records.append(json.loads(line))
    return records


def _median(values: list[float]) -> float | None:
    if not values:
        return None
    return float(np.median(values))


def _rate(rows: list[dict], key: str) -> float | None:
    values = [r[key] for r in rows if r.get(key) is not None]
    return (sum(values) / len(values)) if values else None


def _mean(values: list[float]) -> float | None:
    values = [v for v in values if v is not None]
    return (sum(values) / len(values)) if values else None


def _aggregate(rows: list[dict]) -> dict:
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
        refusal_f1 = 2 * refusal_precision * refusal_recall / (refusal_precision + refusal_recall)
    else:
        refusal_f1 = None

    judged = [r for r in answerable_rows if r.get("is_faithful") is not None]
    key_fact_recall_values = [
        r["key_fact_recall"] for r in answerable_rows if r.get("key_fact_recall") is not None
    ]

    return {
        "count": len(rows),
        "refusal_precision": refusal_precision,
        "refusal_recall": refusal_recall,
        "refusal_f1": refusal_f1,
        "failure_to_refuse_rate": _rate(refusal_rows, "failure_to_refuse"),
        "false_refusal_rate": _rate(answerable_rows, "false_refusal"),
        "strict_grounding_pass_rate": _rate(rows, "strict_grounding_pass"),
        "collision_adjusted_citation_pass_rate": _rate(rows, "collision_adjusted_citation_pass"),
        "gold_recall": _mean([r["gold_recall_frac"] for r in answerable_rows]),
        "citation_precision": _mean([r["citation_precision"] for r in answerable_rows]),
        "attempted_answer_faithfulness_rate": _rate(judged, "is_faithful"),
        "key_fact_recall": _mean(key_fact_recall_values),
        "citation_alignment_rate": _rate(judged, "citation_alignment_ok"),
        "end_to_end_pass_rate": _rate(rows, "end_to_end_pass"),
        "think_leakage_rate": _rate(rows, "has_think_tag"),
        "truncation_rate": _rate(rows, "hit_max_tokens"),
        "median_output_tokens": _median(
            [r["output_tokens"] for r in rows if r.get("output_tokens") is not None]
        ),
        "median_latency_seconds": _median(
            [r["latency_seconds"] for r in rows if r.get("latency_seconds") is not None]
        ),
    }


def _paired_values(rows_a, rows_b, key, subset_pred=None) -> list[tuple[int, int]]:
    map_a = {r["example_id"]: r for r in rows_a}
    map_b = {r["example_id"]: r for r in rows_b}
    pairs: list[tuple[int, int]] = []
    for eid in set(map_a) & set(map_b):
        ra, rb = map_a[eid], map_b[eid]
        if subset_pred is not None and not subset_pred(ra):
            continue
        va, vb = ra.get(key), rb.get(key)
        if va is None or vb is None:
            continue
        pairs.append((int(bool(va)), int(bool(vb))))
    return pairs


def _bootstrap_diff_ci(pairs, n_samples, seed) -> tuple[float, float]:
    if not pairs:
        return (0.0, 0.0)
    rng = np.random.default_rng(seed)
    n = len(pairs)
    a = np.array([p[0] for p in pairs], dtype=float)
    b = np.array([p[1] for p in pairs], dtype=float)
    diffs = []
    for _ in range(n_samples):
        idx = rng.integers(0, n, n)
        diffs.append(float(b[idx].mean() - a[idx].mean()))
    return (float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5)))


def _mcnemar_pvalue(pairs) -> float:
    b = sum(1 for a, bv in pairs if a == 0 and bv == 1)
    c = sum(1 for a, bv in pairs if a == 1 and bv == 0)
    if b + c == 0:
        return 1.0
    return float(binomtest(b, b + c, 0.5).pvalue)


_SUBSETS = {
    "refusal_correct": lambda r: r["expected_behavior"] == "refuse",
    "failure_to_refuse": lambda r: r["expected_behavior"] == "refuse",
    "false_refusal": lambda r: r["expected_behavior"] == "answer",
    "is_faithful": lambda r: r.get("is_faithful") is not None,
}


def _pairwise(rows_by_model: dict[str, list[dict]], n_samples: int, seed: int) -> dict:
    result: dict[str, dict] = {}
    for name_a, name_b in MODEL_PAIRS:
        if name_a not in rows_by_model or name_b not in rows_by_model:
            continue
        rows_a, rows_b = rows_by_model[name_a], rows_by_model[name_b]
        pair_key = f"{name_a}->{name_b}"
        result[pair_key] = {}
        for metric in PAIRWISE_METRICS:
            pairs = _paired_values(rows_a, rows_b, metric, _SUBSETS.get(metric))
            ci_low, ci_high = _bootstrap_diff_ci(pairs, n_samples, seed)
            result[pair_key][metric] = {
                "n_pairs": len(pairs),
                "mean_diff": (
                    (np.mean([p[1] for p in pairs]) - np.mean([p[0] for p in pairs]))
                    if pairs
                    else 0.0
                ),
                "ci_95": [ci_low, ci_high],
                "mcnemar_p": _mcnemar_pvalue(pairs),
            }
    return result


def _promotion_verdict(agg_sft: dict, agg_dpo: dict) -> str:
    sft_grounding = agg_sft.get("end_to_end_pass_rate") or 0.0
    dpo_grounding = agg_dpo.get("end_to_end_pass_rate") or 0.0
    sft_kfr = agg_sft.get("key_fact_recall") or 0.0
    dpo_kfr = agg_dpo.get("key_fact_recall") or 0.0
    grounding_held = dpo_grounding >= sft_grounding - 0.005
    kfr_ok = (sft_kfr - dpo_kfr) <= 0.03
    if grounding_held and kfr_ok:
        return "PROMOTE SFT+DPO"
    if not kfr_ok:
        return "KEEP SFT"
    return "INVESTIGATE"


def _flip_entry(eid, record, before, after):
    return {
        "example_id": eid,
        "category": record.get("category"),
        "question": record.get("question"),
        "before_answer": before.get("generated_answer"),
        "after_answer": after.get("generated_answer"),
    }


def _failure_entry(eid, record, row):
    return {
        "example_id": eid,
        "category": record.get("category"),
        "question": record.get("question"),
        "answer": row.get("generated_answer"),
        "academic_collision_ids": row.get("academic_collision_ids", []),
        "violations": row.get("violations", []),
    }


def _flip_examples(rows_by_model: dict[str, list[dict]], data_cache: dict[str, dict]) -> dict:
    base = {r["example_id"]: r for r in rows_by_model.get("base", [])}
    sft = {r["example_id"]: r for r in rows_by_model.get("sft", [])}
    dpo = {r["example_id"]: r for r in rows_by_model.get("sft_dpo", [])}

    flips = {"base_to_sft": [], "sft_to_dpo": [], "remaining_dpo_failures": []}
    for eid in set(base) & set(sft) & set(dpo):
        b, s, d = base[eid], sft[eid], dpo[eid]
        record = data_cache.get(eid, {})
        if b.get("end_to_end_pass") == 0 and s.get("end_to_end_pass") == 1:
            flips["base_to_sft"].append(_flip_entry(eid, record, b, s))
        if s.get("end_to_end_pass") == 0 and d.get("end_to_end_pass") == 1:
            flips["sft_to_dpo"].append(_flip_entry(eid, record, s, d))
        if d.get("end_to_end_pass") == 0:
            flips["remaining_dpo_failures"].append(_failure_entry(eid, record, d))
    for key in flips:
        flips[key] = flips[key][:3]
    return flips


def _fmt(value, digits=4):
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _write_markdown(report: dict, path: Path) -> None:
    lines: list[str] = []
    lines.append("# Gate 2 — Post-Training Ablation (Base vs SFT vs SFT+DPO)\n")
    lines.append(f"Generated: {report['generated']}\n")
    lines.append(f"## Promotion Gate Verdict: **{report['promotion_verdict']}**\n")

    lines.append("## Overall Metrics\n")
    lines.append("| metric | base | sft | sft_dpo |")
    lines.append("|---|---|---|---|")
    metrics = [
        ("count", "count"),
        ("end_to_end_pass_rate", "End-to-end pass"),
        ("strict_grounding_pass_rate", "Strict grounding pass"),
        ("collision_adjusted_citation_pass_rate", "Collision-adjusted citation pass"),
        ("refusal_recall", "Refusal recall"),
        ("refusal_precision", "Refusal precision"),
        ("refusal_f1", "Refusal F1"),
        ("failure_to_refuse_rate", "Failure-to-refuse"),
        ("false_refusal_rate", "False-refusal"),
        ("gold_recall", "Gold recall"),
        ("citation_precision", "Citation precision"),
        ("attempted_answer_faithfulness_rate", "Faithfulness (attempted)"),
        ("key_fact_recall", "Key-fact recall"),
        ("citation_alignment_rate", "Citation alignment"),
        ("think_leakage_rate", "<think> leakage"),
        ("truncation_rate", "Max-token truncation"),
        ("median_output_tokens", "Median output tokens"),
        ("median_latency_seconds", "Median latency (s)"),
    ]
    for key, label in metrics:
        row = [label]
        for model in ("base", "sft", "sft_dpo"):
            agg = report["aggregates"].get(model, {}).get("overall", {})
            row.append(_fmt(agg.get(key)))
        lines.append("| " + " | ".join(row) + " |")
    lines.append("")

    bench_metrics = [
        "count",
        "end_to_end_pass_rate",
        "strict_grounding_pass_rate",
        "collision_adjusted_citation_pass_rate",
        "failure_to_refuse_rate",
        "false_refusal_rate",
        "gold_recall",
        "attempted_answer_faithfulness_rate",
        "key_fact_recall",
        "citation_alignment_rate",
    ]
    lines.append("## Per-Benchmark Metrics\n")
    for benchmark in ("stress_test", "held_out"):
        lines.append(f"### {benchmark}\n")
        lines.append("| metric | base | sft | sft_dpo |")
        lines.append("|---|---|---|---|")
        for key in bench_metrics:
            row = [key]
            for model in ("base", "sft", "sft_dpo"):
                agg = report["aggregates"].get(model, {}).get("benchmarks", {}).get(benchmark, {})
                row.append(_fmt(agg.get(key)))
            lines.append("| " + " | ".join(row) + " |")
        lines.append("")

    cat_metrics = [
        "count",
        "end_to_end_pass_rate",
        "strict_grounding_pass_rate",
        "failure_to_refuse_rate",
        "false_refusal_rate",
        "key_fact_recall",
    ]
    lines.append("## Per-Category Breakdown\n")
    for key in cat_metrics:
        lines.append(f"### {key}\n")
        lines.append("| category | base | sft | sft_dpo |")
        lines.append("|---|---|---|---|")
        for category in ALL_CATEGORIES:
            row = [category]
            for model in ("base", "sft", "sft_dpo"):
                agg = report["aggregates"].get(model, {}).get("categories", {}).get(category, {})
                row.append(_fmt(agg.get(key)))
            lines.append("| " + " | ".join(row) + " |")
        lines.append("")

    lines.append("## Pairwise Comparisons (bootstrap 95% CI + McNemar p)\n")
    for pair_key, metrics_map in report["pairwise"].items():
        lines.append(f"### {pair_key}\n")
        lines.append("| metric | n | mean diff | 95% CI | McNemar p |")
        lines.append("|---|---|---|---|---|")
        for metric, stats in metrics_map.items():
            lines.append(
                f"| {metric} | {stats['n_pairs']} | {_fmt(stats['mean_diff'])} | "
                f"[{_fmt(stats['ci_95'][0])}, {_fmt(stats['ci_95'][1])}] | "
                f"{_fmt(stats['mcnemar_p'], 4)} |"
            )
        lines.append("")

    lines.append("## Qualitative Flip Examples\n")
    labels = {
        "base_to_sft": "Base fail -> SFT pass",
        "sft_to_dpo": "SFT fail -> SFT+DPO pass",
        "remaining_dpo_failures": "Remaining SFT+DPO failures",
    }
    for key, label in labels.items():
        lines.append(f"### {label}\n")
        for example in report["flip_examples"].get(key, []):
            lines.append(f"- **{example['example_id']}** ({example.get('category')})")
            lines.append(f"  - Q: {str(example.get('question'))[:200]}")
            if "before_answer" in example:
                lines.append(f"  - before: {str(example.get('before_answer'))[:200]}")
                lines.append(f"  - after: {str(example.get('after_answer'))[:200]}")
            else:
                lines.append(f"  - answer: {str(example.get('answer'))[:200]}")
                if example.get("academic_collision_ids"):
                    lines.append(f"  - academic_collision_ids: {example['academic_collision_ids']}")
            lines.append("")
        if not report["flip_examples"].get(key):
            lines.append("(none)\n")

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build the Phase 8D evaluation report.")
    parser.add_argument("--scores-dir", default="outputs/eval_scores")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--metrics-out", default="artifacts/phase_8d_metrics.json")
    parser.add_argument(
        "--report-out", default="../docs/benchmarks/gate_2_post_training_ablation.md"
    )
    parser.add_argument("--models", default="base,sft,sft_dpo")
    parser.add_argument("--benchmarks", default="stress_test,held_out")
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    selected_models = [m.strip() for m in args.models.split(",") if m.strip()]
    selected_benchmarks = [b.strip() for b in args.benchmarks.split(",") if b.strip()]

    scores_dir = Path(args.scores_dir)
    data_dir = Path(args.data_dir)

    data_cache: dict[str, dict] = {}
    for benchmark in selected_benchmarks:
        data_cache.update(
            {r["example_id"]: r for r in _load_jsonl(data_dir / f"eval_{benchmark}.jsonl")}
        )

    rows_by_model: dict[str, list[dict]] = {}
    for model in selected_models:
        rows_by_model[model] = []
        for benchmark in selected_benchmarks:
            path = scores_dir / f"{model}_{benchmark}_scored.jsonl"
            if path.exists():
                rows_by_model[model].extend(_load_jsonl(path))

    aggregates: dict[str, dict] = {}
    for model in selected_models:
        rows = rows_by_model[model]
        per_benchmark: dict[str, dict] = {}
        for benchmark in selected_benchmarks:
            bench_rows = [r for r in rows if r.get("benchmark") == benchmark]
            per_benchmark[benchmark] = _aggregate(bench_rows)
        per_category: dict[str, dict] = {}
        for category in ALL_CATEGORIES:
            cat_rows = [r for r in rows if r.get("category") == category]
            if cat_rows:
                per_category[category] = _aggregate(cat_rows)
        aggregates[model] = {
            "overall": _aggregate(rows),
            "benchmarks": per_benchmark,
            "categories": per_category,
        }

    pairwise = _pairwise(rows_by_model, args.bootstrap_samples, args.seed)

    verdict = "INVESTIGATE"
    if "sft" in aggregates and "sft_dpo" in aggregates:
        verdict = _promotion_verdict(aggregates["sft"]["overall"], aggregates["sft_dpo"]["overall"])

    flip_examples = _flip_examples(rows_by_model, data_cache)

    report = {
        "generated": datetime.now(UTC).isoformat(),
        "promotion_verdict": verdict,
        "aggregates": aggregates,
        "pairwise": pairwise,
        "flip_examples": flip_examples,
    }

    metrics_path = Path(args.metrics_out)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    report_path = Path(args.report_out)
    _write_markdown(report, report_path)

    print(f"Promotion verdict: {verdict}")
    print(f"Metrics written to {metrics_path}")
    print(f"Report written to {report_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
