"""Tier 1 + Tier 2 scoring for the Phase 8D evaluation."""

import argparse
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from pydantic import BaseModel
from rag_prompt_format import (
    NUM_SOURCES,
    REFUSAL_PREFIX,
    GeminiGenerator,
    estimate_cost,
    estimate_tokens,
    extract_citations,
    is_refusal,
    verify_grounded_response,
)

MULTI_SOURCE_CATEGORIES = {"multi_source", "multi_source_synthesis"}

_HEADER_RE = re.compile(r"^\[\d+\]\s*\(doc_id:")
_BRACKET_RE = re.compile(r"\[([0-9,\s]+)\]")
_ESTIMATED_JUDGE_OUTPUT_TOKENS = 200


class JudgeEvaluation(BaseModel):
    is_faithful: bool
    unsupported_claims: list[str]
    supported_facts_count: int
    citation_alignment_ok: bool
    brief_rationale: str


def _load_jsonl(path: Path) -> list[dict]:
    records: list[dict] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            records.append(json.loads(line))
    return records


def _load_done_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    ids: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            ids.add(json.loads(line)["example_id"])
        except (json.JSONDecodeError, KeyError):
            continue
    return ids


def _source_bracket_ints(user_content: str) -> set[int]:
    lines = [line for line in user_content.split("\n") if not _HEADER_RE.match(line.strip())]
    body = "\n".join(lines)
    ints: set[int] = set()
    for match in _BRACKET_RE.finditer(body):
        for part in match.group(1).split(","):
            part = part.strip()
            if part.isdigit():
                ints.add(int(part))
    return ints


def _score_tier1(record: dict, generated_answer: str) -> dict:
    gold_ids = record["gold_citation_ids"]
    category = record["category"]
    is_refusal_task = record["expected_behavior"] == "refuse"

    answer = generated_answer
    predicted_refusal = is_refusal(answer)
    exact_refusal_prefix = answer.strip().startswith(REFUSAL_PREFIX)
    cited_ids = extract_citations(answer)
    cited_set = set(cited_ids)

    refusal_correct = predicted_refusal if is_refusal_task else None
    failure_to_refuse = is_refusal_task and not predicted_refusal
    false_refusal = (not is_refusal_task) and predicted_refusal
    refusal_zero_citations = (len(cited_ids) == 0) if is_refusal_task else None

    violations = verify_grounded_response(
        answer,
        gold_ids,
        is_refusal_task=is_refusal_task,
        require_all_gold=(category in MULTI_SOURCE_CATEGORIES),
    )
    strict_grounding_pass = len(violations) == 0

    gold_set = set(gold_ids)
    gold_recall_all = None
    gold_recall_frac = None
    citation_precision = None
    academic_collision_ids: list[int] = []
    has_academic_bracket_collision = False
    collision_adjusted_citation_pass = strict_grounding_pass

    if not is_refusal_task:
        gold_recall_all = bool(gold_set) and all(g in cited_set for g in gold_set)
        gold_recall_frac = (len(cited_set & gold_set) / len(gold_set)) if gold_set else 0.0
        citation_precision = (len(cited_set & gold_set) / len(cited_set)) if cited_set else 0.0

        source_ints = _source_bracket_ints(record["messages"][1]["content"])
        stray = [c for c in cited_ids if c > NUM_SOURCES or c not in gold_set]
        academic_collision_ids = sorted({c for c in stray if c in source_ints})
        has_academic_bracket_collision = bool(academic_collision_ids)

        if has_academic_bracket_collision:
            adjusted = answer
            for cid in sorted(set(academic_collision_ids)):
                adjusted = re.sub(rf"\[{cid}\]", "", adjusted)
            adjusted_violations = verify_grounded_response(
                adjusted,
                gold_ids,
                is_refusal_task=False,
                require_all_gold=(category in MULTI_SOURCE_CATEGORIES),
            )
            collision_adjusted_citation_pass = len(adjusted_violations) == 0

    return {
        "predicted_refusal": predicted_refusal,
        "exact_refusal_prefix": exact_refusal_prefix,
        "refusal_correct": refusal_correct,
        "failure_to_refuse": failure_to_refuse,
        "false_refusal": false_refusal,
        "refusal_zero_citations": refusal_zero_citations,
        "cited_ids": cited_ids,
        "violations": violations,
        "strict_grounding_pass": strict_grounding_pass,
        "gold_recall_all": gold_recall_all,
        "gold_recall_frac": gold_recall_frac,
        "citation_precision": citation_precision,
        "academic_collision_ids": academic_collision_ids,
        "has_academic_bracket_collision": has_academic_bracket_collision,
        "collision_adjusted_citation_pass": collision_adjusted_citation_pass,
    }


def _build_judge_prompt(record: dict, generated_answer: str) -> str:
    user_content = record["messages"][1]["content"]
    facts_text = "\n".join(f"- {fact}" for fact in record["expected_key_facts"])
    return (
        "You are a strict, model-blind evaluator of a document-grounded answer.\n\n"
        "Below are 5 numbered sources and a question.\n\n"
        f"{user_content}\n\n"
        "Expected key facts:\n"
        f"{facts_text}\n\n"
        "Candidate response:\n"
        f"{generated_answer}\n\n"
        "Verify every factual claim in the candidate response strictly against the 5 "
        "sources. When judging factual faithfulness, ignore verbatim-copied paper "
        "bibliography numbers such as [39] that are not inline source citations.\n"
        "Evaluate:\n"
        '1. "is_faithful": true only if every factual claim is supported by the sources.\n'
        '2. "unsupported_claims": list of any unsupported claims.\n'
        '3. "supported_facts_count": how many of the expected key facts are accurately stated.\n'
        '4. "citation_alignment_ok": true if inline [1]-[5] citations align with the source.\n'
        '5. "brief_rationale": one sentence.\n\n'
        'Return strict JSON with keys "is_faithful", "unsupported_claims", '
        '"supported_facts_count", "citation_alignment_ok", "brief_rationale".'
    )


def _run_judge(record: dict, generated_answer: str, gen: GeminiGenerator) -> dict:
    prompt = _build_judge_prompt(record, generated_answer)
    result = gen.generate(JudgeEvaluation, prompt)
    n_facts = len(record["expected_key_facts"])
    supported = max(0, min(int(result.supported_facts_count), n_facts))
    return {
        "is_faithful": result.is_faithful,
        "unsupported_claims": result.unsupported_claims,
        "supported_facts_count": supported,
        "key_fact_recall": (supported / n_facts) if n_facts else 0.0,
        "citation_alignment_ok": result.citation_alignment_ok,
        "brief_rationale": result.brief_rationale,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Score Phase 8D evaluation predictions.")
    parser.add_argument("--preds-dir", default="outputs/eval_preds")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--output-dir", default="outputs/eval_scores")
    parser.add_argument("--models", default="base,sft,sft_dpo")
    parser.add_argument("--benchmarks", default="stress_test,held_out")
    parser.add_argument("--judge", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--judge-model", default="gemini-3.8-flash")
    parser.add_argument("--thinking-level", default="low")
    parser.add_argument("--concurrency", type=int, default=6)
    parser.add_argument("--rpm", type=float, default=None)
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    selected_models = [m.strip() for m in args.models.split(",") if m.strip()]
    selected_benchmarks = [b.strip() for b in args.benchmarks.split(",") if b.strip()]

    data_dir = Path(args.data_dir)
    preds_dir = Path(args.preds_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    gen = None
    if args.judge and not args.dry_run:
        gen = GeminiGenerator(
            model=args.judge_model, thinking_level=args.thinking_level, rpm=args.rpm
        )
        gen.ensure_ready()

    total_judge_calls = 0
    total_judge_input_tokens = 0
    data_cache: dict[str, dict[str, dict]] = {}

    for model_key in selected_models:
        for benchmark in selected_benchmarks:
            preds_path = preds_dir / f"{model_key}_{benchmark}.jsonl"
            if not preds_path.exists():
                print(f"[skip] no predictions: {preds_path}")
                continue

            if benchmark not in data_cache:
                data_cache[benchmark] = {
                    r["example_id"]: r for r in _load_jsonl(data_dir / f"eval_{benchmark}.jsonl")
                }
            data = data_cache[benchmark]

            scored_path = output_dir / f"{model_key}_{benchmark}_scored.jsonl"
            done_ids = _load_done_ids(scored_path) if args.resume else set()
            pending = [p for p in _load_jsonl(preds_path) if p["example_id"] not in done_ids]

            final_rows: list[dict] = []
            judge_tasks: list[tuple[dict, dict, dict]] = []
            for pred in pending:
                record = data.get(pred["example_id"])
                if record is None:
                    continue
                tier1 = _score_tier1(record, pred["generated_answer"])
                merged = {
                    **pred,
                    "category": record["category"],
                    "expected_behavior": record["expected_behavior"],
                    "gold_citation_ids": record["gold_citation_ids"],
                    "question": record["question"],
                    **tier1,
                }

                if record["expected_behavior"] == "refuse":
                    merged.update(
                        {
                            "judge_skipped_reason": "refusal_task",
                            "is_faithful": None,
                            "citation_alignment_ok": None,
                            "key_fact_recall": None,
                        }
                    )
                    merged["end_to_end_pass"] = bool(
                        tier1["refusal_correct"]
                        and tier1["exact_refusal_prefix"]
                        and tier1["refusal_zero_citations"]
                    )
                elif tier1["false_refusal"]:
                    merged.update(
                        {
                            "judge_skipped_reason": "false_refusal",
                            "is_faithful": None,
                            "citation_alignment_ok": None,
                            "key_fact_recall": 0.0,
                        }
                    )
                    merged["end_to_end_pass"] = False
                elif args.judge:
                    merged["judge_skipped_reason"] = None
                    judge_tasks.append((record, pred, merged))
                else:
                    merged.update(
                        {
                            "judge_skipped_reason": "no_judge",
                            "is_faithful": None,
                            "citation_alignment_ok": None,
                            "key_fact_recall": None,
                        }
                    )
                    merged["end_to_end_pass"] = bool(tier1["strict_grounding_pass"])

                final_rows.append(merged)

            if args.judge and judge_tasks:
                if args.dry_run:
                    for _record, _pred, merged in judge_tasks:
                        merged.update(
                            {
                                "judge_skipped_reason": "dry_run",
                                "is_faithful": None,
                                "citation_alignment_ok": None,
                                "key_fact_recall": None,
                            }
                        )
                        merged["end_to_end_pass"] = bool(merged["strict_grounding_pass"])
                else:

                    def _judge(task: tuple[dict, dict, dict]) -> None:
                        record, pred, merged = task
                        try:
                            result = _run_judge(record, pred["generated_answer"], gen)
                            merged.update(result)
                            merged["judge_skipped_reason"] = None
                            merged["end_to_end_pass"] = bool(
                                merged["strict_grounding_pass"]
                                and result["is_faithful"] is True
                                and result["citation_alignment_ok"] is True
                            )
                        except Exception as exc:
                            print(f"[fail] {pred['example_id']}: {exc}", file=sys.stderr)
                            merged.update(
                                {
                                    "judge_skipped_reason": "judge_failed",
                                    "is_faithful": None,
                                    "citation_alignment_ok": None,
                                    "key_fact_recall": None,
                                }
                            )
                            merged["end_to_end_pass"] = bool(merged["strict_grounding_pass"])

                    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
                        futures = [pool.submit(_judge, task) for task in judge_tasks]
                        for future in as_completed(futures):
                            future.result()

            if not args.dry_run:
                mode = "a" if args.resume else "w"
                with scored_path.open(mode, encoding="utf-8") as handle:
                    for row in final_rows:
                        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                        handle.flush()

            total_judge_calls += len(judge_tasks)
            for record, pred, _ in judge_tasks:
                total_judge_input_tokens += estimate_tokens(
                    _build_judge_prompt(record, pred["generated_answer"])
                )

    if args.dry_run:
        total_output = total_judge_calls * _ESTIMATED_JUDGE_OUTPUT_TOKENS
        cost = estimate_cost(args.judge_model, total_judge_input_tokens, total_output)
        print(f"\nDry run: {total_judge_calls} Tier-2 judge calls")
        print(f"Estimated judge input tokens:  {total_judge_input_tokens:,}")
        print(f"Estimated judge output tokens: {total_output:,}")
        print(f"Estimated cost ({args.judge_model}): ${cost:.4f}")
    elif gen is not None:
        print(
            f"\nJudge tokens: prompt={gen.prompt_token_count}, "
            f"candidates={gen.candidates_token_count}, "
            f"thoughts={gen.thoughts_token_count}, cost=${gen.estimate_cost():.4f}"
        )

    return 0


if __name__ == "__main__":
    sys.exit(main())
