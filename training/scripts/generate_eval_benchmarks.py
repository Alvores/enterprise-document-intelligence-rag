"""Generate the two frozen evaluation benchmarks.

Builds answerable and refusal evaluation items strictly from
``chunks_test_stress.jsonl`` (FOMC minutes) and ``chunks_test_held_out.jsonl``
(Attention Is All You Need). The reference answer is verified for grounding and
citation correctness before it is frozen into the benchmark JSONL.

Example:
    uv run --group data python scripts/generate_eval_benchmarks.py --dry-run
    uv run --group data python scripts/generate_eval_benchmarks.py --stress-size 100
"""

import argparse
import json
import random
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from pydantic import BaseModel
from rag_prompt_format import (
    NUM_SOURCES,
    RAG_SYSTEM_PROMPT,
    REFUSAL_PREFIX,
    GeminiGenerator,
    build_source_pack,
    draw_anchor,
    estimate_cost,
    estimate_tokens,
    format_rag_user_prompt,
    format_sources,
    is_valid_anchor,
    load_chunks_by_split,
    verify_grounded_response,
)

TRAINING_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = TRAINING_ROOT / "data"

STRESS_CATEGORIES = (
    "exact_numeric_citation",
    "gold_dropped_unanswerable",
    "premise_or_period_trap_unanswerable",
    "multi_source_synthesis",
)
HELD_OUT_CATEGORIES = ("single_source", "multi_source", "hard_negative_refusal")

CATEGORY_MODE = {
    "exact_numeric_citation": "single_source",
    "gold_dropped_unanswerable": "hard_negative_refusal",
    "premise_or_period_trap_unanswerable": "single_source",
    "multi_source_synthesis": "multi_source",
    "single_source": "single_source",
    "multi_source": "multi_source",
    "hard_negative_refusal": "hard_negative_refusal",
}

REFUSAL_CATEGORIES = {
    "gold_dropped_unanswerable",
    "premise_or_period_trap_unanswerable",
    "hard_negative_refusal",
}

MULTI_SOURCE_CATEGORIES = {"multi_source_synthesis", "multi_source"}

ESTIMATED_OUTPUT_TOKENS = 180
_MAX_BUILD_ATTEMPTS = 24

_NUMERIC_KEYWORDS = (
    "%",
    "percent",
    "basis point",
    "bp",
    "bps",
    "rate",
    "june",
    "july",
    "march",
    "september",
    "december",
    "2025",
    "2026",
)

_NO_META_LEAK = "Do not reference doc_id, page, source [N], or the anchor in the question."

_TRAP_ARCHETYPES = (
    "A trap question asking about a FUTURE or unmentioned time period (e.g. July "
    "2026, Q3 2026, or 2029) that is not covered by any of the sources.",
    "A trap question asking for a specific macroeconomic metric that is absent from "
    "the sources (e.g. headline CPI, core CPI, the 30-year mortgage rate, the 5-year "
    "Treasury yield, or M2 money supply).",
    "A trap question asking about a specific country, central bank, or sector that is "
    "absent from the sources (e.g. the Bank of Japan, the People's Bank of China, "
    "Brazil, or the commercial real estate delinquency rate).",
    "A trap question asking for exact numeric details that are absent from the "
    "sources (e.g. the exact basis-point size of proposed rate cuts, individual "
    "participant dot-plot medians, or the exact dollar amount of reserve purchases).",
    "A trap question asking about an unstated forward commitment or specific trigger "
    "threshold (e.g. what exact unemployment rate threshold would trigger a rate cut).",
)


class EvalGeneration(BaseModel):
    question: str
    reference_answer: str
    expected_key_facts: list[str]


def _gold_str(gold_ids: list[int]) -> str:
    return ", ".join(str(i) for i in gold_ids) or "none"


def _is_numeric_anchor(chunk: dict) -> bool:
    text = str(chunk.get("window_text", "")).lower()
    if not any(ch.isdigit() for ch in text):
        return False
    return any(keyword in text for keyword in _NUMERIC_KEYWORDS)


def _try_build_pack(
    chunks: list[dict],
    anchors: list[dict],
    mode: str,
    deck: list[dict],
    rng: random.Random,
) -> tuple[dict | None, dict | None]:
    for _ in range(_MAX_BUILD_ATTEMPTS):
        anchor = draw_anchor(deck, anchors, rng)
        pack = build_source_pack(anchor, chunks, mode, rng)
        if pack is not None:
            return anchor, pack
    return None, None


def _build_pack(
    category: str,
    chunks: list[dict],
    anchors: list[dict],
    numeric_pool: list[dict],
    decks: dict[str, list[dict]],
    rng: random.Random,
) -> tuple[dict, dict] | None:
    mode = CATEGORY_MODE[category]
    if category == "exact_numeric_citation":
        anchor, pack = _try_build_pack(chunks, numeric_pool, mode, decks["numeric"], rng)
    else:
        anchor, pack = _try_build_pack(chunks, anchors, mode, decks["general"], rng)
    return (anchor, pack) if pack is not None else None


def _is_refusal_category(category: str) -> bool:
    return category in REFUSAL_CATEGORIES


def _expected_behavior(category: str) -> str:
    return "refuse" if _is_refusal_category(category) else "answer"


def _effective_gold_ids(category: str, pack: dict) -> list[int]:
    if category == "premise_or_period_trap_unanswerable":
        return []
    return pack["gold_citation_ids"]


def _eval_violations(category: str, gold_ids: list[int], result: EvalGeneration) -> list[str]:
    violations = verify_grounded_response(
        result.reference_answer,
        gold_ids,
        is_refusal_task=_is_refusal_category(category),
        require_all_gold=(category in MULTI_SOURCE_CATEGORIES),
    )
    facts = result.expected_key_facts
    if not (isinstance(facts, list) and 1 <= len(facts) <= 4 and all(f.strip() for f in facts)):
        violations.append("expected_key_facts must be 1-4 non-empty strings")
    return violations


def _answer_prompt(category: str, gold: str, sources_text: str) -> str:
    if category in MULTI_SOURCE_CATEGORIES:
        q_instr = (
            "1. A specific, realistic question whose answer requires synthesizing "
            f"information from BOTH gold sources [{gold}]. {_NO_META_LEAK}"
        )
        a_instr = (
            '2. "reference_answer": a concise, grounded answer citing BOTH gold '
            f"sources [{gold}] inline as [g] or [g][g]."
        )
    elif category == "exact_numeric_citation":
        q_instr = (
            "1. A specific question asking for exact figures, percentages, basis "
            f"points, or dates explicitly stated in gold sources [{gold}]. {_NO_META_LEAK}"
        )
        a_instr = (
            '2. "reference_answer": the exact figures with inline citations to gold '
            f"sources [{gold}] as [g]."
        )
    else:
        q_instr = (
            f"1. A specific, realistic question answerable from gold sources [{gold}]. "
            f"{_NO_META_LEAK}"
        )
        a_instr = (
            '2. "reference_answer": a concise, grounded answer citing gold sources '
            f"[{gold}] inline as [g]."
        )
    return (
        "You are generating a frozen evaluation question for a retrieval-augmented "
        "question-answering system.\n\n"
        f"Below are {NUM_SOURCES} numbered sources. Gold sources [{gold}] contain the "
        "answer; the rest are distractors.\n\n"
        "Write:\n"
        f"{q_instr}\n"
        f"{a_instr}\n"
        '3. "expected_key_facts": a JSON array of 1-4 short, atomic, '
        "independently-verifiable facts extracted from the reference answer.\n\n"
        'Return strict JSON with keys "question", "reference_answer", '
        '"expected_key_facts".\n\n'
        f"Sources:\n{sources_text}"
    )


def _refusal_dropped_prompt(anchor: dict, sources_text: str) -> str:
    anchor_text = str(anchor.get("window_text", "")).strip()
    return (
        "You are generating a frozen evaluation question for a retrieval-augmented "
        "question-answering system.\n\n"
        "Below is a HIDDEN anchor passage (NOT shown to the model):\n"
        f"<anchor>\n{anchor_text}\n</anchor>\n\n"
        f"And below are {NUM_SOURCES} sources shown to the model; none contains the "
        "answer:\n\n"
        f"{sources_text}\n\n"
        "Write:\n"
        "1. A specific question targeting a concrete fact, figure, definition, or "
        "requirement present in the HIDDEN anchor that is COMPLETELY absent (not even "
        "partially mentioned or paraphrased) from ALL 5 shown sources. "
        f"{_NO_META_LEAK}\n"
        '2. "reference_answer": a refusal starting with '
        f'"{REFUSAL_PREFIX}" followed by a brief one-sentence explanation that refers '
        "ONLY to the missing topic named in the question, and does NOT leak, hint at, "
        "or repeat any examples, facts, or values from the HIDDEN anchor, with NO "
        "citations.\n"
        '3. "expected_key_facts": a JSON array of 1-4 short descriptions of the '
        "specific information that is missing.\n\n"
        'Return strict JSON with keys "question", "reference_answer", '
        '"expected_key_facts".'
    )


def _refusal_trap_prompt(sources_text: str, trap_idx: int = 0) -> str:
    archetype = _TRAP_ARCHETYPES[trap_idx % len(_TRAP_ARCHETYPES)]
    return (
        "You are generating a frozen evaluation question for a retrieval-augmented "
        "question-answering system.\n\n"
        f"Below are {NUM_SOURCES} numbered sources.\n\n"
        f"{sources_text}\n\n"
        "Write:\n"
        f"1. {archetype} Do NOT ask about dissenting votes or who voted against "
        f"(unanimity is stated in the document). {_NO_META_LEAK}\n"
        '2. "reference_answer": a refusal starting with '
        f'"{REFUSAL_PREFIX}" followed by a brief one-sentence explanation of what is '
        "missing or unsupported, with NO citations.\n"
        '3. "expected_key_facts": a JSON array of 1-4 short descriptions of the '
        "specific unsupported premise.\n\n"
        'Return strict JSON with keys "question", "reference_answer", '
        '"expected_key_facts".'
    )


def _build_meta_prompt(category: str, anchor: dict, pack: dict, trap_idx: int = 0) -> str:
    sources_text = format_sources(pack["sources"])
    if category == "premise_or_period_trap_unanswerable":
        return _refusal_trap_prompt(sources_text, trap_idx)
    if category in REFUSAL_CATEGORIES:
        return _refusal_dropped_prompt(anchor, sources_text)
    return _answer_prompt(category, _gold_str(pack["gold_citation_ids"]), sources_text)


def _build_record(
    example_id: str,
    benchmark: str,
    doc_id: str,
    category: str,
    pack: dict,
    gold_ids: list[int],
    result: EvalGeneration,
) -> dict:
    return {
        "example_id": example_id,
        "benchmark": benchmark,
        "doc_id": doc_id,
        "category": category,
        "expected_behavior": _expected_behavior(category),
        "anchor_chunk_ids": pack["anchor_chunk_ids"],
        "source_chunk_ids": pack["source_chunk_ids"],
        "gold_citation_ids": gold_ids,
        "question": result.question,
        "messages": [
            {"role": "system", "content": RAG_SYSTEM_PROMPT},
            {"role": "user", "content": format_rag_user_prompt(result.question, pack["sources"])},
        ],
        "reference_answer": result.reference_answer,
        "expected_key_facts": result.expected_key_facts,
    }


def _load_existing_ids(output_path: Path) -> set[str]:
    if not output_path.exists():
        return set()
    ids: set[str] = set()
    for line in output_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            ids.add(json.loads(line)["example_id"])
        except (json.JSONDecodeError, KeyError):
            continue
    return ids


def _assign_stress_categories(count: int, rng: random.Random) -> list[str]:
    base, remainder = divmod(count, len(STRESS_CATEGORIES))
    categories: list[str] = []
    for index, category in enumerate(STRESS_CATEGORIES):
        categories.extend([category] * (base + (1 if index < remainder else 0)))
    rng.shuffle(categories)
    return categories


def _assign_held_out_categories(count: int, rng: random.Random) -> list[str]:
    n_single = round(count * 0.50)
    n_multi = round(count * 0.25)
    n_refusal = count - n_single - n_multi
    categories = (
        ["single_source"] * n_single
        + ["multi_source"] * n_multi
        + ["hard_negative_refusal"] * n_refusal
    )
    rng.shuffle(categories)
    return categories


def _build_benchmark_tasks(
    benchmark: str,
    size: int,
    doc_id: str,
    chunks: list[dict],
    rng: random.Random,
) -> list[tuple]:
    anchors = [c for c in chunks if c["doc_id"] == doc_id and is_valid_anchor(c)]
    if benchmark == "stress_test":
        categories = _assign_stress_categories(size, rng)
    else:
        categories = _assign_held_out_categories(size, rng)

    numeric_pool = [a for a in anchors if _is_numeric_anchor(a)] or anchors
    decks = {"numeric": [], "general": []}

    tasks: list[tuple] = []
    counter = 0
    trap_counter = 0
    for category in categories:
        built = _build_pack(category, chunks, anchors, numeric_pool, decks, rng)
        if built is None:
            continue
        anchor, pack = built
        counter += 1
        if category == "premise_or_period_trap_unanswerable":
            trap_idx = trap_counter % len(_TRAP_ARCHETYPES)
            trap_counter += 1
        else:
            trap_idx = 0
        example_id = f"eval_{benchmark}_{counter:04d}"
        tasks.append((example_id, benchmark, doc_id, category, pack, anchor, trap_idx))
    return tasks


def _print_distribution(tasks: list[tuple], benchmark: str) -> None:
    print(f"\n=== {benchmark} distribution ===")
    counts: dict[str, int] = {}
    for _eid, _benchmark, _doc, category, _pack, _anchor, _trap in tasks:
        counts[category] = counts.get(category, 0) + 1
    parts = ", ".join(f"{k}={v}" for k, v in sorted(counts.items()))
    print(f"  total={len(tasks):4d}  {parts}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate the frozen evaluation benchmarks.")
    parser.add_argument("--stress-size", type=int, default=100)
    parser.add_argument("--held-out-size", type=int, default=80)
    parser.add_argument("--model", default="gemini-3.8-flash")
    parser.add_argument("--thinking-level", default="low")
    parser.add_argument("--rpm", type=float, default=None, help="Requests per minute limit.")
    parser.add_argument("--seed", type=int, default=2042)
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Cap examples per benchmark (smoke tests).",
    )
    parser.add_argument("--concurrency", type=int, default=6)
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--dry-run", action="store_true", help="Build packs + cost, no API calls.")
    parser.add_argument(
        "--only-stress",
        action="store_true",
        help="Regenerate only eval_stress_test.jsonl.",
    )
    args = parser.parse_args(argv)

    rng = random.Random(args.seed)

    benchmarks = [
        ("stress_test", "test_stress", "fomc_minutes_2026_06", args.stress_size),
    ]
    if not args.only_stress:
        benchmarks.append(
            ("held_out", "test_held_out", "attention_is_all_you_need", args.held_out_size)
        )

    all_tasks: dict[str, list[tuple]] = {}
    for benchmark, split, doc_id, size in benchmarks:
        if args.limit:
            size = min(size, args.limit)
        chunks = load_chunks_by_split(DATA_DIR, split)
        all_tasks[benchmark] = _build_benchmark_tasks(benchmark, size, doc_id, chunks, rng)

    total_tasks = sum(len(tasks) for tasks in all_tasks.values())
    for benchmark, tasks in all_tasks.items():
        _print_distribution(tasks, benchmark)
    print(f"\nTotal packs built: {total_tasks}")

    if args.dry_run:
        total_input = 0
        for tasks in all_tasks.values():
            for _eid, _benchmark, _doc, category, pack, anchor, trap_idx in tasks:
                total_input += estimate_tokens(_build_meta_prompt(category, anchor, pack, trap_idx))
        total_output = total_tasks * ESTIMATED_OUTPUT_TOKENS
        cost = estimate_cost(args.model, total_input, total_output)
        print(f"\nEstimated input tokens:  {total_input:,}")
        print(f"Estimated output tokens: {total_output:,}")
        print(f"Estimated cost ({args.model}): ${cost:.4f}")
        return 0

    gen = GeminiGenerator(model=args.model, thinking_level=args.thinking_level, rpm=args.rpm)
    gen.ensure_ready()

    for benchmark, tasks in all_tasks.items():
        output_path = DATA_DIR / f"eval_{benchmark}.jsonl"
        existing = _load_existing_ids(output_path) if args.resume else set()
        pending = [t for t in tasks if t[0] not in existing]
        print(
            f"\n[{benchmark}] generating {len(pending)} example(s) "
            f"({len(tasks) - len(pending)} skipped via resume)."
        )

        def _run(task: tuple) -> tuple[str, dict] | None:
            example_id, task_benchmark, doc_id, category, pack, anchor, trap_idx = task
            try:
                meta = _build_meta_prompt(category, anchor, pack, trap_idx)
                result = gen.generate(EvalGeneration, meta)
                gold_ids = _effective_gold_ids(category, pack)
                violations = _eval_violations(category, gold_ids, result)
                if violations:
                    feedback = (
                        "\n\nYour previous reference_answer was rejected:\n- "
                        + "\n- ".join(violations)
                        + "\n\nPlease regenerate a compliant JSON."
                    )
                    result = gen.generate(EvalGeneration, meta + feedback)
                    violations = _eval_violations(category, gold_ids, result)
                    if violations:
                        print(f"[skip] {example_id}: {violations}", file=sys.stderr)
                        return None
                return example_id, _build_record(
                    example_id, task_benchmark, doc_id, category, pack, gold_ids, result
                )
            except Exception as exc:
                print(f"[fail] {example_id}: {exc}", file=sys.stderr)
                return None

        mode = "w" if not args.resume else "a"
        with output_path.open(mode, encoding="utf-8") as handle:
            with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
                futures = [pool.submit(_run, task) for task in pending]
                for future in as_completed(futures):
                    outcome = future.result()
                    if outcome is None:
                        continue
                    _example_id, record = outcome
                    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                    handle.flush()

        print(
            f"[{benchmark}] done. cumulative tokens: "
            f"prompt={gen.prompt_token_count}, "
            f"candidates={gen.candidates_token_count}, "
            f"thoughts={gen.thoughts_token_count}, "
            f"cost=${gen.estimate_cost():.4f}"
        )

    return 0


if __name__ == "__main__":
    sys.exit(main())
