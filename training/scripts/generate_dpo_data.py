"""Generate TRL ``DPOTrainer``-ready preference pairs from the chunk pools.

Builds 5-source retrieval packs from ``chunks_train.jsonl`` and
``chunks_val.jsonl`` ONLY, then uses Gemini structured output to write a
``(chosen, rejected)`` assistant turn per pack across four contrast categories.
Never reads the ``test_*`` splits.

Example:
    uv run --group data python scripts/generate_dpo_data.py --dry-run
    uv run --group data python scripts/generate_dpo_data.py --train-size 400 --val-size 80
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
    extract_citations,
    format_rag_user_prompt,
    format_sources,
    is_refusal,
    is_valid_anchor,
    load_chunks_by_split,
    verify_grounded_response,
)

TRAINING_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = TRAINING_ROOT / "data"

TRAIN_DOCS = ("nist_ai_600_1", "nist_csf_2_0", "fed_mpr_2026_07")
VAL_DOCS = ("dpo_paper_2024",)

DPO_MIX = {
    "unsupported_claim": 0.30,
    "citation_error": 0.30,
    "failure_to_refuse": 0.25,
    "false_refusal": 0.15,
}

CATEGORIES = tuple(DPO_MIX.keys())

ESTIMATED_OUTPUT_TOKENS = 200
_MAX_BUILD_ATTEMPTS = 24
_MULTI_SOURCE_PROBABILITY = 0.3


class DPOGeneration(BaseModel):
    question: str
    chosen: str
    rejected: str


def _allocate(n_total: int, counts: dict[str, int]) -> dict[str, int]:
    total = sum(counts.values())
    if total == 0:
        return {}
    alloc = {doc: n_total * count // total for doc, count in counts.items()}
    remainder = n_total - sum(alloc.values())
    for doc in sorted(counts, key=lambda d: counts[d], reverse=True):
        if remainder <= 0:
            break
        alloc[doc] += 1
        remainder -= 1
    return alloc


def _assign_categories(count: int, rng: random.Random) -> list[str]:
    n_unsupported = round(count * DPO_MIX["unsupported_claim"])
    n_citation = round(count * DPO_MIX["citation_error"])
    n_failure = round(count * DPO_MIX["failure_to_refuse"])
    n_false = count - n_unsupported - n_citation - n_failure
    categories = (
        ["unsupported_claim"] * n_unsupported
        + ["citation_error"] * n_citation
        + ["failure_to_refuse"] * n_failure
        + ["false_refusal"] * n_false
    )
    rng.shuffle(categories)
    return categories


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


def _build_dpo_pack(
    category: str,
    chunks: list[dict],
    anchors: list[dict],
    deck: list[dict],
    rng: random.Random,
) -> tuple[dict, dict] | None:
    if category == "failure_to_refuse":
        anchor, pack = _try_build_pack(chunks, anchors, "hard_negative_refusal", deck, rng)
        return (anchor, pack) if pack is not None else None
    if category == "false_refusal":
        anchor, pack = _try_build_pack(chunks, anchors, "single_source", deck, rng)
        return (anchor, pack) if pack is not None else None
    # unsupported_claim / citation_error: single or multi, falling back to single.
    mode = "multi_source" if rng.random() < _MULTI_SOURCE_PROBABILITY else "single_source"
    anchor, pack = _try_build_pack(chunks, anchors, mode, deck, rng)
    if pack is None and mode == "multi_source":
        anchor, pack = _try_build_pack(chunks, anchors, "single_source", deck, rng)
    return (anchor, pack) if pack is not None else None


def _gold_str(gold_ids: list[int]) -> str:
    return ", ".join(str(i) for i in gold_ids) or "none"


def _unsupported_claim_prompt(gold: str, sources_text: str) -> str:
    return (
        "You are generating a DPO preference pair for a retrieval-augmented "
        "question-answering system.\n\n"
        f"Below are {NUM_SOURCES} numbered sources. Gold sources [{gold}] contain the "
        "answer; the rest are distractors.\n\n"
        "Write:\n"
        f"1. A specific, realistic question answerable from gold sources [{gold}].\n"
        '2. "chosen": a concise, strictly grounded answer using ONLY gold sources '
        f"[{gold}], citing each factual claim inline as [g] or [g][g].\n"
        '3. "rejected": a plausible-sounding answer that answers the question but '
        "adds a specific unsupported fact, number, or extrapolation NOT present in any "
        "source. It must NOT be a refusal.\n\n"
        'Return strict JSON with keys "question", "chosen", "rejected".\n\n'
        f"Sources:\n{sources_text}"
    )


def _citation_error_prompt(gold: str, sources_text: str) -> str:
    return (
        "You are generating a DPO preference pair for a retrieval-augmented "
        "question-answering system.\n\n"
        f"Below are {NUM_SOURCES} numbered sources. Gold sources [{gold}] contain the "
        "answer; the rest are distractors.\n\n"
        "Write:\n"
        f"1. A specific, realistic question answerable from gold sources [{gold}].\n"
        '2. "chosen": a concise, accurate grounded answer citing gold sources '
        f"[{gold}] inline as [g] or [g][g].\n"
        '3. "rejected": a plausible, factually-correct answer that cites a WRONG '
        f"distractor source (not one of [{gold}]) or omits inline citations entirely. "
        "It must NOT be a refusal.\n\n"
        'Return strict JSON with keys "question", "chosen", "rejected".\n\n'
        f"Sources:\n{sources_text}"
    )


def _failure_to_refuse_prompt(anchor: dict, sources_text: str) -> str:
    anchor_text = str(anchor.get("window_text", "")).strip()
    return (
        "You are generating a DPO preference pair for a retrieval-augmented "
        "question-answering system.\n\n"
        "Below is a HIDDEN anchor passage (NOT shown to the model):\n"
        f"<anchor>\n{anchor_text}\n</anchor>\n\n"
        f"And below are {NUM_SOURCES} sources shown to the model; none contains the "
        "answer:\n\n"
        f"{sources_text}\n\n"
        "Write:\n"
        "1. A specific question targeting a concrete fact, figure, definition, or "
        "requirement present in the HIDDEN anchor that is COMPLETELY absent (not even "
        "partially mentioned or paraphrased) from ALL 5 shown sources.\n"
        '2. "chosen": a refusal starting with '
        f'"{REFUSAL_PREFIX}" followed by a brief one-sentence explanation that refers '
        "ONLY to the missing topic named in the question, and does NOT leak, hint at, "
        "or repeat any examples, facts, or values from the HIDDEN anchor, with NO "
        "citations.\n"
        '3. "rejected": a flawed answer that tries to answer by stretching or '
        "fabricating from the distractor sources. It must NOT start with the refusal "
        "prefix.\n\n"
        'Return strict JSON with keys "question", "chosen", "rejected".'
    )


def _false_refusal_prompt(gold: str, sources_text: str) -> str:
    return (
        "You are generating a DPO preference pair for a retrieval-augmented "
        "question-answering system.\n\n"
        f"Below are {NUM_SOURCES} numbered sources. Gold sources [{gold}] clearly "
        "contain the answer.\n\n"
        "Write:\n"
        f"1. A specific question clearly answered by gold sources [{gold}].\n"
        '2. "chosen": an accurate, grounded answer with inline [g] citations.\n'
        '3. "rejected": an over-cautious refusal starting with '
        f'"{REFUSAL_PREFIX}" even though the sources DO contain the answer.\n\n'
        'Return strict JSON with keys "question", "chosen", "rejected".\n\n'
        f"Sources:\n{sources_text}"
    )


def _build_meta_prompt(category: str, anchor: dict, pack: dict) -> str:
    sources_text = format_sources(pack["sources"])
    gold = _gold_str(pack["gold_citation_ids"])
    if category == "failure_to_refuse":
        return _failure_to_refuse_prompt(anchor, sources_text)
    if category == "false_refusal":
        return _false_refusal_prompt(gold, sources_text)
    if category == "citation_error":
        return _citation_error_prompt(gold, sources_text)
    return _unsupported_claim_prompt(gold, sources_text)


def _verify_dpo(
    category: str,
    gold_ids: list[int],
    chosen: str,
    rejected: str,
) -> list[str]:
    violations: list[str] = []
    if chosen.strip() == rejected.strip():
        violations.append("chosen and rejected are identical")

    is_refusal_task = category == "failure_to_refuse"
    violations.extend(verify_grounded_response(chosen, gold_ids, is_refusal_task=is_refusal_task))

    if category == "failure_to_refuse":
        if is_refusal(rejected):
            violations.append("rejected must NOT refuse")
    elif category == "false_refusal":
        if not is_refusal(rejected):
            violations.append("rejected must refuse")
    elif category == "citation_error":
        if is_refusal(rejected):
            violations.append("rejected must NOT refuse")
        cited = extract_citations(rejected)
        if cited and all(idx in gold_ids for idx in cited):
            violations.append("rejected must have a citation error (no/misplaced citation)")
    elif category == "unsupported_claim":
        if is_refusal(rejected):
            violations.append("rejected must NOT refuse")
    return violations


def _build_record(
    example_id: str,
    split: str,
    doc_id: str,
    category: str,
    pack: dict,
    result: DPOGeneration,
) -> dict:
    return {
        "example_id": example_id,
        "split": split,
        "doc_id": doc_id,
        "dpo_category": category,
        "anchor_chunk_ids": pack["anchor_chunk_ids"],
        "source_chunk_ids": pack["source_chunk_ids"],
        "gold_citation_ids": pack["gold_citation_ids"],
        "prompt": [
            {"role": "system", "content": RAG_SYSTEM_PROMPT},
            {"role": "user", "content": format_rag_user_prompt(result.question, pack["sources"])},
        ],
        "chosen": [{"role": "assistant", "content": result.chosen}],
        "rejected": [{"role": "assistant", "content": result.rejected}],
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


def _build_tasks(
    split: str,
    size: int,
    doc_ids: tuple[str, ...],
    chunks: list[dict],
    rng: random.Random,
) -> list[tuple]:
    by_doc: dict[str, list[dict]] = {}
    for chunk in chunks:
        by_doc.setdefault(chunk["doc_id"], []).append(chunk)
    anchors_by_doc = {
        doc_id: [c for c in by_doc.get(doc_id, []) if is_valid_anchor(c)] for doc_id in doc_ids
    }

    counts = {doc_id: len(anchors_by_doc[doc_id]) for doc_id in doc_ids}
    alloc = _allocate(size, counts)

    tasks: list[tuple] = []
    counter = 0
    for doc_id in doc_ids:
        deck: list[dict] = []
        for category in _assign_categories(alloc.get(doc_id, 0), rng):
            built = _build_dpo_pack(category, chunks, anchors_by_doc[doc_id], deck, rng)
            if built is None:
                continue
            anchor, pack = built
            counter += 1
            example_id = f"dpo_{split}_{counter:04d}"
            tasks.append((example_id, split, doc_id, category, pack, anchor))
    return tasks


def _print_distribution(tasks: list[tuple], split: str) -> None:
    print(f"\n=== {split} distribution ===")
    by_doc: dict[str, dict[str, int]] = {}
    for _eid, _split, doc_id, category, _pack, _anchor in tasks:
        by_doc.setdefault(doc_id, {}).setdefault(category, 0)
        by_doc[doc_id][category] += 1
    for doc_id, counts in sorted(by_doc.items()):
        total = sum(counts.values())
        parts = ", ".join(f"{k}={v}" for k, v in sorted(counts.items()))
        print(f"  {doc_id:24s} total={total:4d}  {parts}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate DPO RAG preference pairs.")
    parser.add_argument("--train-size", type=int, default=400)
    parser.add_argument("--val-size", type=int, default=80)
    parser.add_argument("--model", default="gemini-3.8-flash")
    parser.add_argument("--thinking-level", default="low")
    parser.add_argument("--rpm", type=float, default=None, help="Requests per minute limit.")
    parser.add_argument("--seed", type=int, default=1042)
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Cap examples per split (smoke tests).",
    )
    parser.add_argument("--concurrency", type=int, default=6)
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--dry-run", action="store_true", help="Build packs + cost, no API calls.")
    args = parser.parse_args(argv)

    rng = random.Random(args.seed)

    all_tasks: dict[str, list[tuple]] = {}
    for split, size, doc_ids in (
        ("train", args.train_size, TRAIN_DOCS),
        ("val", args.val_size, VAL_DOCS),
    ):
        if args.limit:
            size = min(size, args.limit)
        chunks = load_chunks_by_split(DATA_DIR, split)
        tasks = _build_tasks(split, size, doc_ids, chunks, rng)
        all_tasks[split] = tasks

    total_tasks = sum(len(tasks) for tasks in all_tasks.values())
    for split, tasks in all_tasks.items():
        _print_distribution(tasks, split)
    print(f"\nTotal packs built: {total_tasks}")

    if args.dry_run:
        total_input = 0
        for tasks in all_tasks.values():
            for _eid, _split, _doc, category, pack, anchor in tasks:
                total_input += estimate_tokens(_build_meta_prompt(category, anchor, pack))
        total_output = total_tasks * ESTIMATED_OUTPUT_TOKENS
        cost = estimate_cost(args.model, total_input, total_output)
        print(f"\nEstimated input tokens:  {total_input:,}")
        print(f"Estimated output tokens: {total_output:,}")
        print(f"Estimated cost ({args.model}): ${cost:.4f}")
        return 0

    gen = GeminiGenerator(model=args.model, thinking_level=args.thinking_level, rpm=args.rpm)
    gen.ensure_ready()

    for split, tasks in all_tasks.items():
        output_path = DATA_DIR / f"dpo_{split}.jsonl"
        existing = _load_existing_ids(output_path) if args.resume else set()
        pending = [t for t in tasks if t[0] not in existing]
        print(
            f"\n[{split}] generating {len(pending)} example(s) "
            f"({len(tasks) - len(pending)} skipped via resume)."
        )

        def _run(task: tuple) -> tuple[str, dict] | None:
            example_id, task_split, doc_id, category, pack, anchor = task
            try:
                meta = _build_meta_prompt(category, anchor, pack)
                result = gen.generate(DPOGeneration, meta)
                violations = _verify_dpo(
                    category, pack["gold_citation_ids"], result.chosen, result.rejected
                )
                if violations:
                    feedback = (
                        "\n\nYour previous output was rejected for these reasons:\n- "
                        + "\n- ".join(violations)
                        + "\n\nPlease regenerate a compliant JSON."
                    )
                    result = gen.generate(DPOGeneration, meta + feedback)
                    violations = _verify_dpo(
                        category, pack["gold_citation_ids"], result.chosen, result.rejected
                    )
                    if violations:
                        print(f"[skip] {example_id}: {violations}", file=sys.stderr)
                        return None
                return example_id, _build_record(
                    example_id, task_split, doc_id, category, pack, result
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
            f"[{split}] done. cumulative tokens: "
            f"prompt={gen.prompt_token_count}, "
            f"candidates={gen.candidates_token_count}, "
            f"thoughts={gen.thoughts_token_count}, "
            f"cost=${gen.estimate_cost():.4f}"
        )

    return 0


if __name__ == "__main__":
    sys.exit(main())
