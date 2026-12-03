"""Generate ChatML SFT training/validation datasets from the chunk pools.

Builds 5-source retrieval packs (single/multi/refusal) from ``chunks_train.jsonl``
and ``chunks_val.jsonl`` ONLY, then uses Gemini structured output to write a
grounded question + answer per pack. Never reads the ``test_*`` splits.

Example:
    uv run --group data python scripts/generate_sft_data.py --dry-run
    uv run --group data python scripts/generate_sft_data.py --train-size 600 --val-size 120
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

TRAIN_DOCS = ("nist_ai_600_1", "nist_csf_2_0", "fed_mpr_2026_07")
VAL_DOCS = ("dpo_paper_2024",)

TASK_MIX = {
    "single_source": 0.55,
    "multi_source": 0.25,
    "hard_negative_refusal": 0.20,
}

ESTIMATED_OUTPUT_TOKENS = 100
_MAX_BUILD_ATTEMPTS = 24


class SFTGeneration(BaseModel):
    question: str
    answer: str


def _allocate(n_total: int, counts: dict[str, int]) -> dict[str, int]:
    """Distribute ``n_total`` examples across documents proportional to counts."""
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


def _assign_task_types(count: int, rng: random.Random) -> list[str]:
    n_single = round(count * TASK_MIX["single_source"])
    n_multi = round(count * TASK_MIX["multi_source"])
    n_refusal = count - n_single - n_multi
    types = (
        ["single_source"] * n_single
        + ["multi_source"] * n_multi
        + ["hard_negative_refusal"] * n_refusal
    )
    rng.shuffle(types)
    return types


def _try_build_pack(
    doc_id: str,
    task_type: str,
    chunks: list[dict],
    anchors: list[dict],
    deck: list[dict],
    rng: random.Random,
) -> tuple[dict | None, dict | None]:
    for _ in range(_MAX_BUILD_ATTEMPTS):
        anchor = draw_anchor(deck, anchors, rng)
        pack = build_source_pack(anchor, chunks, task_type, rng)
        if pack is not None:
            return anchor, pack
    return None, None


def _build_pack_with_fallback(
    doc_id: str,
    task_type: str,
    chunks: list[dict],
    anchors: list[dict],
    deck: list[dict],
    rng: random.Random,
) -> tuple[str, dict, dict] | None:
    anchor, pack = _try_build_pack(doc_id, task_type, chunks, anchors, deck, rng)
    if pack is not None:
        return task_type, anchor, pack
    if task_type != "single_source":
        anchor, pack = _try_build_pack(doc_id, "single_source", chunks, anchors, deck, rng)
        if pack is not None:
            return "single_source", anchor, pack
    return None


def _grounded_meta_prompt(
    gold_ids: list[int],
    sources_text: str,
    require_all: bool = False,
) -> str:
    gold = ", ".join(str(i) for i in gold_ids)
    if require_all:
        answer_instr = (
            "2. A concise, grounded answer that synthesizes information from ALL of the "
            f"gold sources [{gold}] and cites each of them at least once. Attach a "
            "combined [i][j] citation ONLY to claims supported by BOTH sources, and "
            "cite [i] or [j] separately for facts specific to a single source."
        )
    else:
        answer_instr = (
            "2. A concise, grounded answer that uses ONLY the gold sources, citing each "
            "factual claim inline with bracket citations such as [1] or [1][3]."
        )
    return (
        "You are generating a high-quality training example for a retrieval-augmented "
        "question-answering system.\n\n"
        f"Below are {NUM_SOURCES} numbered sources shown to the model. The GOLD "
        f"sources that contain the answer are [{gold}]. The remaining sources are "
        "distractors that do NOT contain the answer.\n\n"
        "Write:\n"
        "1. A specific, realistic question whose answer is fully contained in the gold "
        f"sources [{gold}] and is NOT answerable from the distractor sources alone.\n"
        f"{answer_instr}\n\n"
        'Return strict JSON with keys "question" and "answer".\n\n'
        f"Sources:\n{sources_text}"
    )


def _refusal_meta_prompt(anchor: dict, sources_text: str) -> str:
    anchor_text = str(anchor.get("window_text", "")).strip()
    return (
        "You are generating a training example for a retrieval-augmented "
        "question-answering system.\n\n"
        "Below is a HIDDEN anchor passage (NOT shown to the model):\n"
        f"<anchor>\n{anchor_text}\n</anchor>\n\n"
        f"And below are {NUM_SOURCES} sources that WILL be shown to the model; none of "
        "them contains the answer:\n\n"
        f"{sources_text}\n\n"
        "Write:\n"
        "1. A specific, realistic question targeting a concrete fact, figure, "
        "definition, or requirement present in the HIDDEN anchor that is COMPLETELY "
        "absent (not even partially mentioned or paraphrased) from ALL 5 shown "
        "sources.\n"
        "2. A compliant refusal answer that starts with "
        f'"{REFUSAL_PREFIX}" followed by a brief one-sentence explanation that refers '
        "ONLY to the missing topic named in the question. The explanation must NOT "
        "leak, hint at, or repeat any examples, facts, or values from the HIDDEN "
        "anchor. Do not fabricate any citations.\n\n"
        'Return strict JSON with keys "question" and "answer".'
    )


def _build_meta_prompt(task_type: str, anchor: dict, pack: dict) -> str:
    sources_text = format_sources(pack["sources"])
    if task_type == "hard_negative_refusal":
        return _refusal_meta_prompt(anchor, sources_text)
    return _grounded_meta_prompt(
        pack["gold_citation_ids"],
        sources_text,
        require_all=(task_type == "multi_source"),
    )


def _build_record(
    example_id: str,
    split: str,
    doc_id: str,
    task_type: str,
    pack: dict,
    result: SFTGeneration,
) -> dict:
    return {
        "example_id": example_id,
        "split": split,
        "doc_id": doc_id,
        "task_type": task_type,
        "anchor_chunk_ids": pack["anchor_chunk_ids"],
        "source_chunk_ids": pack["source_chunk_ids"],
        "gold_citation_ids": pack["gold_citation_ids"],
        "messages": [
            {"role": "system", "content": RAG_SYSTEM_PROMPT},
            {"role": "user", "content": format_rag_user_prompt(result.question, pack["sources"])},
            {"role": "assistant", "content": result.answer},
        ],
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
) -> list[tuple[str, str, str, str, dict, dict]]:
    by_doc: dict[str, list[dict]] = {}
    for chunk in chunks:
        by_doc.setdefault(chunk["doc_id"], []).append(chunk)
    anchors_by_doc = {
        doc_id: [c for c in by_doc.get(doc_id, []) if is_valid_anchor(c)] for doc_id in doc_ids
    }

    counts = {doc_id: len(anchors_by_doc[doc_id]) for doc_id in doc_ids}
    alloc = _allocate(size, counts)

    tasks: list[tuple[str, str, str, str, dict, dict]] = []
    counter = 0
    for doc_id in doc_ids:
        deck: list[dict] = []
        for task_type in _assign_task_types(alloc.get(doc_id, 0), rng):
            built = _build_pack_with_fallback(
                doc_id, task_type, chunks, anchors_by_doc[doc_id], deck, rng
            )
            if built is None:
                continue
            actual_type, anchor, pack = built
            counter += 1
            example_id = f"sft_{split}_{counter:04d}"
            tasks.append((example_id, split, doc_id, actual_type, pack, anchor))
    return tasks


def _print_distribution(tasks: list[tuple], split: str) -> None:
    print(f"\n=== {split} distribution ===")
    by_doc: dict[str, dict[str, int]] = {}
    for _eid, _split, doc_id, task_type, _pack, _anchor in tasks:
        by_doc.setdefault(doc_id, {}).setdefault(task_type, 0)
        by_doc[doc_id][task_type] += 1
    for doc_id, counts in sorted(by_doc.items()):
        total = sum(counts.values())
        parts = ", ".join(f"{k}={v}" for k, v in sorted(counts.items()))
        print(f"  {doc_id:24s} total={total:4d}  {parts}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate SFT RAG training/validation data.")
    parser.add_argument("--train-size", type=int, default=600)
    parser.add_argument("--val-size", type=int, default=120)
    parser.add_argument("--model", default="gemini-3.5-flash-lite")
    parser.add_argument("--thinking-level", default="low")
    parser.add_argument("--rpm", type=float, default=None, help="Requests per minute limit.")
    parser.add_argument("--seed", type=int, default=42)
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
            for _eid, _split, _doc, task_type, pack, anchor in tasks:
                total_input += estimate_tokens(_build_meta_prompt(task_type, anchor, pack))
        total_output = total_tasks * ESTIMATED_OUTPUT_TOKENS
        cost = estimate_cost(args.model, total_input, total_output)
        print(f"\nEstimated input tokens:  {total_input:,}")
        print(f"Estimated output tokens: {total_output:,}")
        print(f"Estimated cost ({args.model}): ${cost:.4f}")
        return 0

    gen = GeminiGenerator(model=args.model, thinking_level=args.thinking_level, rpm=args.rpm)
    gen.ensure_ready()

    for split, tasks in all_tasks.items():
        output_path = DATA_DIR / f"sft_{split}.jsonl"
        existing = _load_existing_ids(output_path) if args.resume else set()
        pending = [t for t in tasks if t[0] not in existing]
        print(
            f"\n[{split}] generating {len(pending)} example(s) "
            f"({len(tasks) - len(pending)} skipped via resume)."
        )

        def _run(task: tuple) -> tuple[str, dict] | None:
            example_id, task_split, doc_id, task_type, pack, anchor = task
            try:
                meta = _build_meta_prompt(task_type, anchor, pack)
                result = gen.generate(SFTGeneration, meta)
                violations = verify_grounded_response(
                    result.answer,
                    pack["gold_citation_ids"],
                    is_refusal_task=(task_type == "hard_negative_refusal"),
                    require_all_gold=(task_type == "multi_source"),
                )
                if violations:
                    feedback = (
                        "\n\nYour previous answer was rejected for these reasons:\n- "
                        + "\n- ".join(violations)
                        + "\n\nPlease regenerate a compliant answer."
                    )
                    result = gen.generate(SFTGeneration, meta + feedback)
                    violations = verify_grounded_response(
                        result.answer,
                        pack["gold_citation_ids"],
                        is_refusal_task=(task_type == "hard_negative_refusal"),
                        require_all_gold=(task_type == "multi_source"),
                    )
                    if violations:
                        print(f"[skip] {example_id}: {violations}", file=sys.stderr)
                        return None
                return example_id, _build_record(
                    example_id, task_split, doc_id, task_type, pack, result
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
