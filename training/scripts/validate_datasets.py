"""Zero-cost deterministic quality and leakage gate for the generated datasets.

Inspects whichever of the six dataset JSONL files exist in ``training/data/``
(``sft_{train,val}.jsonl``, ``dpo_{train,val}.jsonl``, ``eval_stress_test.jsonl``,
``eval_held_out.jsonl``). Runs hard checks (leakage, schema, citation/refusal
validity, DPO contrast) that exit non-zero on failure, and reports soft
diagnostics (duplicate questions, counts, token length stats). Writes
``validation_report.json``.

Example:
    uv run --group data python scripts/validate_datasets.py --no-tokenizer
"""

import argparse
import json
import re
import statistics
import sys
from datetime import UTC, datetime
from pathlib import Path

from rag_prompt_format import (
    NUM_SOURCES,
    detect_meta_leakage,
    extract_citations,
    is_refusal,
    verify_grounded_response,
)

TRAINING_ROOT = Path(__file__).resolve().parents[1]

FILE_SPLITS = {
    "sft_train.jsonl": "train",
    "sft_val.jsonl": "val",
    "dpo_train.jsonl": "train",
    "dpo_val.jsonl": "val",
    "eval_stress_test.jsonl": "test_stress",
    "eval_held_out.jsonl": "test_held_out",
}

SFT_TASK_TYPES = {"single_source", "multi_source", "hard_negative_refusal"}
DPO_CATEGORIES = {"unsupported_claim", "citation_error", "failure_to_refuse", "false_refusal"}
MULTI_SOURCE_CATEGORIES = {"multi_source", "multi_source_synthesis"}

CAP_SFT_FULL = 2048
CAP_DPO_PROMPT = 1900
CAP_DPO_FULL = 2048
CAP_EVAL_PROMPT = 1900

_WS_RE = re.compile(r"\s+")


def _file_kind(filename: str) -> str:
    if filename.startswith("sft_"):
        return "sft"
    if filename.startswith("dpo_"):
        return "dpo"
    return "eval"


def _load_jsonl(path: Path) -> tuple[list[dict], list[str]]:
    records: list[dict] = []
    parse_errors: list[str] = []
    for index, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
        line = line.strip()
        if not line:
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError as exc:
            message = f"{path.name}:{index}: malformed JSON: {exc}"
            parse_errors.append(message)
            print(f"[error] {message}", file=sys.stderr)
    return records, parse_errors


def _load_tokenizer(model_name: str, no_tokenizer: bool):
    if no_tokenizer:
        return None
    try:
        from transformers import AutoTokenizer

        return AutoTokenizer.from_pretrained(model_name)
    except Exception as exc:
        print(f"[warn] tokenizer unavailable ({exc}); using word*1.35 fallback", file=sys.stderr)
        return None


def _tokenize(tok, messages: list[dict], add_generation_prompt: bool = False) -> int:
    if tok is not None:
        try:
            try:
                text = tok.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=add_generation_prompt,
                    enable_thinking=False,
                )
            except TypeError:
                text = tok.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=add_generation_prompt,
                )
            return len(tok.encode(text, add_special_tokens=False))
        except Exception:
            pass
    words = sum(len(str(message.get("content", "")).split()) for message in messages)
    return int(words * 1.35)


# --- Schema checks -------------------------------------------------------------


def _check_sft_schema(record: dict) -> list[str]:
    errors: list[str] = []
    for key in ("example_id", "split", "doc_id", "task_type"):
        if not isinstance(record.get(key), str) or not record.get(key).strip():
            errors.append(f"missing/empty {key}")
    if record.get("task_type") not in SFT_TASK_TYPES:
        errors.append(f"invalid task_type {record.get('task_type')!r}")
    if not isinstance(record.get("anchor_chunk_ids"), list) or not record["anchor_chunk_ids"]:
        errors.append("missing/empty anchor_chunk_ids")
    if len(record.get("source_chunk_ids", [])) != NUM_SOURCES:
        errors.append("source_chunk_ids must have 5 entries")
    if not isinstance(record.get("gold_citation_ids"), list):
        errors.append("gold_citation_ids must be a list")
    messages = record.get("messages")
    if not isinstance(messages, list) or len(messages) != 3:
        errors.append("messages must have 3 turns")
    else:
        if [m.get("role") for m in messages] != ["system", "user", "assistant"]:
            errors.append("unexpected message roles")
        for message in messages:
            if not isinstance(message.get("content"), str) or not message["content"].strip():
                errors.append(f"empty {message.get('role')} content")
    return errors


def _check_dpo_schema(record: dict) -> list[str]:
    errors: list[str] = []
    for key in ("example_id", "split", "doc_id", "dpo_category"):
        if not isinstance(record.get(key), str) or not record.get(key).strip():
            errors.append(f"missing/empty {key}")
    if record.get("dpo_category") not in DPO_CATEGORIES:
        errors.append(f"invalid dpo_category {record.get('dpo_category')!r}")
    if not isinstance(record.get("anchor_chunk_ids"), list) or not record["anchor_chunk_ids"]:
        errors.append("missing/empty anchor_chunk_ids")
    if len(record.get("source_chunk_ids", [])) != NUM_SOURCES:
        errors.append("source_chunk_ids must have 5 entries")
    if not isinstance(record.get("gold_citation_ids"), list):
        errors.append("gold_citation_ids must be a list")
    prompt = record.get("prompt")
    if not isinstance(prompt, list) or len(prompt) != 2:
        errors.append("prompt must have 2 turns")
    else:
        if [m.get("role") for m in prompt] != ["system", "user"]:
            errors.append("prompt must be [system, user]")
        for message in prompt:
            if not isinstance(message.get("content"), str) or not message["content"].strip():
                errors.append(f"empty prompt {message.get('role')} content")
    for key in ("chosen", "rejected"):
        turns = record.get(key)
        if not isinstance(turns, list) or len(turns) != 1 or turns[0].get("role") != "assistant":
            errors.append(f"{key} must be a single assistant turn")
        elif not isinstance(turns[0].get("content"), str) or not turns[0]["content"].strip():
            errors.append(f"empty {key} content")
    return errors


def _check_eval_schema(record: dict) -> list[str]:
    errors: list[str] = []
    for key in (
        "example_id",
        "benchmark",
        "doc_id",
        "category",
        "expected_behavior",
        "question",
        "reference_answer",
    ):
        if not isinstance(record.get(key), str) or not record.get(key).strip():
            errors.append(f"missing/empty {key}")
    if record.get("benchmark") not in {"stress_test", "held_out"}:
        errors.append(f"invalid benchmark {record.get('benchmark')!r}")
    if record.get("expected_behavior") not in {"answer", "refuse"}:
        errors.append(f"invalid expected_behavior {record.get('expected_behavior')!r}")
    if not isinstance(record.get("anchor_chunk_ids"), list) or not record["anchor_chunk_ids"]:
        errors.append("missing/empty anchor_chunk_ids")
    if len(record.get("source_chunk_ids", [])) != NUM_SOURCES:
        errors.append("source_chunk_ids must have 5 entries")
    if not isinstance(record.get("gold_citation_ids"), list):
        errors.append("gold_citation_ids must be a list")
    facts = record.get("expected_key_facts")
    if not isinstance(facts, list) or not 1 <= len(facts) <= 4:
        errors.append("expected_key_facts must have 1-4 entries")
    messages = record.get("messages")
    if not isinstance(messages, list) or len(messages) != 2:
        errors.append("messages must have 2 turns")
    else:
        if [m.get("role") for m in messages] != ["system", "user"]:
            errors.append("messages must be [system, user]")
        for message in messages:
            if not isinstance(message.get("content"), str) or not message["content"].strip():
                errors.append(f"empty {message.get('role')} content")
    return errors


def _check_schema(kind: str, record: dict) -> list[str]:
    if kind == "sft":
        return _check_sft_schema(record)
    if kind == "dpo":
        return _check_dpo_schema(record)
    return _check_eval_schema(record)


# --- Citation / refusal validity ----------------------------------------------


def _check_citations(kind: str, record: dict) -> list[str]:
    if kind == "sft":
        answer = record["messages"][2]["content"]
        return verify_grounded_response(
            answer,
            record["gold_citation_ids"],
            is_refusal_task=(record["task_type"] == "hard_negative_refusal"),
            require_all_gold=(record["task_type"] == "multi_source"),
        )
    if kind == "dpo":
        chosen = record["chosen"][0]["content"]
        return verify_grounded_response(
            chosen,
            record["gold_citation_ids"],
            is_refusal_task=(record["dpo_category"] == "failure_to_refuse"),
        )
    return verify_grounded_response(
        record["reference_answer"],
        record["gold_citation_ids"],
        is_refusal_task=(record["expected_behavior"] == "refuse"),
        require_all_gold=(record["category"] in MULTI_SOURCE_CATEGORIES),
    )


def _check_dpo_contrast(record: dict) -> list[str]:
    errors: list[str] = []
    chosen = record["chosen"][0]["content"]
    rejected = record["rejected"][0]["content"]
    category = record["dpo_category"]
    gold_ids = record["gold_citation_ids"]

    if chosen.strip() == rejected.strip():
        errors.append("chosen and rejected are identical")

    if category == "failure_to_refuse":
        if is_refusal(rejected):
            errors.append("rejected must NOT refuse")
    elif category == "false_refusal":
        if not is_refusal(rejected):
            errors.append("rejected must refuse")
    elif category == "citation_error":
        if is_refusal(rejected):
            errors.append("rejected must NOT refuse")
        cited = extract_citations(rejected)
        if cited and all(idx in gold_ids for idx in cited):
            errors.append("rejected must have a citation error")
    elif category == "unsupported_claim":
        if is_refusal(rejected):
            errors.append("rejected must NOT refuse")
    return errors


# --- Soft diagnostics ----------------------------------------------------------


def _extract_question(kind: str, record: dict) -> str:
    if kind == "eval":
        return str(record.get("question", ""))
    user = record["messages"][1]["content"] if kind == "sft" else record["prompt"][1]["content"]
    marker = "Question: "
    index = user.rfind(marker)
    return user[index + len(marker) :].strip() if index != -1 else user.strip()


def _normalize_question(question: str) -> str:
    return _WS_RE.sub(" ", question.strip().lower())


def _p95(values: list[int]) -> int:
    if not values:
        return 0
    ordered = sorted(values)
    return ordered[int((len(ordered) - 1) * 0.95)]


def _summarize(values: list[int]) -> dict:
    if not values:
        return {"count": 0, "median": 0, "p95": 0, "max": 0}
    return {
        "count": len(values),
        "median": int(statistics.median(values)),
        "p95": _p95(values),
        "max": max(values),
    }


def _category_counts(kind: str, records: list[dict]) -> dict[str, int]:
    counts: dict[str, int] = {}
    key = {"sft": "task_type", "dpo": "dpo_category", "eval": "category"}[kind]
    for record in records:
        value = record.get(key, "?")
        counts[value] = counts.get(value, 0) + 1
    return counts


def _find_duplicates(records: dict[str, list[dict]]) -> list[dict]:
    seen: dict[str, list[dict]] = {}
    for filename, recs in records.items():
        kind = _file_kind(filename)
        for record in recs:
            question = _normalize_question(_extract_question(kind, record))
            if not question:
                continue
            seen.setdefault(question, []).append(
                {"file": filename, "example_id": record.get("example_id")}
            )
    return [
        {"question": question, "occurrences": locs}
        for question, locs in seen.items()
        if len(locs) > 1
    ]


def _find_meta_leakage(records: dict[str, list[dict]]) -> list[dict]:
    findings: list[dict] = []
    for filename, recs in records.items():
        kind = _file_kind(filename)
        for record in recs:
            question = _extract_question(kind, record)
            patterns = detect_meta_leakage(question)
            if patterns:
                findings.append(
                    {
                        "file": filename,
                        "example_id": record.get("example_id"),
                        "question": question,
                        "patterns": patterns,
                    }
                )
    return findings


def _file_token_stats(kind: str, records: list[dict], tok) -> dict:
    if kind == "sft":
        full = [_tokenize(tok, r["messages"]) for r in records]
        return {
            "full": _summarize(full),
            "full_over_cap": sum(1 for v in full if v > CAP_SFT_FULL),
        }
    if kind == "dpo":
        prompt = [_tokenize(tok, r["prompt"], add_generation_prompt=True) for r in records]
        full = [
            max(
                _tokenize(tok, r["prompt"] + r["chosen"]),
                _tokenize(tok, r["prompt"] + r["rejected"]),
            )
            for r in records
        ]
        return {
            "prompt": _summarize(prompt),
            "prompt_over_cap": sum(1 for v in prompt if v > CAP_DPO_PROMPT),
            "full": _summarize(full),
            "full_over_cap": sum(1 for v in full if v > CAP_DPO_FULL),
        }
    prompt = [_tokenize(tok, r["messages"], add_generation_prompt=True) for r in records]
    return {
        "prompt": _summarize(prompt),
        "prompt_over_cap": sum(1 for v in prompt if v > CAP_EVAL_PROMPT),
    }


def _build_report(
    records: dict[str, list[dict]],
    good_records: dict[str, list[dict]],
    tok,
    errors: list[str],
    doc_to_split: dict[str, str],
    overlap_ok: bool,
) -> dict:
    files: dict[str, dict] = {}
    for filename, recs in records.items():
        kind = _file_kind(filename)
        files[filename] = {
            "split": FILE_SPLITS[filename],
            "kind": kind,
            "count": len(recs),
            "doc_ids": sorted({r.get("doc_id") for r in recs if r.get("doc_id")}),
            "categories": _category_counts(kind, recs),
            "token_stats": _file_token_stats(kind, good_records.get(filename, []), tok),
        }

    return {
        "generated": datetime.now(UTC).isoformat(),
        "hard_checks_passed": not errors,
        "error_count": len(errors),
        "errors": errors,
        "tokenizer": None if tok is None else "chat-template",
        "files": files,
        "zero_doc_id_overlap": overlap_ok,
        "doc_to_split": doc_to_split,
        "duplicate_questions": _find_duplicates(good_records),
        "meta_leakage_questions": _find_meta_leakage(good_records),
    }


def _print_summary(report: dict) -> None:
    print("\n=== Dataset Validation Summary ===")
    print(f"Hard checks: {'PASSED' if report['hard_checks_passed'] else 'FAILED'}")
    print(f"Tokenizer:   {report['tokenizer'] or 'word*1.35 fallback'}\n")

    print(f"{'file':24s} {'kind':4s} {'cnt':>6s} {'docs':>4s} {'med':>6s} {'p95':>6s} {'max':>6s}")
    for filename, info in report["files"].items():
        stats = info["token_stats"]
        full = stats.get("full") or stats.get("prompt")
        print(
            f"{filename:24s} {info['kind']:4s} {info['count']:6d} {len(info['doc_ids']):4d} "
            f"{full['median']:7d} {full['p95']:7d} {full['max']:7d}"
        )

    for filename, info in report["files"].items():
        over = info["token_stats"].get("full_over_cap", 0) + info["token_stats"].get(
            "prompt_over_cap", 0
        )
        if over:
            print(f"  [warn] {filename}: {over} record(s) exceed token caps")

    dupes = report["duplicate_questions"]
    if dupes:
        print(f"\n[warn] {len(dupes)} duplicate normalized question(s):")
        for dupe in dupes[:10]:
            files = ", ".join(f"{o['file']}:{o['example_id']}" for o in dupe["occurrences"])
            print(f"  - {dupe['question'][:60]!r} -> {files}")

    leaks = report["meta_leakage_questions"]
    if leaks:
        print(f"\n[warn] {len(leaks)} question(s) with meta-leakage patterns:")
        for leak in leaks[:10]:
            print(f"  - {leak['file']}:{leak['example_id']} ({', '.join(leak['patterns'])})")

    if not report["hard_checks_passed"]:
        print(f"\n{report['error_count']} hard-check error(s):")
        for error in report["errors"][:50]:
            print(f"  - {error}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate the generated RAG datasets.")
    parser.add_argument(
        "--data-dir",
        default="data",
        help="Directory holding the dataset JSONL files.",
    )
    parser.add_argument("--tokenizer-model", default="Qwen/Qwen3-8B")
    parser.add_argument("--no-tokenizer", action="store_true", help="Use word*1.35 token fallback.")
    args = parser.parse_args(argv)

    data_dir = Path(args.data_dir).resolve()
    present = [f for f in FILE_SPLITS if (data_dir / f).exists()]
    if not present:
        print(f"No dataset files found in {data_dir}", file=sys.stderr)
        return 1

    tok = _load_tokenizer(args.tokenizer_model, args.no_tokenizer)

    errors: list[str] = []
    records: dict[str, list[dict]] = {}
    for filename in present:
        recs, parse_errors = _load_jsonl(data_dir / filename)
        records[filename] = recs
        errors.extend(parse_errors)
        if not recs:
            errors.append(f"{filename}: file is empty (0 records)")

    # 1. Zero doc_id overlap across splits.
    doc_to_split: dict[str, str] = {}
    overlap = False
    for filename, recs in records.items():
        split = FILE_SPLITS[filename]
        for record in recs:
            doc_id = record.get("doc_id")
            if not doc_id:
                continue
            if doc_id in doc_to_split and doc_to_split[doc_id] != split:
                overlap = True
                errors.append(
                    f"doc_id {doc_id!r} appears in both {doc_to_split[doc_id]} and {split}"
                )
            doc_to_split[doc_id] = split

    # 2. Schema completeness (collect schema-valid rows for the later checks).
    good_rows: dict[str, list[tuple[int, dict]]] = {}
    for filename, recs in records.items():
        kind = _file_kind(filename)
        for index, record in enumerate(recs):
            schema_errors = _check_schema(kind, record)
            if schema_errors:
                for error in schema_errors:
                    errors.append(f"{filename}:{index}: {error}")
            else:
                good_rows.setdefault(filename, []).append((index, record))

    # 3. Citation / refusal validity (schema-valid rows only).
    for filename, rows in good_rows.items():
        kind = _file_kind(filename)
        for index, record in rows:
            for error in _check_citations(kind, record):
                errors.append(f"{filename}:{index}: citation violation: {error}")

    # 4. DPO contrast invariants (schema-valid rows only).
    for filename in ("dpo_train.jsonl", "dpo_val.jsonl"):
        for index, record in good_rows.get(filename, []):
            for error in _check_dpo_contrast(record):
                errors.append(f"{filename}:{index}: {error}")

    good_records = {filename: [r for _, r in rows] for filename, rows in good_rows.items()}
    report = _build_report(records, good_records, tok, errors, doc_to_split, not overlap)
    (data_dir / "validation_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    _print_summary(report)

    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
