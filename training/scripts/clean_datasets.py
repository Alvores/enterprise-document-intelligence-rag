"""Idempotent, zero-cost cleanup of the generated Phase 8B dataset JSONL files.

Normalizes comma-grouped citations (``[1, 3]`` -> ``[1][3]``) in assistant/chosen/
reference answers, drops oversize (>2048-token) and meta-leaking ``sft_*``/``dpo_*``
records, and prints a before/after count per file. Never calls the Gemini API.

Example:
    uv run --group data python scripts/clean_datasets.py --no-tokenizer
"""

import argparse
import json
import re
import sys
from pathlib import Path

from rag_prompt_format import NUM_SOURCES, detect_meta_leakage
from validate_datasets import (
    FILE_SPLITS,
    _extract_question,
    _file_kind,
    _load_jsonl,
    _load_tokenizer,
    _tokenize,
)

TRAINING_ROOT = Path(__file__).resolve().parents[1]

CAP_FULL_TOKENS = 2048

_CITATION_LIST_RE = re.compile(r"\[\s*(\d+(?:\s*,\s*\d+)+)\s*\]")
_ZERO_BRACKET_RE = re.compile(r"\[0\]\[(\d+)\]")


def _normalize_citations(text: str) -> str:
    text = _ZERO_BRACKET_RE.sub(r"[0, \1]", text)

    def _expand(match: re.Match[str]) -> str:
        numbers = [int(n) for n in re.findall(r"\d+", match.group(1))]
        if all(1 <= n <= NUM_SOURCES for n in numbers):
            return "".join(f"[{n}]" for n in numbers)
        return match.group(0)

    return _CITATION_LIST_RE.sub(_expand, text)


def _normalize_record(kind: str, record: dict) -> None:
    if kind == "sft":
        record["messages"][2]["content"] = _normalize_citations(record["messages"][2]["content"])
    elif kind == "dpo":
        record["chosen"][0]["content"] = _normalize_citations(record["chosen"][0]["content"])
    else:
        record["reference_answer"] = _normalize_citations(record["reference_answer"])


def _full_tokens(kind: str, record: dict, tok) -> int:
    if kind == "sft":
        return _tokenize(tok, record["messages"])
    prompt = record["prompt"]
    return max(
        _tokenize(tok, prompt + record["chosen"]),
        _tokenize(tok, prompt + record["rejected"]),
    )


def _should_drop(kind: str, record: dict, tok) -> bool:
    if kind == "eval":
        return False
    if detect_meta_leakage(_extract_question(kind, record)):
        return True
    return _full_tokens(kind, record, tok) > CAP_FULL_TOKENS


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Clean the generated dataset JSONL files.")
    parser.add_argument(
        "--data-dir",
        default="data",
        help="Directory holding the dataset JSONL files.",
    )
    parser.add_argument("--tokenizer-model", default="Qwen/Qwen3-8B")
    parser.add_argument("--no-tokenizer", action="store_true", help="Use word*1.35 token fallback.")
    args = parser.parse_args(argv)

    data_dir = Path(args.data_dir).resolve()
    tok = _load_tokenizer(args.tokenizer_model, args.no_tokenizer)

    for filename in FILE_SPLITS:
        path = data_dir / filename
        if not path.exists():
            continue
        records, parse_errors = _load_jsonl(path)
        for error in parse_errors:
            print(f"[warn] {error}", file=sys.stderr)
        before = len(records)
        kept: list[dict] = []
        kind = _file_kind(filename)
        for record in records:
            if _should_drop(kind, record, tok):
                continue
            _normalize_record(kind, record)
            kept.append(record)
        path.write_text(
            "\n".join(json.dumps(record, ensure_ascii=False) for record in kept) + "\n",
            encoding="utf-8",
        )
        print(f"{filename}: {before} -> {len(kept)}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
