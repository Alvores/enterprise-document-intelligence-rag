"""Shared RAG prompt format and Gemini generation helpers for the Phase 8B/8C
dataset pipeline.

This module is the canonical contract imported by the SFT/DPO generators, the
dataset validator, and (later) training and inference. It defines the grounding
prompt, the source-pack formatter, chunk filtering / 5-source pack builders, and
a thin Gemini structured-output client with retry, token accounting, and cost
estimation.

``google-genai`` and ``pydantic`` are imported lazily inside ``GeminiGenerator``
so the pure helpers can be unit-tested without network access or an API key.
"""

import json
import os
import random
import re
import threading
import time
from pathlib import Path
from typing import Any

TRAINING_ROOT = Path(__file__).resolve().parents[1]

# --- Canonical prompt contract -------------------------------------------------

REFUSAL_PREFIX = "I cannot answer this based on the provided documents."

RAG_SYSTEM_PROMPT = (
    "You are a precise document-grounded assistant. Answer the user's question "
    "strictly from the numbered sources below ([1] through [5]).\n"
    "Rules:\n"
    "1. Every factual claim must include an inline bracket citation such as [1], or "
    "[1][3] when a claim is supported by multiple sources.\n"
    "2. Never use outside knowledge or extrapolate beyond the provided sources.\n"
    "3. If the sources do not contain enough information to answer, respond starting "
    f'with "{REFUSAL_PREFIX}" followed by a brief one-sentence explanation of what '
    "specific information is missing, with no fabricated citations."
)

# --- Chunk filtering & pack building ------------------------------------------

MAX_WINDOW_WORDS = 300
MIN_ANCHOR_CORE_WORDS = 15
NON_OVERLAP_GAP = 6
MULTI_SOURCE_MIN_SCORE = 0.78
NUM_SOURCES = 5

_REFERENCE_PREFIX_RE = re.compile(r"^\[\d+\]")

# --- Pricing ($ per 1M tokens: input, output) ----------------------------------

PRICING_PER_MILLION: dict[str, tuple[float, float]] = {
    "gemini-3.5-flash-lite": (0.30, 2.50),
    "gemini-3.8-flash": (0.75, 3.75),
}


def format_sources(sources: list[dict[str, Any]]) -> str:
    """Render numbered sources as ``[i] (doc_id: ..., page: ...)`` blocks."""
    blocks: list[str] = []
    for index, source in enumerate(sources, start=1):
        doc_id = source.get("doc_id", "unknown")
        page = source.get("page", "unknown")
        text = str(source.get("window_text", source.get("text", ""))).strip()
        blocks.append(f"[{index}] (doc_id: {doc_id}, page: {page})\n{text}")
    return "\n\n".join(blocks)


def format_rag_user_prompt(question: str, sources: list[dict[str, Any]]) -> str:
    """Render the sources followed by the trailing question for the RAG user turn."""
    return f"{format_sources(sources)}\n\nQuestion: {question}"


def load_chunks_by_split(data_dir: Path, split: str) -> list[dict[str, Any]]:
    """Load a split's chunk pool, dropping oversized (>300-word) table windows."""
    path = data_dir / f"chunks_{split}.jsonl"
    chunks: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            chunk = json.loads(line)
            if len(str(chunk.get("window_text", "")).split()) <= MAX_WINDOW_WORDS:
                chunks.append(chunk)
    return chunks


def is_valid_anchor(chunk: dict[str, Any]) -> bool:
    """Skip metadata/reference chunks unsuitable as a question anchor."""
    core = str(chunk.get("core_sentence", "")).strip()
    window = str(chunk.get("window_text", "")).strip()
    if len(core.split()) < MIN_ANCHOR_CORE_WORDS:
        return False
    if _REFERENCE_PREFIX_RE.match(core) or _REFERENCE_PREFIX_RE.match(window):
        return False
    for marker in ("@", "arXiv preprint", "CoRR,"):
        if marker in core or marker in window:
            return False
    return True


def build_source_pack(
    anchor: dict[str, Any],
    chunks: list[dict[str, Any]],
    mode: str,
    rng: random.Random,
) -> dict[str, Any] | None:
    """Build a 5-source pack around ``anchor`` for ``mode``.

    Returns ``None`` when the requested mode cannot be satisfied for this anchor
    (e.g. too few non-overlapping same-document neighbours).
    """
    by_id = {chunk["chunk_id"]: chunk for chunk in chunks}
    by_doc: dict[str, list[dict[str, Any]]] = {}
    for chunk in chunks:
        by_doc.setdefault(chunk["doc_id"], []).append(chunk)
    same_doc = by_doc.get(anchor["doc_id"], [])

    if mode == "single_source":
        picks = _select_distractors(anchor, same_doc, by_id, 4, rng)
        if len(picks) < 4:
            return None
        return _make_pack([anchor, *picks[:4]], [anchor], [anchor["chunk_id"]], rng)

    if mode == "multi_source":
        second = _find_second_gold(anchor, by_id)
        if second is None:
            return None
        picks = _select_distractors(anchor, same_doc, by_id, 3, rng, extra_gold=(second,))
        if len(picks) < 3:
            return None
        gold = [anchor, second]
        return _make_pack([*gold, *picks[:3]], gold, [anchor["chunk_id"], second["chunk_id"]], rng)

    if mode == "hard_negative_refusal":
        picks = _select_distractors(anchor, same_doc, by_id, 5, rng)
        if len(picks) < 5:
            return None
        return _make_pack(picks[:5], [], [anchor["chunk_id"]], rng)

    raise ValueError(f"unknown pack mode: {mode}")


def _select_distractors(
    anchor: dict[str, Any],
    same_doc: list[dict[str, Any]],
    by_id: dict[str, dict[str, Any]],
    num: int,
    rng: random.Random,
    extra_gold: tuple[dict[str, Any], ...] = (),
) -> list[dict[str, Any]]:
    """Select up to ``num`` same-doc distractors non-overlapping with all gold chunks."""
    excluded_ids = {anchor["chunk_id"]}
    excluded_indices = [anchor["sentence_idx"]]
    for gold in extra_gold:
        excluded_ids.add(gold["chunk_id"])
        excluded_indices.append(gold["sentence_idx"])

    def _ok(candidate: dict[str, Any]) -> bool:
        if candidate["chunk_id"] in excluded_ids:
            return False
        return all(
            abs(candidate["sentence_idx"] - idx) > NON_OVERLAP_GAP for idx in excluded_indices
        )

    picks: list[dict[str, Any]] = []
    used: set[str] = set()

    # Prefer the anchor's pre-mined hard distractors, then backfill from same-doc.
    for ref in anchor.get("distractors", []):
        if len(picks) >= num:
            break
        chunk = by_id.get(ref["chunk_id"])
        if chunk is None or chunk["doc_id"] != anchor["doc_id"]:
            continue
        if not _ok(chunk) or chunk["chunk_id"] in used:
            continue
        if any(abs(chunk["sentence_idx"] - p["sentence_idx"]) <= NON_OVERLAP_GAP for p in picks):
            continue
        picks.append(chunk)
        used.add(chunk["chunk_id"])

    backfill = list(same_doc)
    rng.shuffle(backfill)
    for chunk in backfill:
        if len(picks) >= num:
            break
        if not _ok(chunk) or chunk["chunk_id"] in used:
            continue
        if any(abs(chunk["sentence_idx"] - p["sentence_idx"]) <= NON_OVERLAP_GAP for p in picks):
            continue
        picks.append(chunk)
        used.add(chunk["chunk_id"])

    return picks


def _find_second_gold(
    anchor: dict[str, Any],
    by_id: dict[str, dict[str, Any]],
) -> dict[str, Any] | None:
    """Find the anchor's highest-scoring valid non-overlapping same-doc neighbour."""
    anchor_idx = anchor["sentence_idx"]
    for ref in anchor.get("distractors", []):
        chunk = by_id.get(ref["chunk_id"])
        if chunk is None or chunk["doc_id"] != anchor["doc_id"]:
            continue
        if chunk["chunk_id"] == anchor["chunk_id"]:
            continue
        if abs(chunk["sentence_idx"] - anchor_idx) <= NON_OVERLAP_GAP:
            continue
        if not is_valid_anchor(chunk):
            continue
        if float(ref.get("score", 0.0)) < MULTI_SOURCE_MIN_SCORE:
            continue
        return chunk
    return None


def _make_pack(
    sources: list[dict[str, Any]],
    gold_sources: list[dict[str, Any]],
    anchor_ids: list[str],
    rng: random.Random,
) -> dict[str, Any]:
    """Shuffle the sources and return citation ids aligned with the shuffled order."""
    order = list(range(len(sources)))
    rng.shuffle(order)
    shuffled = [sources[i] for i in order]
    gold_set = {source["chunk_id"] for source in gold_sources}
    gold_citation_ids = sorted(
        pos + 1 for pos, source in enumerate(shuffled) if source["chunk_id"] in gold_set
    )
    return {
        "sources": shuffled,
        "gold_citation_ids": gold_citation_ids,
        "source_chunk_ids": [source["chunk_id"] for source in shuffled],
        "anchor_chunk_ids": anchor_ids,
    }


def draw_anchor(
    deck: list[dict[str, Any]],
    pool: list[dict[str, Any]],
    rng: random.Random,
) -> dict[str, Any]:
    """Draw an anchor without replacement, refilling from a shuffled pool."""
    if not deck:
        deck.extend(rng.sample(pool, len(pool)))
    return deck.pop()


def estimate_tokens(text: str) -> int:
    """Rough English token estimate (chars/4) for dry-run cost forecasting."""
    return max(1, len(text) // 4)


def estimate_cost(model: str, prompt_tokens: int, candidates_tokens: int) -> float:
    """Estimate USD cost for a model given prompt and candidate token counts."""
    if model not in PRICING_PER_MILLION:
        return 0.0
    input_price, output_price = PRICING_PER_MILLION[model]
    return (prompt_tokens / 1_000_000) * input_price + (
        candidates_tokens / 1_000_000
    ) * output_price


_CITATION_RE = re.compile(r"\[(\d+)\]")
_COMMA_CITATION_RE = re.compile(r"\[\s*[1-5](?:\s*,\s*[1-5])+\s*\]")


def extract_citations(text: str) -> list[int]:
    """Return all integer bracket citations ``[N]`` found in ``text``."""
    return [int(match.group(1)) for match in _CITATION_RE.finditer(text)]


def is_refusal(text: str) -> bool:
    """True when ``text`` starts with the canonical refusal prefix."""
    return text.strip().startswith(REFUSAL_PREFIX)


def verify_grounded_response(
    answer: str,
    gold_ids: list[int],
    is_refusal_task: bool,
    require_all_gold: bool = False,
) -> list[str]:
    """Return a list of violation strings (empty means valid)."""
    violations: list[str] = []
    if _COMMA_CITATION_RE.search(answer):
        violations.append("comma-grouped citation; use [1][3] not [1, 3]")
    cited = extract_citations(answer)

    out_of_range = sorted({idx for idx in cited if idx < 1 or idx > NUM_SOURCES})
    if out_of_range:
        violations.append(f"citations out of range: {out_of_range}")

    if is_refusal_task:
        if not is_refusal(answer):
            violations.append("expected the refusal prefix")
        if cited:
            violations.append("refusal must not include citations")
        return violations

    if is_refusal(answer):
        violations.append("answer must not be a refusal")
    if not cited:
        violations.append("no inline citations found")

    non_gold = sorted({idx for idx in cited if idx not in gold_ids})
    if non_gold:
        violations.append(f"citations outside gold sources: {non_gold}")

    cited_gold = [idx for idx in cited if idx in gold_ids]
    if require_all_gold:
        missing = sorted({idx for idx in gold_ids if idx not in cited})
        if missing:
            violations.append(f"missing citations for gold sources: {missing}")
    elif not cited_gold:
        violations.append(f"none of the gold sources {gold_ids} cited")

    return violations


_META_LEAK_PATTERNS = (
    ("anchor passage", re.compile(r"anchor\s+passage", re.IGNORECASE)),
    ("source reference", re.compile(r"source\s*\[", re.IGNORECASE)),
    ("doc_id", re.compile(r"doc[_-]?id", re.IGNORECASE)),
)


def detect_meta_leakage(text: str) -> list[str]:
    """Return the names of meta-leakage patterns found in ``text``."""
    return [name for name, pattern in _META_LEAK_PATTERNS if pattern.search(text)]


class GeminiGenerator:
    """Thin Gemini structured-output client with retry, token accounting, and cost."""

    def __init__(
        self,
        model: str = "gemini-3.5-flash-lite",
        thinking_level: str = "low",
        api_key: str | None = None,
        max_attempts: int = 6,
        rpm: float | None = None,
    ) -> None:
        self.model = model
        self.thinking_level = thinking_level
        self.api_key = api_key or _load_api_key()
        self.max_attempts = max_attempts
        self.rpm = rpm
        self._min_interval = (60.0 / rpm) if rpm else 0.0
        self._next_request_time = 0.0
        self.prompt_token_count = 0
        self.candidates_token_count = 0
        self.thoughts_token_count = 0
        self._client: Any = None
        self._lock = threading.Lock()

    @property
    def client(self) -> Any:
        with self._lock:
            if self._client is None:
                if not self.api_key:
                    raise RuntimeError("GEMINI_API_KEY is not set")
                from google import genai

                self._client = genai.Client(api_key=self.api_key)
            return self._client

    def generate(self, schema_cls: Any, contents: str) -> Any:
        from google.genai import types

        config = types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=schema_cls,
            thinking_config=types.ThinkingConfig(thinking_level=self.thinking_level),
        )
        last_error: Exception | None = None
        for attempt in range(self.max_attempts):
            try:
                self._pace()
                response = self.client.models.generate_content(
                    model=self.model,
                    contents=contents,
                    config=config,
                )
                self._accumulate_usage(response)
                return self._parse(response, schema_cls)
            except Exception as exc:
                last_error = exc
                if not _is_retryable(exc) or attempt == self.max_attempts - 1:
                    raise
                retry_delay = _extract_retry_delay(exc)
                base = 2**attempt
                if retry_delay is not None:
                    base = max(base, retry_delay + 1.5)
                time.sleep(min(base, 90.0))
        raise last_error  # pragma: no cover

    def _parse(self, response: Any, schema_cls: Any) -> Any:
        try:
            parsed = response.parsed
            if isinstance(parsed, schema_cls):
                return parsed
            if parsed is not None:
                return schema_cls.model_validate(parsed)
        except Exception:
            pass
        return schema_cls.model_validate_json(response.text)

    def _accumulate_usage(self, response: Any) -> None:
        usage = getattr(response, "usage_metadata", None)
        if not usage:
            return
        with self._lock:
            self.prompt_token_count += int(getattr(usage, "prompt_token_count", 0) or 0)
            self.candidates_token_count += int(getattr(usage, "candidates_token_count", 0) or 0)
            self.thoughts_token_count += int(getattr(usage, "thoughts_token_count", 0) or 0)

    def estimate_cost(self, model: str | None = None) -> float:
        return estimate_cost(
            model or self.model,
            self.prompt_token_count,
            self.candidates_token_count + self.thoughts_token_count,
        )

    def ensure_ready(self) -> None:
        """Force lazy client creation so a missing API key fails immediately."""
        _ = self.client

    def _pace(self) -> None:
        """Wait to respect the configured requests-per-minute limit."""
        if self._min_interval <= 0.0:
            return
        with self._lock:
            now = time.monotonic()
            wait = self._next_request_time - now
            self._next_request_time = max(now, self._next_request_time) + self._min_interval
        if wait > 0.0:
            time.sleep(wait)


def _load_api_key() -> str | None:
    """Read the Gemini API key from the environment or a local ``.env`` file.

    ``GEMINI_API_KEY`` takes precedence; ``GOOGLE_API_KEY`` is used as a fallback.
    """
    env_files = [
        path for path in (TRAINING_ROOT / ".env", TRAINING_ROOT.parent / ".env") if path.exists()
    ]

    def _search(name: str) -> str | None:
        value = os.environ.get(name)
        if value and value.strip():
            return value.strip()
        for path in env_files:
            for line in path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, _, val = line.partition("=")
                if key.strip() == name:
                    val = val.strip().strip('"').strip("'")
                    if val:
                        return val
        return None

    return _search("GEMINI_API_KEY") or _search("GOOGLE_API_KEY")


def _is_retryable(exc: Exception) -> bool:
    if isinstance(exc, RuntimeError | ValueError | TypeError):
        return False
    status: int | None = None
    for attr in ("code", "status_code", "status"):
        value = getattr(exc, attr, None)
        if isinstance(value, int):
            status = value
            break
    if status is not None:
        return status == 429 or status >= 500
    return True


_RETRY_DELAY_RE = re.compile(
    r"retry(?:-delay|delay)?[^\d]{0,40}(\d+(?:\.\d+)?)\s*(?:s|sec|secs|second|seconds)?",
    re.IGNORECASE,
)


def _extract_retry_delay(exc: Exception) -> float | None:
    """Parse a ``retryDelay`` hint (e.g. ``retry in 43.2s``) from an exception."""
    for attr in ("retry_delay", "retryDelay"):
        value = getattr(exc, attr, None)
        if isinstance(value, int | float) and value > 0:
            return float(value)
        if isinstance(value, str):
            match = _RETRY_DELAY_RE.search(value)
            if match:
                return float(match.group(1))
    match = _RETRY_DELAY_RE.search(str(exc))
    if match:
        return float(match.group(1))
    return None
