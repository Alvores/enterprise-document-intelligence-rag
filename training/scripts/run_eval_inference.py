"""Run batched greedy inference for the Phase 8D Base/SFT/SFT+DPO evaluation."""

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import torch
from training_utils import load_tokenizer, set_seed_everywhere
from transformers import AutoModelForCausalLM, BitsAndBytesConfig

MODEL_MERGE_COMMANDS = {
    "sft": (
        "python scripts/merge_adapter.py --base-model Qwen/Qwen3-8B "
        "--adapter-dir outputs/sft_adapter --output-dir outputs/sft_merged"
    ),
    "sft_dpo": (
        "python scripts/merge_adapter.py --base-model outputs/sft_merged "
        "--adapter-dir outputs/dpo_adapter --output-dir outputs/sft_dpo_merged"
    ),
}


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


def _render_prompt(tokenizer, record: dict) -> str:
    return tokenizer.apply_chat_template(
        record["messages"], tokenize=False, add_generation_prompt=True, enable_thinking=False
    )


def _postprocess(
    ids: list[int], tokenizer, max_new_tokens: int, elapsed: float, batch_size: int
) -> dict:
    eos = tokenizer.eos_token_id
    if eos is not None and eos in ids:
        ids = ids[: ids.index(eos) + 1]
        has_eos = True
    else:
        has_eos = False
    output_tokens = len(ids)
    raw_decoded = tokenizer.decode(ids, skip_special_tokens=False)
    generated_answer = tokenizer.decode(ids, skip_special_tokens=True).strip()
    return {
        "generated_answer": generated_answer,
        "output_tokens": output_tokens,
        "hit_max_tokens": (not has_eos) and output_tokens >= max_new_tokens,
        "has_think_tag": "<think>" in raw_decoded or "</think>" in raw_decoded,
        "latency_seconds": round(elapsed / max(batch_size, 1), 6),
    }


def _run_benchmark(model_key: str, benchmark: str, model, tokenizer, args) -> None:
    records = _load_jsonl(Path(args.data_dir) / f"eval_{benchmark}.jsonl")
    if args.limit:
        records = records[: args.limit]

    out_path = Path(args.output_dir) / f"{model_key}_{benchmark}.jsonl"
    done = _load_done_ids(out_path) if args.resume else set()
    pending = [(r, _render_prompt(tokenizer, r)) for r in records if r["example_id"] not in done]
    pending.sort(key=lambda item: len(item[1]))
    print(f"[{model_key}/{benchmark}] {len(pending)} pending of {len(records)}")

    mode = "a" if args.resume else "w"
    with out_path.open(mode, encoding="utf-8") as handle:
        for start in range(0, len(pending), args.batch_size):
            batch = pending[start : start + args.batch_size]
            texts = [text for _, text in batch]
            inputs = tokenizer(texts, return_tensors="pt", padding=True).to("cuda")
            t0 = time.time()
            with torch.no_grad():
                out = model.generate(
                    **inputs,
                    do_sample=False,
                    temperature=None,
                    top_p=None,
                    top_k=None,
                    max_new_tokens=args.max_new_tokens,
                    eos_token_id=tokenizer.eos_token_id,
                    pad_token_id=tokenizer.pad_token_id,
                )
            elapsed = time.time() - t0
            new_ids = out[:, inputs["input_ids"].shape[1] :]
            for index, (record, _) in enumerate(batch):
                pred = _postprocess(
                    new_ids[index].detach().cpu().tolist(),
                    tokenizer,
                    args.max_new_tokens,
                    elapsed,
                    len(batch),
                )
                pred.update(
                    {"example_id": record["example_id"], "benchmark": benchmark, "model": model_key}
                )
                handle.write(json.dumps(pred, ensure_ascii=False) + "\n")
                handle.flush()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Phase 8D evaluation inference.")
    parser.add_argument("--models", default="base,sft,sft_dpo")
    parser.add_argument("--benchmarks", default="stress_test,held_out")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--output-dir", default="outputs/eval_preds")
    parser.add_argument("--base-model", default="Qwen/Qwen3-8B")
    parser.add_argument("--sft-model", default="outputs/sft_merged")
    parser.add_argument("--dpo-model", default="outputs/sft_dpo_merged")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=320)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    set_seed_everywhere(args.seed)
    selected_models = [m.strip() for m in args.models.split(",") if m.strip()]
    selected_benchmarks = [b.strip() for b in args.benchmarks.split(",") if b.strip()]

    model_paths = {"base": args.base_model, "sft": args.sft_model, "sft_dpo": args.dpo_model}
    for key in ("sft", "sft_dpo"):
        if key in selected_models and not (Path(model_paths[key]) / "config.json").exists():
            raise RuntimeError(
                f"Local model {model_paths[key]!r} not found. Run: {MODEL_MERGE_COMMANDS[key]}"
            )

    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )

    tokenizer = load_tokenizer(args.base_model)
    tokenizer.padding_side = "left"

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    for model_key in selected_models:
        print(f"\n=== model: {model_key} ===")
        model = AutoModelForCausalLM.from_pretrained(
            model_paths[model_key],
            quantization_config=bnb_cfg,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            device_map="auto",
        )
        model.eval()
        for benchmark in selected_benchmarks:
            _run_benchmark(model_key, benchmark, model, tokenizer, args)
        del model
        gc.collect()
        torch.cuda.empty_cache()

    return 0


if __name__ == "__main__":
    sys.exit(main())
