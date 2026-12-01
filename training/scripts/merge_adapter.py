"""Merge a PEFT LoRA adapter back into its base model (Phase 8C Stage 2)."""

import argparse
import sys
import time
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Merge a LoRA adapter into its base model.")
    parser.add_argument("--base-model", default="Qwen/Qwen3-8B")
    parser.add_argument("--adapter-dir", default="outputs/sft_adapter")
    parser.add_argument("--output-dir", default="outputs/sft_merged")
    args = parser.parse_args(argv)

    start = time.time()

    base = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        dtype=torch.bfloat16,
        device_map="cpu",
        low_cpu_mem_usage=True,
    )
    model = PeftModel.from_pretrained(base, args.adapter_dir)
    # peft 0.22 moved merge_and_unload from PeftModel onto BaseTuner (model.base_model).
    merged = model.base_model.merge_and_unload()

    lora_params = [name for name, _ in merged.named_parameters() if "lora_" in name]
    if lora_params:
        raise RuntimeError(f"LoRA parameters remain after merge: {lora_params[:5]}")

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(output, safe_serialization=True)

    try:
        tokenizer = AutoTokenizer.from_pretrained(args.adapter_dir)
    except Exception:
        tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    tokenizer.save_pretrained(output)

    wall_clock = time.time() - start
    total_bytes = sum(f.stat().st_size for f in output.rglob("*") if f.is_file())
    print(f"Merged model saved to {output}")
    print(f"Wall-clock: {wall_clock:.2f}s; total size: {total_bytes / (1024**3):.4f} GB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
