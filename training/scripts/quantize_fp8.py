"""Offline FP8 W8A8 quantization of the merged SFT checkpoint (Phase 9A)."""

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def _dir_size_gb(path: Path) -> float:
    total = sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
    return total / (1024**3)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Quantize the merged SFT model to FP8.")
    parser.add_argument("--input-dir", default="outputs/sft_merged")
    parser.add_argument("--output-dir", default="outputs/sft_merged_fp8")
    args = parser.parse_args(argv)

    input_path = Path(args.input_dir)
    output_path = Path(args.output_dir)

    if not (input_path / "config.json").exists():
        raise RuntimeError(
            f"Input model not found at {input_path}. Run scripts/merge_adapter.py first."
        )

    start = time.time()

    model = AutoModelForCausalLM.from_pretrained(
        str(input_path),
        dtype=torch.bfloat16,
        device_map="cpu",
        low_cpu_mem_usage=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(str(input_path))

    # Imported lazily so `--help` and `py_compile` work without llmcompressor.
    from llmcompressor import oneshot
    from llmcompressor.modifiers.quantization import QuantizationModifier

    recipe = QuantizationModifier(
        targets="Linear",
        scheme="FP8_DYNAMIC",
        ignore=["lm_head"],
    )
    oneshot(model=model, recipe=recipe, output_dir=str(output_path))

    tokenizer.save_pretrained(output_path)

    config = json.loads((output_path / "config.json").read_text(encoding="utf-8"))
    if "quantization_config" not in config:
        raise RuntimeError(f"FP8 quantization metadata missing in {output_path / 'config.json'}")

    wall_clock = time.time() - start
    input_gb = _dir_size_gb(input_path)
    output_gb = _dir_size_gb(output_path)
    ratio = input_gb / output_gb if output_gb else 0.0

    print(f"FP8 model saved to {output_path}")
    print(f"Wall-clock: {wall_clock:.2f}s")
    print(f"Input size: {input_gb:.4f} GB; Output size: {output_gb:.4f} GB")
    print(f"Compression ratio: {ratio:.2f}x")
    return 0


if __name__ == "__main__":
    sys.exit(main())
