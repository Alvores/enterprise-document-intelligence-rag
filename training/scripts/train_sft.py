"""QLoRA SFT training for Qwen3-8B (Phase 8C Stage 1)."""

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from training_utils import (
    build_bnb_config,
    build_lora_config,
    inspect_first_batch_masking,
    load_sft_prompt_completion_dataset,
    load_tokenizer,
    load_yaml_config,
    set_seed_everywhere,
)
from transformers import AutoModelForCausalLM
from trl import SFTConfig, SFTTrainer

TRAINING_ROOT = Path(__file__).resolve().parents[1]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train Qwen3-8B with QLoRA SFT.")
    parser.add_argument("--config", default="configs/sft_qwen3_8b.yaml")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args(argv)

    cfg = load_yaml_config(TRAINING_ROOT / args.config)
    if args.seed is not None:
        cfg["seed"] = args.seed
    set_seed_everywhere(int(cfg["seed"]))

    training = dict(cfg["training"])
    if args.smoke_test:
        training.update(
            {
                "max_steps": 10,
                "eval_steps": 5,
                "logging_steps": 1,
                "save_strategy": "no",
                "load_best_model_at_end": False,
            }
        )
        output_dir = "outputs/sft_smoke"
        adapter_dir = "outputs/sft_smoke/adapter"
    else:
        output_dir = cfg["output_dir"]
        adapter_dir = cfg["adapter_dir"]
    training["output_dir"] = output_dir

    tokenizer = load_tokenizer(cfg["model_name"])
    bnb_cfg = build_bnb_config(cfg)
    lora_cfg = build_lora_config(cfg)

    model = AutoModelForCausalLM.from_pretrained(
        cfg["model_name"],
        quantization_config=bnb_cfg,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map="auto",
    )
    model.config.use_cache = False

    train_ds = load_sft_prompt_completion_dataset(TRAINING_ROOT / cfg["train_file"], tokenizer)
    val_ds = load_sft_prompt_completion_dataset(TRAINING_ROOT / cfg["val_file"], tokenizer)

    sft_args = SFTConfig(
        **training,
        activation_checkpointing_kwargs={"use_reentrant": False},
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tokenizer,
        peft_config=lora_cfg,
    )

    masking = inspect_first_batch_masking(trainer, tokenizer)
    print(f"masking: {masking}")

    torch.cuda.reset_peak_memory_stats()
    start = time.time()
    train_result = trainer.train()
    wall_clock = time.time() - start
    eval_metrics = trainer.evaluate()
    peak_vram_gb = torch.cuda.max_memory_allocated() / (1024**3)

    Path(adapter_dir).mkdir(parents=True, exist_ok=True)
    trainer.model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)

    summary = {
        "config": cfg,
        "masking": masking,
        "train_metrics": train_result.metrics,
        "eval_metrics": eval_metrics,
        "log_history": trainer.state.log_history,
        "peak_vram_gb": peak_vram_gb,
        "wall_clock_seconds": wall_clock,
    }
    summary_path = Path(output_dir) / "run_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )

    print(f"Training complete. Summary written to {summary_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
