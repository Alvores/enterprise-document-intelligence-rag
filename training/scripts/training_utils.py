"""Shared training utilities for Phase 8C QLoRA SFT."""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path
from typing import Any


def load_yaml_config(path: Path) -> dict[str, Any]:
    import yaml

    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def set_seed_everywhere(seed: int) -> None:
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_bnb_config(cfg: dict[str, Any]):
    import torch
    from transformers import BitsAndBytesConfig

    quant = cfg["quantization"]
    compute_dtype = getattr(torch, str(quant.get("bnb_4bit_compute_dtype", "bfloat16")))
    return BitsAndBytesConfig(
        load_in_4bit=bool(quant.get("load_in_4bit", True)),
        bnb_4bit_quant_type=str(quant.get("bnb_4bit_quant_type", "nf4")),
        bnb_4bit_use_double_quant=bool(quant.get("bnb_4bit_use_double_quant", True)),
        bnb_4bit_compute_dtype=compute_dtype,
    )


def build_lora_config(cfg: dict[str, Any]):
    from peft import LoraConfig, TaskType

    lora = cfg["lora"]
    return LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=int(lora.get("r", 16)),
        lora_alpha=int(lora.get("lora_alpha", 32)),
        lora_dropout=float(lora.get("lora_dropout", 0.05)),
        bias=str(lora.get("bias", "none")),
        target_modules=list(lora.get("target_modules", [])),
    )


def load_tokenizer(model_name: str):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.padding_side = "right"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def load_sft_prompt_completion_dataset(path: Path, tokenizer):
    from datasets import Dataset

    rows: list[dict[str, str]] = []
    eos = tokenizer.eos_token or ""
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            messages = record["messages"]
            prompt_text = tokenizer.apply_chat_template(
                messages[:2],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            completion = str(messages[2]["content"]).strip()
            if eos and completion.endswith(eos):
                completion = completion[: -len(eos)].strip()
            rows.append({"prompt": prompt_text, "completion": completion + eos})
    return Dataset.from_list(rows)


def inspect_first_batch_masking(trainer, tokenizer) -> dict[str, Any]:
    """Inspect completion-only loss masking on the first training batch."""
    batch = next(iter(trainer.get_train_dataloader()))
    if isinstance(batch, dict):
        input_ids = batch["input_ids"][0]
        labels = batch["labels"][0]
    elif isinstance(batch, (list, tuple)):
        input_ids = batch[0]["input_ids"]
        labels = batch[0]["labels"]
    else:
        raise TypeError(f"unexpected batch type: {type(batch)}")

    input_ids = input_ids.detach().cpu().tolist()
    labels = labels.detach().cpu().tolist()

    total = len(labels)
    masked_count = sum(1 for label in labels if label == -100)
    supervised_count = total - masked_count

    supervised_ids = [tid for tid, label in zip(input_ids, labels) if label != -100]
    masked_ids = [tid for tid, label in zip(input_ids, labels) if label == -100]

    supervised_text = tokenizer.decode(supervised_ids)
    last_masked_text = tokenizer.decode(masked_ids[-40:])
    eos = (tokenizer.eos_token or "").strip()

    assert supervised_count > 0, "no supervised tokens"
    assert "[1] (doc_id:" not in supervised_text, "context leakage into supervised tokens"
    assert "<think>" not in supervised_text, "<think> tag in supervised tokens"
    assert supervised_text.rstrip().endswith(eos), "supervised tokens do not end with eos_token"
    assert not supervised_text.rstrip().endswith(eos + eos), "duplicated eos_token"

    return {
        "total_tokens": total,
        "masked_tokens": masked_count,
        "supervised_tokens": supervised_count,
        "last_masked_tokens_decoded": last_masked_text,
        "supervised_tokens_decoded": supervised_text,
    }


def load_dpo_dataset(path: Path, tokenizer):
    from datasets import Dataset

    rows: list[dict[str, str]] = []
    eos = tokenizer.eos_token or ""
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            prompt_text = tokenizer.apply_chat_template(
                record["prompt"],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            chosen = str(record["chosen"][0]["content"]).strip()
            rejected = str(record["rejected"][0]["content"]).strip()
            if eos and chosen.endswith(eos):
                chosen = chosen[: -len(eos)].strip()
            if eos and rejected.endswith(eos):
                rejected = rejected[: -len(eos)].strip()
            rows.append({"prompt": prompt_text, "chosen": chosen, "rejected": rejected})
    return Dataset.from_list(rows)


def _tensor_to_list(tensor) -> list[int]:
    if hasattr(tensor, "detach"):
        return tensor.detach().cpu().tolist()
    return list(tensor)


def inspect_first_dpo_batch(trainer, tokenizer) -> dict[str, Any]:
    """Inspect DPO batch structure and completion decoding on batch 0."""
    batch = next(iter(trainer.get_train_dataloader()))
    if not isinstance(batch, dict):
        raise TypeError(f"unexpected DPO batch type: {type(batch)}")

    keys = sorted(batch.keys())

    try:
        if "input_ids" in batch and "completion_mask" in batch:
            # TRL 1.18 DataCollatorForPreference: batch is [chosen..., rejected...].
            input_ids = batch["input_ids"]
            completion_mask = batch["completion_mask"]
            attention_mask = batch.get("attention_mask")
            batch_size = input_ids.shape[0] // 2

            chosen_row = _tensor_to_list(input_ids[0])
            rejected_row = _tensor_to_list(input_ids[batch_size])
            chosen_cm = _tensor_to_list(completion_mask[0])
            rejected_cm = _tensor_to_list(completion_mask[batch_size])
            if attention_mask is not None:
                chosen_am = _tensor_to_list(attention_mask[0])
            else:
                chosen_am = [1] * len(chosen_row)

            prompt_ids = [
                token
                for token, attn, comp in zip(chosen_row, chosen_am, chosen_cm)
                if attn == 1 and comp == 0
            ]
            chosen_ids = [token for token, comp in zip(chosen_row, chosen_cm) if comp == 1]
            rejected_ids = [token for token, comp in zip(rejected_row, rejected_cm) if comp == 1]
        else:
            # Fallback: separate prompt/chosen/rejected key layout.

            def _first(key: str) -> list[int]:
                value = batch.get(key)
                if value is None or len(value) == 0:
                    return []
                return _tensor_to_list(value[0])

            prompt_ids = _first("prompt_input_ids")
            chosen_ids = _first("chosen_input_ids")
            rejected_ids = _first("rejected_input_ids")

        assert prompt_ids, "no prompt tokens found in DPO batch"
        assert chosen_ids, "no chosen tokens found in DPO batch"
        assert rejected_ids, "no rejected tokens found in DPO batch"

        prompt_tail = tokenizer.decode(prompt_ids[-50:])
        prompt_text = tokenizer.decode(prompt_ids)
        chosen_text = tokenizer.decode(chosen_ids)
        rejected_text = tokenizer.decode(rejected_ids)
        eos = (tokenizer.eos_token or "").strip()

        assert "<think>" in prompt_tail and "</think>" in prompt_tail, (
            "empty <think> block not in prompt tail"
        )
        assert "Question:" in prompt_text, "Question: not in decoded prompt"
        assert chosen_text != rejected_text, "chosen and rejected are identical"
        assert "<think>" not in chosen_text, "<think> in chosen"
        assert "<think>" not in rejected_text, "<think> in rejected"
        assert not chosen_text.rstrip().endswith(eos + eos), "duplicated eos in chosen"
        assert not rejected_text.rstrip().endswith(eos + eos), "duplicated eos in rejected"
    except Exception:
        print(f"DPO batch keys: {keys}", file=sys.stderr)
        raise

    return {
        "batch_keys": keys,
        "prompt_tokens": len(prompt_ids),
        "chosen_tokens": len(chosen_ids),
        "rejected_tokens": len(rejected_ids),
        "prompt_tail_decoded": prompt_tail,
        "chosen_decoded": chosen_text,
        "rejected_decoded": rejected_text,
    }
