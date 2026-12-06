# Training & Serving Evaluation Workspace (Phase 8A–9C)

Isolated CUDA post-training and evaluation workspace for the Enterprise Document
Intelligence RAG platform. It fine-tunes and aligns Qwen3-8B for citation-accurate,
distraction-resilient RAG synthesis, then ablates Base vs. SFT vs. SFT+DPO on frozen
benchmarks (ADR-017, ADR-018).

## Why this is isolated

`training/` is a standalone `uv` project with its own `pyproject.toml` and lockfile
(ADR-017). The production `backend/` runtime is pinned to CPU-only PyTorch to keep the
Cloud Run image lightweight (ADR-005); the CUDA toolchain plus `trl`, `peft`, and
`bitsandbytes` required here would bloat that image by >8 GB and break the CPU-only CI
pipeline. Never import `training/` from `backend/` or add its dependencies to the root
`pyproject.toml`.

## Directory layout

```
training/
├── pyproject.toml              # isolated CUDA project (pytorch-cu132 index)
├── configs/                    # sft_qwen3_8b.yaml, dpo_qwen3_8b.yaml
├── data/                       # corpus manifest, chunk pools, SFT/DPO/eval JSONL
├── scripts/                    # data, training, and eval scripts (see below)
├── outputs/                    # sft_merged, sft_merged_fp8, sft_dpo_merged, adapters, preds/scores
└── artifacts/                  # phase_8d_metrics.json, phase_9c_vllm_benchmark.json
```

## Prerequisites (WSL2)

- NVIDIA driver with CUDA 13.x support (Blackwell `sm_120`).
- Confirm the GPU is visible inside WSL2:

```bash
nvidia-smi
```

No container runtime is needed for plain WSL2 CUDA.

## Install

```bash
cd training
uv sync            # creates training/.venv with CUDA 13.2 PyTorch
uv sync --group data  # adds dataset-generation + Gemini judge deps
```

## Pipeline

```bash
# 1. Verify the GPU environment (versions, sm_120, bf16 GEMM, NF4 QLoRA)
uv run --group data python scripts/check_gpu_env.py

# 2. QLoRA SFT (7-module LoRA, r=16/alpha=32, completion-only loss)
uv run --group data python scripts/train_sft.py --config configs/sft_qwen3_8b.yaml

# 3. Merge the SFT adapter into a CPU bfloat16 checkpoint for DPO
uv run --group data python scripts/merge_adapter.py \
  --base-model Qwen/Qwen3-8B --adapter-dir outputs/sft_adapter --output-dir outputs/sft_merged

# 4. QLoRA DPO on the merged SFT weights (beta=0.1, ref_model=None)
uv run --group data python scripts/train_dpo.py --config configs/dpo_qwen3_8b.yaml

# 5. Merge the DPO adapter for inference
uv run --group data python scripts/merge_adapter.py \
  --base-model outputs/sft_merged --adapter-dir outputs/dpo_adapter --output-dir outputs/sft_dpo_merged

# 6. Run Base / SFT / SFT+DPO inference on the frozen benchmarks
uv run --group data python scripts/run_eval_inference.py

# 7. Score (Tier 1 deterministic + Tier 2 Gemini judge)
uv run --group data python scripts/score_eval.py --judge

# 8. Aggregate metrics, bootstrap CIs, McNemar tests, and the gate report
uv run --group data python scripts/build_eval_report.py
```

Each script supports `--help` for its full flag set; training and inference support
`--smoke-test` / `--limit` for quick end-to-end checks.

## Verified footprints (RTX 5070 Ti, `sm_120`)

| Stage | Peak VRAM | Notes |
|-------|-----------|-------|
| QLoRA SFT | `7.11 GB` | best checkpoint step 60 / epoch 1.62, `eval_loss=0.3638` |
| QLoRA DPO | `8.05 GB` | 2 epochs / 50 steps, `eval_rewards/accuracies=1.0`, `eval_rewards/margins=+0.5801` |

## Gate 2 results summary

A 3-way ablation on 175 unseen items (95 FOMC stress-test + 80 held-out Transformer
paper) returned **`PROMOTE SFT+DPO`**: end-to-end pass `66.9% → 90.3%`, failure-to-refuse
`41.4% → 1.4%`, attempted-answer faithfulness `92.4% → 98.0%`, and semantic citation
alignment `86.7% → 98.0%`, with `0%` `<think>` leakage and shorter median output
(`49 → 38` tokens).

- Full gate report: [`../docs/benchmarks/gate_2_post_training_ablation.md`](../docs/benchmarks/gate_2_post_training_ablation.md)
- Structured metrics: [`artifacts/phase_8d_metrics.json`](artifacts/phase_8d_metrics.json)

## Phase 9: Offline FP8 Quantization & vLLM Benchmarking

Quantizes `outputs/sft_merged` offline with `llmcompressor` (`FP8_DYNAMIC`, `lm_head` retained in BF16) and benchmarks the live `docker-compose.yaml` GPU vLLM sidecar (`rag-sft` + dynamic LoRA `rag-dpo`).

```bash
# 1. Offline FP8 W8A8 quantization (~27s, 15.27 GB -> 8.80 GB)
env -u VIRTUAL_ENV uv run --with llmcompressor python scripts/quantize_fp8.py \
  --input-dir outputs/sft_merged \
  --output-dir outputs/sft_merged_fp8

# 2. Flush vLLM KV cache before measuring cold TTFT (from repo root)
docker compose --profile gpu restart vllm

# 3. Run Gate 3 benchmark suite (Prefix Cache, Concurrency 1/4/8, n=95 FP8 Parity)
env -u VIRTUAL_ENV uv run python scripts/benchmark_vllm.py \
  --base-url http://127.0.0.1:8001 \
  --model rag-dpo \
  --base-served-model rag-sft \
  --data-path data/eval_stress_test.jsonl \
  --output artifacts/phase_9c_vllm_benchmark.json
```

> **Note:** Always run `docker compose --profile gpu restart vllm` before measuring cold TTFT so previously warmed prefix-cache blocks do not skew cold-turn latency. Pass `--skip-parity` to run only Experiments 1 & 2, or `--parity-limit N` for a quick smoke check.

- Gate 3 report: [`../docs/benchmarks/gate_3_vllm_serving.md`](../docs/benchmarks/gate_3_vllm_serving.md)
- Structured metrics: [`artifacts/phase_9c_vllm_benchmark.json`](artifacts/phase_9c_vllm_benchmark.json)
