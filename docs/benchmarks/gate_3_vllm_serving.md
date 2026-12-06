# Gate 3 — vLLM Production Serving & FP8 Accuracy Parity

Generated: 2026-12-06T16:32:40.792045+00:00  
Source Artifact: `training/artifacts/phase_9c_vllm_benchmark.json`

## Serving Gate Verdict: **PASS — PROMOTE vLLM FP8 + DYNAMIC LORA**

## Executive Summary

Phase 9 transitions the post-trained Qwen3-8B RAG generator from single-request 4-bit NF4 evaluation inference to a production-grade OpenAI-compatible **vLLM** serving stack on a single 16 GB consumer GPU (NVIDIA RTX 5070 Ti):

- **Offline FP8 W8A8 Quantization (`Phase 9A`):** Compressed `outputs/sft_merged` via `llmcompressor` (`FP8_DYNAMIC`, `lm_head` retained in BF16) from **`15.27 GB → 8.80 GB`** (**`1.73x`** compression) in **`27.1s`**, eliminating load-time OOM risk on 16 GB VRAM while freeing `2.39 GiB` for PagedAttention KV cache.
- **Multi-Adapter Dynamic LoRA Routing (`Phase 9A/9B`):** Serves both `rag-sft` (FP8 base) and `rag-dpo` (dynamic rank-16 Punica LoRA adapter) concurrently from a single vLLM instance, enabling zero-downtime A/B evaluation and routing via `LLM_PROVIDER=vllm`.
- **Automatic Prefix Caching (`Experiment 1`):** Achieves a **`4.17x` p50 TTFT speedup** (`154.4 ms → 37.0 ms`, `4.34x` mean) with **`95.7%`** warm prompt-token cache hit rate, exact client-to-server Prometheus reconciliation (`27,392 / 40,533` = `67.6%`), and verified **`0`-token cross-adapter KV isolation** (`rag-dpo → rag-sft`).
- **Concurrency Scaling (`Experiment 2`):** Scales output throughput **`3.20x`** (`62.2 → 199.3 tok/s`) and request throughput **`3.32x`** (`1.11 → 3.69 req/s`) from concurrency `1 → 8` with **`0` preemptions** and `47.3%` peak KV cache utilization.
- **FP8 vs. 4-bit NF4 Accuracy Parity (`Experiment 3`, `n=95`):** Matches or exceeds Phase 8D 4-bit NF4 quality on both adapters (`rag-dpo`: `93.7%` strict grounding, `+1.1pp` gold recall, `+0.7pp` citation precision; `rag-sft`: `+2.1pp` strict grounding, `-2.2pp` false refusal), with `0.0%` `<think>` leakage and `0.0%` truncation in `27.0s` (`rag-sft`) and `29.9s` (`rag-dpo`).

---

## Hardware & Serving Configuration

| Component | Configuration |
|---|---|
| **GPU & Runtime** | NVIDIA GeForce RTX 5070 Ti (`15.92 GiB` VRAM, Blackwell `sm_120`, WSL2 Docker GPU passthrough) |
| **Inference Engine** | `vllm/vllm-openai:latest` (v0.34.0 V1 engine, `ipc: host`, isolated `profiles: ["gpu"]` Compose sidecar) |
| **Quantization Kernel** | `CutlassFP8ScaledMMLinearKernel` (`CompressedTensorsW8A8Fp8`, `FP8_DYNAMIC` W8A8; `lm_head` retained in BF16) |
| **Attention & Sampling** | FlashAttention-2 + FlashInfer sampling |
| **Dynamic LoRA Backend** | `PunicaWrapperGPU` (`--enable-lora`, `--max-lora-rank 16`, `--served-model-name rag-sft`, `--lora-modules rag-dpo=/models/dpo_adapter`) |
| **VRAM & KV Budget** | `--gpu-memory-utilization 0.85` (`8.9 GiB` weights, `2.39 GiB` PagedAttention KV cache: `272` blocks / `17,408` tokens) |
| **Context & Caching** | `--max-model-len 4096`, `--enable-prefix-caching`, `--enable-prompt-tokens-details` |
| **Decoding & Reasoning** | `--reasoning-parser qwen3`, `--default-chat-template-kwargs '{"enable_thinking": false}'`, `--generation-config vllm`, `temperature=0.0` |
| **Persistent Caches** | Docker named volumes `vllm_cache` (`/root/.cache/vllm`) and `flashinfer_cache` (`/root/.cache/flashinfer`), `HF_HUB_OFFLINE=1` |

---

## Experiment 1 — Automatic Prefix Caching & LoRA KV Isolation

Evaluated on `rag-dpo` across `10` distinct FOMC stress-test contexts (`1` cold turn + `2` warm follow-up turns per context = `30` requests, `max_tokens=180`), where the static `RAG_SYSTEM_PROMPT` and `[1]..[5]` numbered source blocks precede the dynamic `Question:` suffix.

### Cold vs. Warm Prefix-Cache Latency (`rag-dpo`)

| Condition | Requests (`N`) | TTFT p50 (ms) | TTFT p95 (ms) | TTFT Mean (ms) | Mean Prompt Tokens | Mean Cached Tokens | Cache Hit Rate |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Cold** (1st turn per context) | 10 | 154.4 | 212.3 | 161.6 | 1,364.5 | 166.4 | 12.2% |
| **Warm** (follow-up turns on same context) | 20 | 37.0 | 40.0 | 37.2 | 1,344.4 | 1,286.4 | 95.7% |
| **Speedup (Cold / Warm)** | — | **4.17x** | **5.31x** | **4.34x** | — | — | **+83.5pp** |

- **Client-to-Server Prometheus Reconciliation:** Summing client-reported cached and prompt tokens across the 30 requests (`10 × 166.4 + 20 × 1,286.4 = 27,392` hits; `10 × 1,364.5 + 20 × 1,344.4 = 40,533` queries) matches the server-side Prometheus delta (`vllm:prefix_cache_hits_total / vllm:prefix_cache_queries_total`) **exactly**: **`27,392 / 40,533` (`67.6%` aggregate)**. Notice that even Cold requests reuse the shared `RAG_SYSTEM_PROMPT` prefix (`166.4 / 1,364.5` = `12.2%`) after the first request populates it.
- **Cross-Adapter LoRA KV Isolation Probe:** Re-sending warmed context `eval_stress_test_0005` (`1,401` prompt tokens) from `rag-dpo` to `rag-sft` recorded **`0 / 1,401` cached tokens (`0.0%`)** and **`TTFT = 150.8 ms`** (full cold prefill). Keying prefix-cache blocks by LoRA adapter ID is required for mathematical correctness: because LoRA modifies the `Q/K/V` projections in every transformer layer, reusing `rag-dpo`'s KV tensors for `rag-sft` would silently corrupt attention outputs.

---

## Experiment 2 — Concurrency Scaling (`1 → 4 → 8`)

Evaluated on `rag-dpo` with `24` requests per concurrency level (`max_tokens=180`), sampling `/metrics` continuously for peak KV cache utilization and preemption counts.

| Conc | Req/s | Out tok/s | Tot tok/s | TTFT p50 / p95 (ms) | TPOT p50 / p95 (ms) | ITL p50 / p99 (ms) | E2E p50 / p95 (ms) | Peak KV | Preemptions | Cache Hit Rate |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **1** | 1.11 | 62.2 | 1,560.1 | 153.9 / 158.6 | 14.0 / 14.1 | 14.0 / 15.2 | 675.1 / 1,743.4 | 7.1% | 0 | 29.3% |
| **4** | 3.06 | 138.9 | 4,299.4 | 193.7 / 524.9 | 21.4 / 26.2 | 14.6 / 128.4 | 1,122.4 / 1,875.9 | 23.9% | 0 | 13.3% |
| **8** | 3.69 | 199.3 | 5,123.5 | 201.4 / 1,041.0 | 34.5 / 39.1 | 16.0 / 177.2 | 1,770.2 / 3,062.2 | 47.3% | 0 | 12.4% |

### Systems Analysis

1. **Throughput Scaling & Memory Headroom:** Continuous batching scales output throughput **`3.20x`** (`62.2 → 199.3 tok/s`), total throughput **`3.28x`** (`1,560.1 → 5,123.5 tok/s`), and request rate **`3.32x`** (`1.11 → 3.69 req/s`) from concurrency `1 → 8`. Peak KV cache utilization reaches only **`47.3%`** (`8,233` of `17,408` token slots) with **`0` preemptions**, confirming comfortable memory headroom on 16 GB VRAM for concurrent RAG workloads.
2. **Prefill–Decode Interference (`ITL p99` vs. `ITL p50` / `TPOT`):** Median inter-token latency (`ITL p50`) remains nearly flat across all concurrency levels (`14.0 ms → 14.6 ms → 16.0 ms`), showing that batched decode steps stay memory-bandwidth-bound with minimal per-token overhead. However, **`ITL p99` jumps from `15.2 ms → 128.4 ms → 177.2 ms`** because incoming ~1,350-token RAG prefills preempt the GPU compute units mid-decode. Aggregate `TPOT` (`14.0 → 21.4 → 34.5 ms`) smooths over these stalls, which is why tracking `ITL p99` is critical for streaming UX SLOs. At higher production scale, this tail jitter is tuned by tightening vLLM's `--max-num-batched-tokens` chunked-prefill budget or adopting disaggregated prefill/decode serving.
3. **Experimental Hygiene Disclosure:** At `Conc=1`, the prefix cache hit rate was **`29.3%`** (vs. `13.3%` at `Conc=4` and `12.4%` at `Conc=8`, which only hit the shared system prompt) because the `Conc=1` request slice (`0..23`) overlapped the `10` contexts already warmed during Experiment 1. This lowered `Conc=1` *mean* TTFT (`129.4 ms`), while *median* TTFT (`153.9 ms`) still reflected cold prefill on the remaining uncached contexts. Both client-side and Prometheus-reported hit rates matched identically across all three levels (`29.3%`, `13.3%`, `12.4%`).

---

## Experiment 3 — Offline FP8 + Dynamic LoRA Accuracy Parity (`n=95`)

Evaluated on the full FOMC stress-test benchmark (`n=95`: `50` refusal traps, `45` answerable queries; `concurrency=4`, `max_tokens=320`, `temperature=0.0`) and compared directly against the Phase 8D 4-bit NF4 reference (`training/artifacts/phase_8d_metrics.json`).

| Metric | `rag-sft` (FP8) | `rag-sft` (8D NF4) | `rag-sft` Δ | `rag-dpo` (FP8) | `rag-dpo` (8D NF4) | `rag-dpo` Δ |
|---|---:|---:|---:|---:|---:|---:|
| **Strict grounding pass** | **93.7%** | 91.6% | **+2.1pp** | **93.7%** | 93.7% | 0.0pp |
| **Refusal recall** | **100.0%** | 100.0% | 0.0pp | **100.0%** | 100.0% | 0.0pp |
| **Refusal precision** | **100.0%** | 98.0% | **+2.0pp** | **98.0%** | 98.0% | 0.0pp |
| **Refusal F1** | **100.0%** | 99.0% | **+1.0pp** | **99.0%** | 99.0% | 0.0pp |
| **Failure-to-refuse** *(lower is better)* | **0.0%** | 0.0% | 0.0pp | **0.0%** | 0.0% | 0.0pp |
| **False refusal** *(lower is better)* | **0.0%** | 2.2% | **-2.2pp** | **2.2%** | 2.2% | 0.0pp |
| **Exact refusal prefix** | **100.0%** | — | — | **100.0%** | — | — |
| **Gold recall** | **93.3%** | 91.1% | **+2.2pp** | **94.4%** | 93.3% | **+1.1pp** |
| **Citation precision** | **94.4%** | 93.3% | **+1.1pp** | **94.8%** | 94.1% | **+0.7pp** |
| **`<think>` leakage** | **0.0%** | 0.0% | 0.0pp | **0.0%** | 0.0% | 0.0pp |
| **Truncation rate** | **0.0%** | 0.0% | 0.0pp | **0.0%** | 0.0% | 0.0pp |
| **Median output tokens** | 38 | 38 | 0 | 39 | 38 | +1 |
| **Wall-clock time (`n=95`)** | **27.0s** | — | — | **29.9s** | — | — |

### Why Offline FP8 Matches or Outperforms 4-bit NF4

- **Higher Numerical Precision (8-bit vs. 4-bit):** `FP8_DYNAMIC` (E4M3 weights with dynamic per-token FP8 activations via `CutlassFP8ScaledMMLinearKernel`) retains 8 bits per weight rather than 4-bit NormalFloat, reducing quantization noise in the attention projections and MLP layers that govern fine-grained citation selection and refusal calibration.
- **Unquantized `lm_head`:** Explicitly excluding `lm_head` (`ignore=["lm_head"]`) keeps final vocabulary logit projection in full BF16, avoiding greedy-decoding token flips on tightly calibrated citation brackets (`[1]`–`[5]`) and the exact refusal prefix.
- **Throughput Advantage:** Running all `95` stress-test items at `concurrency=4` completed in `27.0s` (`rag-sft`) and `29.9s` (`rag-dpo`) — over an order of magnitude faster than sequential NF4 Hugging Face evaluation.

---

## Reproduction Commands

```bash
# 1. Offline FP8 W8A8 quantization of the merged SFT checkpoint (~27s)
cd training
env -u VIRTUAL_ENV uv run --with llmcompressor python scripts/quantize_fp8.py \
  --input-dir outputs/sft_merged \
  --output-dir outputs/sft_merged_fp8

# 2. Launch PostgreSQL, Phoenix, rag-api (routed to vLLM), and the GPU vLLM sidecar
cd ..
LLM_PROVIDER=vllm docker compose --profile gpu up -d --build

# 3. Flush KV cache before measuring cold TTFT (prevents warm carry-over)
docker compose --profile gpu restart vllm

# 4. Run Gate 3 benchmark suite (Experiments 1, 2, and 3)
cd training
env -u VIRTUAL_ENV uv run python scripts/benchmark_vllm.py \
  --base-url http://127.0.0.1:8001 \
  --model rag-dpo \
  --base-served-model rag-sft \
  --data-path data/eval_stress_test.jsonl \
  --output artifacts/phase_9c_vllm_benchmark.json
```
