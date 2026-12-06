# enterprise-document-intelligence-rag

## Sample Data Attribution
The sample document used for development and testing in this repository is:
*Vaswani et al., "Attention Is All You Need" (2017) - https://arxiv.org/abs/1706.03762*
Used purely for educational and portfolio demonstration purposes.

## Swagger Docs
https://rag-platform-service-221633325725.us-central1.run.app/docs

> Note: Cloud Run is spun up on demand via Terraform (`Ops: Manual Infra Control`) to manage cloud costs, so the service may be down between deploys.

## Benchmark Highlights (Ablation Gates)

| Gate | Focus | Headline Result | Report |
|------|-------|-----------------|--------|
| **Gate 1** | Two-Stage Retrieval + Cross-Encoder Reranking | Context Precision `0.759 → 0.824`, Recall `0.900 → 0.950`, Faithfulness `0.908 → 0.982` | [Gate 1 Benchmark](./docs/benchmarks/gate_1_reranker.md) |
| **Gate 2** | QLoRA SFT + DPO Alignment (`n=175` unseen) | End-to-end pass `66.9% → 90.3%` (`p < 0.0001`), failure-to-refuse `41.4% → 1.4%`, faithfulness `98.0%` | [Gate 2 Benchmark](./docs/benchmarks/gate_2_post_training_ablation.md) |
| **Gate 3** | vLLM Offline FP8 + Dynamic LoRA Serving (16 GB GPU) | `4.17x` p50 TTFT prefix-cache speedup (`154.4 → 37.0 ms`), `3.20x` throughput at conc 8 (`0` preemptions), FP8 ≥ NF4 parity (`n=95`) | [Gate 3 Benchmark](./docs/benchmarks/gate_3_vllm_serving.md) |

## Local GPU vLLM Quickstart

Requires an NVIDIA GPU (tested on RTX 5070 Ti 16 GB, Blackwell `sm_120`) with Docker GPU passthrough and the Phase 8 checkpoints (`training/outputs/sft_merged` and `training/outputs/dpo_adapter`).

```bash
# 1. Quantize the merged SFT checkpoint offline to FP8_DYNAMIC (~27s, 15.27 GB -> 8.80 GB)
cd training
env -u VIRTUAL_ENV uv run --with llmcompressor python scripts/quantize_fp8.py \
  --input-dir outputs/sft_merged \
  --output-dir outputs/sft_merged_fp8

# 2. Start PostgreSQL, Phoenix, rag-api (routed to vLLM), and the GPU vLLM sidecar
cd ..
LLM_PROVIDER=vllm docker compose --profile gpu up -d --build

# 3. Query the API (uses API_KEY from .env)
curl -sS -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -H "X-API-Key: ${API_KEY}" \
  -d '{"query": "What is scaled dot-product attention?"}'
```

### vLLM Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `LLM_PROVIDER` | *(unset: auto-detect `gemini` or `ollama`)* | Explicit provider override: `vllm`, `gemini`, or `ollama` |
| `VLLM_BASE_URL` | `http://127.0.0.1:8001/v1` (`http://vllm:8000/v1` in Compose) | OpenAI-compatible vLLM base URL |
| `VLLM_MODEL` | `rag-dpo` | Served model or dynamic LoRA adapter (`rag-dpo` or `rag-sft`) |
| `VLLM_API_KEY` | `EMPTY` | API key passed to the vLLM OpenAI-compatible endpoint |
| `VLLM_TEMPERATURE` | `0.0` | Greedy decoding temperature for deterministic grounded synthesis |
| `VLLM_MAX_TOKENS` | `320` | Max completion tokens per query |
| `VLLM_CONTEXT_WINDOW` | `4096` | Context window matching vLLM `--max-model-len` |

## Documentation
- [Architecture](./docs/architecture.md)
- [Project Roadmap](./docs/roadmap.md)
- [Architecture Decision Records](./docs/decisions.md) (including [ADR-022: vLLM FP8 & Dynamic LoRA Serving](./docs/decisions.md#adr-022-offline-fp8-w8a8-quantization-isolated-gpu-sidecar--explicit-grounded-chat-pipeline-for-vllm-serving))
- [Gate 1 Benchmark — Reranker](./docs/benchmarks/gate_1_reranker.md)
- [Gate 2 Benchmark — Post-Training Ablation](./docs/benchmarks/gate_2_post_training_ablation.md)
- [Gate 3 Benchmark — vLLM Serving & FP8 Parity](./docs/benchmarks/gate_3_vllm_serving.md)
