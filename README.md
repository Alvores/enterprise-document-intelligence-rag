# Enterprise Document Intelligence RAG

A full-stack, grounded Retrieval-Augmented Generation platform combining hybrid `pgvector` + sentence-window cross-encoder reranking, QLoRA SFT + DPO post-trained Qwen3-8B, and offline FP8 vLLM serving with dynamic LoRA routing and automatic prefix caching. Built end-to-end with FastAPI SSE streaming, a React 19 + TypeScript workbench, Arize Phoenix OpenTelemetry tracing, and Terraform-managed GCP Cloud Run + Private Cloud SQL + Pub/Sub infrastructure.

## Live Workbench

![Enterprise Document Intelligence RAG Workbench](./docs/assets/workbench_overview.png)
*Scoped document retrieval, inline `[1]`–`[5]` citations, and `97%` live KV prefix-cache reuse streamed over `POST /query/stream` SSE.*

<details>
<summary>Expanded source citations &amp; cross-encoder scores</summary>

![Expanded Source Citations and Cross-Encoder Scores](./docs/assets/workbench_citations.png)

</details>

## Benchmark Highlights (Ablation Gates 1–3)

| Gate | Focus | Headline Result | Report |
|------|-------|-----------------|--------|
| **Gate 1** | Two-Stage Retrieval + Cross-Encoder Reranking | Context Precision `0.759 → 0.824`, Recall `0.900 → 0.950`, Faithfulness `0.908 → 0.982` | [Gate 1 Benchmark](./docs/benchmarks/gate_1_reranker.md) |
| **Gate 2** | QLoRA SFT + DPO Alignment (`n=175` unseen) | End-to-end pass `66.9% → 90.3%` (`p < 0.0001`), failure-to-refuse `41.4% → 1.4%`, faithfulness `98.0%` | [Gate 2 Benchmark](./docs/benchmarks/gate_2_post_training_ablation.md) |
| **Gate 3** | vLLM Offline FP8 + Dynamic LoRA Serving (16 GB GPU) | `4.17x` p50 TTFT prefix-cache speedup (`154.4 → 37.0 ms`), `3.20x` throughput at conc 8 (`0` preemptions), FP8 ≥ NF4 parity (`n=95`) | [Gate 3 Benchmark](./docs/benchmarks/gate_3_vllm_serving.md) |

## Quickstart (Docker Compose)

**Standard Local Stack (CPU / Ollama or Gemini + React UI):**

```bash
cp .env.example .env          # set POSTGRES_PASSWORD and API_KEY
docker compose up -d --build  # Workbench: http://localhost:3000 | API: :8000 | Phoenix: :6006
```

**Local GPU vLLM Stack (FP8 `rag-sft` + Dynamic LoRA `rag-dpo` + React UI):**

```bash
# 1. Quantize the merged SFT checkpoint offline to FP8_DYNAMIC (~27s, 15.27 GB -> 8.80 GB)
cd training
env -u VIRTUAL_ENV uv run --with llmcompressor python scripts/quantize_fp8.py \
  --input-dir outputs/sft_merged \
  --output-dir outputs/sft_merged_fp8
cd ..

# 2. Launch PostgreSQL, Phoenix, rag-api (routed to vLLM), React UI, and the GPU vLLM sidecar
LLM_PROVIDER=vllm docker compose --profile gpu up -d --build
```

See the full **[Setup & Deployment Guide](./docs/setup.md)** for prerequisites, environment variables (including `VLLM_*` options), host-native `uvicorn`/`vite` dev loops, Ollama setup, and GCP Terraform deployment.

## Known Trade-offs & Future Extensions

- **CPU Reranker Latency:** Co-hosting `bge-reranker-base` on CPU yields `~5–7s` retrieval latency versus `~200–570ms` warm vLLM TTFT; next steps are ONNX INT8 quantization, MiniLM distillation, or GPU reranker co-location alongside a shared `HuggingFaceEmbedding` singleton.
- **Multi-Tenant Document Scoping:** Current document selection filters a shared pool; production multi-tenancy would bind uploads and pre-retrieval `pgvector` filters to authenticated user/tenant JWT claims.
- **Document Lifecycle & Ingestion Guardrails:** Adding `DELETE /documents/{id}` cascading to `pgvector` `delete_ref_doc()` plus ingestion-time sub-splitting for oversized bullet/table chunks.
- **Cloud Frontend Hosting:** Deploying the Nginx/React container to Cloud Run or GCS + Cloud CDN behind HTTPS/IAP with Terraform-managed `CORS_ORIGINS`.
- **Post-Training v2 & SDK Maintenance:** Mining on-policy SFT multi-source failures for DPO preference pairs, evaluating collision-resistant `[Source 1]` tags for academic PDFs, and migrating `llama-index-llms-gemini` to `llama-index-llms-google-genai`.

## Documentation

- [Setup & Deployment Guide](./docs/setup.md)
- [System Architecture](./docs/architecture.md)
- [Architecture Decision Records (ADRs)](./docs/decisions.md)
- [Project Roadmap](./docs/roadmap.md)
- [Frontend Workbench README](./frontend/README.md)
- [Post-Training & Benchmarks README](./training/README.md)
- [Gate 1 Benchmark — Reranker](./docs/benchmarks/gate_1_reranker.md)
- [Gate 2 Benchmark — Post-Training Ablation](./docs/benchmarks/gate_2_post_training_ablation.md)
- [Gate 3 Benchmark — vLLM Serving & FP8 Parity](./docs/benchmarks/gate_3_vllm_serving.md)

## Swagger Docs

https://rag-platform-service-221633325725.us-central1.run.app/docs

> Note: Cloud Run is spun up on demand via Terraform (`Ops: Manual Infra Control`) to manage cloud costs, so the service may be down between deploys.

## Sample Data Attribution

The sample document used for development and testing in this repository is:
*Vaswani et al., "Attention Is All You Need" (2017) — https://arxiv.org/abs/1706.03762*
Used purely for educational and portfolio demonstration purposes.
