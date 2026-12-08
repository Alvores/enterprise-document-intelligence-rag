# System Architecture: Enterprise Document Intelligence RAG

## Overview
A production-ready Retrieval-Augmented Generation (RAG) platform built with FastAPI, LlamaIndex, PostgreSQL/pgvector, and a 3-provider LLM serving layer (vLLM, Ollama, and Gemini). Designed for local-first development with a direct deployment path to GCP Cloud Run.

## Technology Stack
| Layer | Technology | Justification |
|-------|------------|---------------|
| **API** | FastAPI 0.116 | Modern, async-capable, automatic OpenAPI docs |
| **Frontend** | React 19 + Vite + TypeScript + Tailwind v4 + Nginx | Streaming RAG workbench using custom `fetch` + `ReadableStream` POST SSE client with `AbortController`, backed by an unbuffered `/api/` Nginx reverse proxy (`proxy_buffering off`, Docker DNS `resolver 127.0.0.11`) |
| **Security** | FastAPI Security | Native dependency injection for X-API-Key header validation; secrets vaulted in GCP |
| **RAG Core** | LlamaIndex 0.14 | Native structures for document retrieval |
| **Vector DB** | PostgreSQL 16 + pgvector | Enterprise-grade, ACID-compliant, private VPC IP, hybrid search ready via pgvector |
| **Embeddings** | BAAI/bge-small-en-v1.5 | High-performance open-source embedding model with asymmetric query instructions |
| **LLM (Serving / Dev / Cloud)** | 3-provider `LLMService` (`vllm` \| `ollama` \| `gemini`) | Explicit `LLM_PROVIDER` routing (`vllm` via `OpenAILike` -> `rag-dpo`/`rag-sft`, local `ollama` `qwen3:8b`, or Cloud Run `gemini`); unset auto-detects `gemini` when `GEMINI_API_KEY` is present, else `ollama` |
| **Telemetry** | Hugging Face Transformers + vLLM Usage | Native AutoTokenizers for 100% exact LLMOps token counting (`HF_HUB_OFFLINE=1` baked into `/app/models/`) plus structured `cached_prompt_tokens` prefix-cache telemetry extracted from vLLM responses |
| **Evaluation / Observability** | Ragas + Arize Phoenix (OpenTelemetry) | Continuous RAG Triad scoring and self-hosted span tracing instead of binary LLM-judge pass/fail |
| **Async Queue** | GCP Pub/Sub + Cloud Storage | Decouples PDF upload from ingestion; OIDC-authenticated Pub/Sub push (`POST /documents/worker`), 180s ack deadline, 5-attempt DLQ, and `GET /documents/{document_id}` polling |
| **Reranker** | BAAI/bge-reranker-base | Cross-encoder second stage prunes Top-25 hybrid hits to the highest-signal Top-5 |
| **Post-Training** | HF PEFT QLoRA + TRL (SFT/DPO) | Fine-tunes Qwen 8B for inline citations, distractor filtering, and grounded refusals |
| **Inference Server** | vLLM (`profiles: ["gpu"]` sidecar) | Offline `FP8_DYNAMIC` (`rag-sft`) + dynamic Punica LoRA (`rag-dpo`), PagedAttention, automatic prefix caching, container-to-container routing (`rag-api -> http://vllm:8000/v1`) |
| **CI/CD** | GitHub Actions | Automated uv linting, testing, and Artifact Registry publishing; manual `Ops: Manual Infra Control` (`apply`) runs Terraform + `gcloud run deploy :latest`, while PR merges (`docker_publish.yml`) build and push only |
| **Logging** | python-json-logger | Structured JSON logs natively parsed by OpenShift/GCP |
| **Infra Local** | Docker & Compose | Containerized for parity, internal DNS routing |
| **Infra Cloud** | Terraform & Cloud Run | Infrastructure as code, serverless auto-scaling, Direct VPC egress; `4096Mi` RAM, `startup_cpu_boost`, and `ENABLE_TELEMETRY=false` on Cloud Run |

## Data Flow

### Current (`v0.2.0`)
- **Document Library & Ingestion:** `GET /documents` auto-loads indexed documents into the React SPA; `PDF → GCS + Pub/Sub Push (or local staging) → PyMuPDF → Sentence-Window Nodes (id_=document_id) → BGE Embeddings → pgvector`
- **Query & Streaming Grounded Synthesis:** `Query + optional document_ids → Pre-Retrieval pgvector Metadata Filter → Hybrid Search (Top-25) → Window Expansion + Cross-Encoder Rerank (Top-5) → Exact-Tokenizer Context Packing (≤4096) → build_grounded_messages() (RAG_SYSTEM_PROMPT → [1]..[5] sources → Question:) → vLLM / Ollama / Gemini → POST /query/stream SSE (citations → token* → telemetry) → React SPA`

Static-before-dynamic prompt ordering (`RAG_SYSTEM_PROMPT` followed by `[1]..[5]` numbered source blocks before the dynamic `Question:` suffix) preserves exact training-serving parity and maximizes vLLM Automatic Prefix Caching hit rates (`95.7%` warm hits in Gate 3, up to `97%` in live workbench sessions).

## Status Tracker
- ✅ **Phase 1 (Foundation):** FastAPI, PostgreSQL, pgvector, Logging, Health endpoints
- ✅ **Phase 2 (Ingestion):** PDF upload, PyMuPDF parsing, LlamaIndex pipeline, pgvector persistence
- ✅ **Phase 3 (Retrieval):** Vector query, hybrid search (BM25), LLM synthesis
- ✅ **Phase 4 (Production Readiness):** Golden dataset testing, exact LLMOps telemetry, API Key security, Docker containerization 
- ✅ **Phase 5 (Cloud Deployment):** Serverless architecture via GCP Cloud Run, Private Cloud SQL, and Terraform IaC
- ✅ **v0.2.0 Phase 6 (Evaluation & Tracing):** Ragas RAG Triad metrics, expanded golden dataset, Arize Phoenix spans
- ✅ **v0.2.0 Phase 7 (Async Ingestion & Reranking):** GCS + Pub/Sub ingestion, sentence-window parsing, cross-encoder reranking
- ✅ **v0.2.0 Phase 8 (Post-Training):** Isolated CUDA workspace, synthetic RAG SFT + DPO datasets, QLoRA SFT + DPO alignment of Qwen3-8B, and Gate 2 3-way ablation (`PROMOTE SFT+DPO`)
- ✅ **v0.2.0 Phase 9 (Serving):** Offline `FP8_DYNAMIC` quantization (`15.27 GB → 8.80 GB`), isolated GPU Compose vLLM sidecar serving `rag-sft` + dynamic LoRA `rag-dpo`, 3-provider `LLMService`, prefix-cache-ordered `build_grounded_messages()`, `cached_prompt_tokens` telemetry, and Gate 3 serving benchmark (`PASS`)
- ✅ **v0.2.0 Phase 10 (Frontend):** React 19 + TypeScript SPA with POST SSE token streaming (`citations → token* → telemetry`), `AbortController` stop-generation, PDF upload & `GET /documents` library scoping, exact-tokenizer context packing, and containerized Nginx `/api/` reverse proxy

## Evaluation Benchmarks (Ablation Gates)
| Metric | Gate 0 (Baseline) | Gate 1 (Reranker) |
|--------|-------------------|-------------------|
| Context Precision | 0.7593 | 0.8235 |
| Context Recall | 0.9000 | 0.9500 |
| Faithfulness | 0.9079 | 0.9815 |
| Answer Relevancy | 0.8518 | 0.9182 |

Sources: [`docs/benchmarks/gate_0_baseline.md`](./benchmarks/gate_0_baseline.md), [`docs/benchmarks/gate_1_reranker.md`](./benchmarks/gate_1_reranker.md)

### Gate 2: Post-Training Ablation (175 Unseen Items — Base vs. SFT vs. SFT+DPO)

| Metric | Base (Qwen3-8B) | Stage 1 (SFT) | Stage 2 (SFT+DPO) |
|--------|-----------------|---------------|-------------------|
| End-to-End Pass | 0.6686 | 0.8971 | 0.9029 |
| Strict Grounding Pass | 0.6857 | 0.9029 | 0.9143 |
| Failure-to-Refuse Rate (lower is better) | 0.4143 | 0.0143 | 0.0143 |
| False-Refusal Rate (lower is better) | 0.0000 | 0.0381 | 0.0381 |
| Refusal F1 | 0.7387 | 0.9650 | 0.9650 |
| Faithfulness (Attempted Answers) | 0.9238 | 0.9802 | 0.9802 |
| Semantic Citation Alignment | 0.8667 | 0.9802 | 0.9802 |
| Key-Fact Recall (All Answerable) | 0.9143 | 0.8516 | 0.8500 |

Sources: [`docs/benchmarks/gate_2_post_training_ablation.md`](./benchmarks/gate_2_post_training_ablation.md), [`training/artifacts/phase_8d_metrics.json`](../training/artifacts/phase_8d_metrics.json)

### Gate 3: vLLM Production Serving & FP8 Accuracy Parity (RTX 5070 Ti 16 GB)

| Dimension | Metric | Result |
|-----------|--------|--------|
| **Offline FP8 Quantization** | `sft_merged` footprint (`lm_head` in BF16) | `15.27 GB → 8.80 GB` (`1.73x`, `27.1s`) |
| **Prefix Caching (`rag-dpo`)** | Cold → Warm TTFT p50 (`95.7%` warm cache hit) | `154.4 ms → 37.0 ms` (`4.17x` speedup) |
| **LoRA KV Isolation** | Cross-adapter `rag-dpo → rag-sft` cached tokens | `0 / 1,401` (`0.0%`, `TTFT=150.8 ms`) |
| **Concurrency Scaling (`1 → 8`)** | Output throughput / Peak KV / Preemptions | `62.2 → 199.3 tok/s` (`3.20x`) / `47.3%` / `0` |
| **FP8 vs. NF4 Parity (`n=95`)** | `rag-dpo` strict grounding / gold recall / citation prec. | `93.7%` (`0.0pp`) / `94.4%` (`+1.1pp`) / `94.8%` (`+0.7pp`) |

Sources: [`docs/benchmarks/gate_3_vllm_serving.md`](./benchmarks/gate_3_vllm_serving.md), [`training/artifacts/phase_9c_vllm_benchmark.json`](../training/artifacts/phase_9c_vllm_benchmark.json)

## See Also
- [Architecture Decision Records](./decisions.md)
- [Project Roadmap](./roadmap.md)
