# Project Roadmap

## Phase 1: Foundation (Week 1)
- [x] Repository setup with monorepo structure
- [x] uv environment with pyproject.toml
- [x] PostgreSQL + pgvector (Docker container)
- [x] FastAPI application with health endpoints
- [x] Structured JSON logging
- [x] Database connection pool
- [x] Git workflow (feature branches → PR → merge)

## Phase 2: Document Ingestion (Week 2)
- [X] Ollama installation + qwen3:4b
- [X] PyMuPDF PDF text extraction
- [X] LlamaIndex IngestionPipeline (chunking + embeddings)
- [X] pgvector storage
- [X] POST /documents/upload endpoint
- [X] Error handling + logging

## Phase 3: Retrieval (Week 3)
- [X] Query embedding generation
- [X] pgvector similarity search
- [X] Hybrid search (BM25 + dense)
- [X] POST /query endpoint with citations

## Phase 4: Production Readiness (Week 4)
- [x] API Key Security Header Validation
- [x] Exact LLMOps Telemetry Logging (Hugging Face Native)
- [x] Golden dataset testing (pytest + LLM Judge)
- [x] Automated Database Init Script
- [x] Dockerfile + docker-compose containerization

## Phase 5: Cloud Deployment (Weeks 5-7)
- [x] Infrastructure as Code (Terraform) setup with remote GCS state
- [x] Provision private Cloud SQL (PostgreSQL 16) with VPC Peering
- [x] Push Docker container to Google Artifact Registry
- [x] Deploy API to Google Cloud Run (Serverless) with Direct VPC Egress
- [x] Configure GCP Secret Manager for Database URLs and API Keys
- [x] Implement LLM Factory for environment switching (env-configured Gemini model (default: gemini-3.5-flash-lite))
- [x] Implement GitHub Actions CI/CD (PR validation, auto-publish, manual infra control)

## v0.2.0 Expansion

### Phase 6: Evaluation & Tracing (ADR-014)
- [X] Replace binary LLM judge with continuous Ragas RAG Triad scoring
- [X] Expand golden dataset to 40+ synthetic questions
- [X] Instrument pipeline spans with Arize Phoenix (OpenTelemetry)
- [X] Establish retrieval/generation baseline for ablation gates

### Phase 7: Async Ingestion & Two-Stage Retrieval (ADR-015, ADR-016)
- [x] Stage uploads in GCS and return `202 Accepted`
- [x] Add Pub/Sub push worker with DLQ and `PENDING → READY/FAILED` state tracking
- [x] Replace flat chunking with `SentenceWindowNodeParser`
- [x] Add cross-encoder reranking (Top-25 → Top-5)
- [x] Cloud hardening: OIDC-authenticated worker endpoint, `GET /documents/{document_id}` polling, `4096Mi` Cloud Run memory + `startup_cpu_boost`, offline-baked models/tokenizers (`HF_HUB_OFFLINE=1`), Gate 1 Ragas benchmarking

### Phase 8: Post-Training (ADR-017, ADR-018)
- [x] Create isolated `training/` CUDA workspace
- [x] Curate RAG SFT dataset with relevant + distractor chunks
- [x] Run QLoRA SFT for citation formatting and distractor filtering
- [x] Run DPO alignment for grounded refusals and hallucination reduction
- [x] Run Gate 2 3-way ablation (Base vs. SFT vs. SFT+DPO) on 175 unseen items with paired McNemar/bootstrap stats (`PROMOTE SFT+DPO`)

### Phase 9: High-Throughput Serving (ADR-019, ADR-022)
- [x] Offline `FP8_DYNAMIC` quantization of `sft_merged` (`15.27 GB → 8.80 GB`, `lm_head` in BF16)
- [x] Deploy isolated GPU Compose vLLM sidecar (`profiles: ["gpu"]`) with PagedAttention and automatic prefix caching
- [x] Extend `LLMService` (`vllm` | `ollama` | `gemini`) and `RetrievalService` (`build_grounded_messages()` + `cached_prompt_tokens` telemetry)
- [x] Load the DPO LoRA adapter dynamically (`rag-sft` + `rag-dpo`) and run Gate 3 serving & accuracy-parity benchmarks (`PASS`)

### Phase 10: React SPA & SSE Frontend (ADR-020)
- [x] React 19 + Vite + TypeScript + Tailwind v4 SPA (`frontend/`)
- [x] PDF upload UI, `GET /documents` library auto-load, and pre-retrieval `document_ids` scoping
- [x] Chat interface with POST SSE token streaming (`citations → token* → telemetry`), `AbortController` stop-generation, and interactive citation cards
- [x] Containerized Docker Compose deployment via unbuffered Nginx `/api/` reverse proxy (`rag-frontend` on `:3000`; GCP Cloud Run/CDN frontend hosting tracked in post-v0.2.0 backlog)

## Post-v0.2.0 Polish & Future Extensions
- [ ] **CPU Reranker Latency & Embedding Singleton:** Optimize CPU reranker latency (`~5–7s` observed vs. `~200–570ms` warm vLLM TTFT) via `cpu = "4"` on Cloud Run, `TOP_K_RETRIEVAL` tuning, ONNX INT8 / MiniLM distillation, or GPU reranker co-location; share a single `HuggingFaceEmbedding` singleton across `IngestionService` and `RetrievalService`
- [ ] **Multi-Tenant Document Scoping:** Bind PDF uploads and pre-retrieval `pgvector` `document_ids` filters to authenticated user/tenant JWT claims instead of a shared global document pool
- [ ] **Document Lifecycle & Ingestion Guardrails:** Add `DELETE /documents/{id}` cascading to `pgvector` `delete_ref_doc()` and ingestion-time sub-splitting for oversized bullet/table chunks
- [ ] **Cloud Frontend Hosting:** Deploy the Nginx/React container to GCP Cloud Run or GCS + Cloud CDN behind HTTPS/IAP with Terraform-managed `CORS_ORIGINS`
- [ ] **Post-Training v2 & SDK Maintenance:** Mine on-policy SFT multi-source failures for DPO preference pairs, evaluate collision-resistant `[Source 1]` source tags for academic PDFs, and migrate deprecated `llama-index-llms-gemini` to `llama-index-llms-google-genai`