# Architecture Decision Records (ADRs)

## ADR-001: Monorepo Separation (`backend/` vs `frontend/`)
* **Date:** 2026-06-19
* **Status:** Accepted
* **Context:** Project will eventually include a React SPA alongside the Python API.
* **Decision:** Establish `backend/` and `frontend/` as top-level directories immediately, even though frontend is empty.
* **Consequences:** Prevents `.venv` and `node_modules` dependency clashing and signals full-stack system awareness from Day 1.

## ADR-002: LlamaIndex over LangChain
* **Date:** 2026-06-19
* **Status:** Accepted
* **Context:** Required an orchestration framework for document ingestion and retrieval.
* **Decision:** Use LlamaIndex.
* **Alternatives:** LangChain or LangGraph.
* **Consequences:** Avoided "framework soup." LlamaIndex provides superior native abstractions for a pure RAG data pipeline. Agentic state-machines (LangGraph) were deemed out of scope.

## ADR-003: PostgreSQL + pgvector
* **Date:** 2026-06-19
* **Status:** Accepted
* **Context:** Needed a vector database for embedding storage.
* **Decision:** PostgreSQL with the `pgvector` extension via local Docker.
* **Alternatives:** SaaS vector databases (Pinecone, Weaviate).
* **Consequences:** Single database architecture, guarantees ACID compliance, supports hybrid search (BM25 + dense), and keeps local development cost at $0.

## ADR-004: Package Management via `uv`
* **Date:** 2026-06-19
* **Status:** Accepted
* **Context:** Needed a deterministic, fast Python 3.12 environment manager.
* **Decision:** Use `uv` with `pyproject.toml` and `uv.lock`.
* **Alternatives:** `poetry` (slower, heavier) or standard `pip` (less reproducible).
* **Consequences:** Achieved sub-second dependency resolution and strict lockfile determinism, matching modern CI/CD standards.

## ADR-005: CPU-Only PyTorch for Local Development
* **Date:** 2026-06-19
* **Status:** Accepted
* **Context:** The local machine's RTX 5070 Ti (Blackwell sm_120 architecture) is not yet supported by stable PyTorch CUDA wheels, causing kernel execution errors.
* **Decision:** Fall back to CPU-only execution for `sentence-transformers` rather than debugging nightly PyTorch builds.
* **Consequences:** Embedding generation is slightly slower, but completely unblocks Project 1 development. The GPU is reserved for running Ollama LLMs, where VRAM acceleration is actually mission-critical.

## ADR-006: AI Boundary Mocking for Unit Tests
* **Date:** 2026-06-21
* **Status:** Accepted
* **Context:** Adding `pytest` coverage for the `/documents/upload` API endpoint.
* **Decision:** Use `unittest.mock` to intercept and mock the `IngestionService` during API route testing.
* **Consequences:** Prevents `pytest` from invoking CPU-heavy embedding models or establishing database connections during standard CI/CD runs. Ensures the test suite executes in milliseconds while still validating HTTP boundaries, Pydantic schemas, and error handling.

## ADR-007: Content-Based Deduplication (SHA-256)
* **Date:** 2026-06-21
* **Status:** Accepted
* **Context:** Preventing duplicate embeddings from polluting the vector database and degrading retrieval quality.
* **Decision:** Implemented a SHA-256 hashing mechanism on the raw incoming file bytes.
* **Consequences:** Eliminates redundant compute costs and prevents identical documents (even if renamed) from being embedded twice. Required adding a relational `documents` tracking table alongside the `pgvector` nodes.

## ADR-008: Overriding LLM Refine Prompts
* **Date:** 2026-06-28
* **Status:** Accepted
* **Context:** LlamaIndex automatically chunks large context retrievals and uses a "compact and refine" strategy if the retrieved nodes exceed the LLM's context window.
* **Decision:** Explicitly override both `text_qa_template` and `refine_template` with custom, strict enterprise prompts.
* **Consequences:** Prevents the framework from falling back to generic default prompts during multi-chunk refinement, guaranteeing the LLM strictly adheres to "only answer from context" rules across all pagination loops.

## ADR-009: Asymmetric Embedding Query Instructions
* **Date:** 2026-07-05
* **Status:** Accepted
* **Context:** The `BAAI/bge-small-en-v1.5` model requires specific instruction prefixes for query embeddings to maintain high cosine similarity scores during retrieval.
* **Decision:** Hardcode the `query_instruction` parameter directly into the `HuggingFaceEmbedding` initialization.
* **Consequences:** Ensures accurate chunk retrieval without permanently appending the prompt to the stored document vectors.

## ADR-010: Native Transformers for Exact Token Telemetry
* **Date:** 2026-07-05
* **Status:** Accepted
* **Context:** Required accurate token counting for LLMOps telemetry. Proxy tokenizers like `tiktoken` can notably miscalculate open-source model chunk boundaries.
* **Decision:** Import `AutoTokenizer` directly from the Hugging Face `transformers` library, utilizing the exact vocabularies of the BGE and Qwen models.
* **Consequences:** Provides 100% precise token usage logging for both embeddings and generations without relying on inaccurate OpenAI approximations.

## ADR-011: LLM Environment Splitting (Factory Pattern)
* **Date:** 2026-07-26
* **Status:** Accepted
* **Context:** Ollama runs locally but cannot run inside a standard serverless Cloud Run container.
* **Decision:** Implement an LLMFactory that dynamically instantiates Ollama if running locally, or an env-configured Gemini model (selected via `LLM_MODEL`, defaulting to `gemini-3.5-flash-lite` on Cloud Run) if a GEMINI_API_KEY (mapped from Secret Manager) is detected.
* **Consequences:** Achieved parity between a $0 local dev environment and a high-availability, high-speed cloud runtime without modifying core retrieval logic.

## ADR-012: Zero-Trust Database Networking
* **Date:** 2026-07-26
* **Status:** Accepted
* **Context:** The PostgreSQL database containing raw enterprise documents needed to be secured against public internet exposure.
* **Decision:** Provision Cloud SQL strictly with a private IP utilizing VPC Peering. Cloud Run traffic is routed via a Serverless Subnet using Direct VPC Egress (PRIVATE_RANGES_ONLY).
* **Consequences:** The database is invisible to the public internet. Required advanced Terraform orchestration to handle eventual consistency locks during teardown.

## ADR-013: Decoupled CI/CD Pipelines
* **Date:** 2026-07-26
* **Status:** Accepted
* **Context:** Needed automated deployment checks without losing manual control over infrastructure costs.
* **Decision:** Split GitHub Actions into three distinct workflows: PR Validation (automated lint/test/plan), Docker Publish (automated build/push on merge), and Ops Infrastructure Control (manual workflow_dispatch for Terraform apply/destroy).
* **Consequences:** Ensures code quality on every PR while preventing accidental automated scaling or unapproved cloud billing events. The manual `Ops: Manual Infra Control` (`apply`) workflow now runs `terraform apply` followed by `gcloud run deploy :latest`, while `docker_publish.yml` remains build-and-push only.

## ADR-014: Quantitative RAG Triad Evaluation & OpenTelemetry Tracing
* **Date:** 2026-11-10
* **Status:** Accepted
* **Context:** The initial evaluation suite (`test_rag_evaluation.py`) relies on a 3-question `GOLDEN_DATASET` evaluated by a binary `PASS/FAIL` LLM judge, while telemetry (`ADR-010`) only captures coarse token counters. A binary pass/fail grade cannot isolate whether retrieval failed to surface relevant chunks or generation suffered from parametric hallucination, nor can it quantify marginal improvements from reranking or model fine-tuning.
* **Decision:** Replace binary judge evaluations with continuous **RAG Triad** scoring (**Context Precision**, **Context Recall**, **Faithfulness**, and **Answer Relevance**) using **Ragas** across an expanded 40+ synthetic golden evaluation set, and instrument full execution spans via **Arize Phoenix (OpenTelemetry)**.
* **Alternatives:** Custom binary LLM-as-a-judge heuristics (lacks multi-variable granularity) or proprietary SaaS platforms like LangSmith (introduces commercial vendor lock-in and external data egress).
* **Consequences:** Provides reproducible numerical baselines to validate each architectural transition (Baseline → Reranker → SFT → DPO) while maintaining an open-source, self-hostable telemetry stack.

## ADR-015: Asynchronous Event-Driven Ingestion via GCS & Cloud Pub/Sub Push
* **Date:** 2026-11-10
* **Status:** Accepted
* **Context:** The synchronous `POST /documents/upload` endpoint performs PyMuPDF text parsing, chunking, and CPU-bound embedding generation within the client HTTP request lifecycle. Processing large multi-page enterprise documents blocks API worker threads, risks Cloud Run HTTP 504 gateway timeouts, and drops jobs if transient database connection drops occur.
* **Decision:** Decouple document upload from document ingestion using **Google Cloud Storage (GCS)** staging and **Cloud Pub/Sub Push Subscriptions** with a Dead-Letter Queue (DLQ). The upload endpoint computes the SHA-256 digest (`ADR-007`), stages the binary to GCS, writes a `PENDING` record to PostgreSQL, publishes a message to Pub/Sub, and immediately returns `202 Accepted`. A dedicated push endpoint (`POST /documents/worker`) consumes the event, executes the ingestion pipeline, and updates document state to `READY` or `FAILED`.
* **Alternatives:** FastAPI `BackgroundTasks` (unreliable under serverless scale-down because Cloud Run throttles CPU after request termination) or Celery + Redis (requires provisioning always-on infrastructure, violating serverless scale-to-zero objectives).
* **Consequences:** Ensures sub-second client response times, offloads CPU-heavy extraction to managed background execution, enables automated exponential backoff retries with DLQ isolation, and guarantees idempotency through content-addressable SHA-256 digests. The `POST /documents/worker` endpoint is protected by OIDC JWT validation (`WORKER_OIDC_AUDIENCE`), and synchronous (`def`) route handlers keep CPU-bound embeddings from blocking FastAPI's event loop.

## ADR-016: Two-Stage Retrieval with Sentence-Window Parsing & Cross-Encoder Reranking
* **Date:** 2026-11-10
* **Status:** Accepted
* **Context:** The baseline retrieval strategy uses flat 512-token chunks (`SentenceSplitter`) and retrieves `TOP_K_RETRIEVAL = 5` via hybrid dense + BM25 search (`alpha = 0.7`). Large fixed chunks dilute specific facts across bi-encoder vector projections (`bge-small-en-v1.5`), while small fixed chunks sever essential surrounding context. Furthermore, bi-encoders evaluate query-document similarity via decoupled dot products, which miss token-level interactions.
* **Decision:** Transition to a two-stage retrieval pipeline in LlamaIndex (`ADR-002`):
  1. Parse documents using `SentenceWindowNodeParser`, embedding granular single sentences for high-precision semantic matching while preserving a ±3 sentence window in metadata.
  2. Broaden initial hybrid retrieval to `similarity_top_k = 25`, expand surrounding context using `MetadataReplacementPostProcessor`, and execute a second-stage **Cross-Encoder Reranker** (`SentenceTransformerRerank` using `BAAI/bge-reranker-base`) to score joint query-document representations and prune candidates down to the Top-5 nodes.
* **Alternatives:** Increasing top-k retrieval without reranking (pollutes the prompt with low-similarity distractors and induces token bloat).
* **Consequences:** Substantially elevates Context Recall and Precision without overflowing the downstream generator's context window. Increases second-stage compute latency, which is compensated for by higher synthesis quality.
* **Observed Outcome:** Gate 1 Ragas benchmarking recorded gains of +5.0% to +7.4% across all metrics (see `docs/benchmarks/gate_1_reranker.md`). Co-hosting both BGE models on CPU required a `4096Mi` Cloud Run memory allocation.

## ADR-017: Isolated CUDA Training Workspace vs. CPU-Only API Runtime
* **Date:** 2026-11-10
* **Status:** Accepted
* **Context:** `ADR-005` pins PyTorch to the `pytorch-cpu` wheel index in `pyproject.toml` to maintain a lightweight Cloud Run deployment and sidestep local driver/kernel constraints. However, fine-tuning and alignment (QLoRA, SFT, DPO) require GPU-accelerated libraries including `torch` (CUDA), `trl`, `peft`, `bitsandbytes`, and `accelerate`.
* **Decision:** Isolate all model post-training and dataset generation scripts into a distinct top-level `training/` workspace with an independent `pyproject.toml` and lockfile, completely separate from the production `backend/` runtime.
* **Alternatives:** Incorporating training packages into the root environment (bloats the production container image by >8GB and breaks CPU-only CI pipelines in GitHub Actions).
* **Consequences:** Preserves minimal, sub-second deployable container artifacts for the serving runtime while providing an unconstrained CUDA environment for distributed or spot-instance training runs.
* **Observed Outcome:** The `training/` workspace was verified natively on the RTX 5070 Ti (Blackwell `sm_120`) with PyTorch 2.15+cu132, `transformers 5.24`, `trl 1.18`, `peft 0.22`, and `bitsandbytes 0.50.2`, keeping `backend/` CPU-only and CI untouched.

## ADR-018: Parameter-Efficient Post-Training via QLoRA (SFT) & Direct Preference Optimization (DPO)
* **Date:** 2026-11-10
* **Status:** Accepted
* **Context:** The system currently relies on prompt engineering (`RAG_SYSTEM_TEMPLATE`, `ADR-008`) to constrain the LLM to context-only synthesis and strict citations. In production testing, general-purpose instruction models frequently fail to output standardized citation keys, struggle to filter irrelevant distractor chunks, and hallucinate answers to unanswerable queries rather than executing structured refusals.
* **Decision:** Implement a two-stage parameter-efficient post-training workflow targeting the base Qwen 8B model:
  1. **Supervised Fine-Tuning (`SFTTrainer` + QLoRA, $r=16, \alpha=32$):** Train on RAG triplets to enforce inline numbered `[1]`–`[5]` citations, the exact refusal prefix (`"I cannot answer this based on the provided documents."`), `enable_thinking=False`, completion-only loss masking (`completion_only_loss=True`), and 7-module attention+MLP LoRA (`r=16, alpha=32`, `lr=1.5e-4`, 591 train / 117 val rows, best checkpoint at step 60 / epoch 1.62 with `eval_loss=0.3638`, `7.11 GB` peak VRAM).
  2. **Direct Preference Optimization (`DPOTrainer`, $\beta=0.1$):** Align the adapter using pairwise preference data—rewarding answers strictly grounded in retrieved evidence and penalizing parametric knowledge leakage and over-extrapolation. The Stage 1 adapter is first merged to CPU `bfloat16` (`outputs/sft_merged`) so `DPOTrainer` runs with `ref_model=None` and exact $\pi_{\text{ref}} = \pi_{\text{SFT}}$ in `8.05 GB` peak VRAM (`beta=0.1`, `lr=1.5e-5`, 398 train / 80 val pairs, 2 epochs / 50 steps, `eval_rewards/accuracies=1.0`, `eval_rewards/margins=+0.5801`, stable `eval_logps/chosen=-34.43`).
* **Alternatives:** Full-parameter fine-tuning (prohibitive compute cost and adapter portability overhead) or Reinforcement Learning from Human Feedback via PPO (requires unstable dual-model actor-critic loops and reward model hosting).
* **Consequences:** Produces a portable (~60MB) adapter exhibiting high Faithfulness and reliable citation compliance, eliminating reliance on brittle system prompt instructions.
* **Observed Outcome:** Gate 2 3-way ablation on 175 unseen items (`95` FOMC stress-test + `80` held-out Transformer paper) returned **`PROMOTE SFT+DPO`** (`docs/benchmarks/gate_2_post_training_ablation.md`).
  * `Base → SFT+DPO` raised end-to-end pass from `66.9% → 90.3%` (`+23.4 pts`, paired McNemar `p < 0.0001`), cut failure-to-refuse from `41.4% → 1.4%` (`100%` refusal accuracy on all 50 FOMC traps), raised attempted-answer faithfulness (`92.4% → 98.0%`) and semantic citation alignment (`86.7% → 98.0%`), and shortened median output from `49 → 38` tokens with `0%` `<think>` leakage.
  * Stage 1 SFT captured most of the gain (SFT ceiling effect), while Stage 2 DPO provided non-regressive directional polish (notably `+8 pts` strict grounding on FOMC `multi_source_synthesis`, `76% → 84%`); remaining trade-offs are a `3.8%` false-refusal rate and multi-source synthesis completeness (`60%` held-out / `80%` stress-test), motivating on-policy DPO mining in v2.

## ADR-019: High-Throughput Inference via vLLM with Automatic Prefix Caching & Dynamic LoRA
* **Date:** 2026-11-10
* **Status:** Accepted
* **Context:** Serving the fine-tuned adapter under concurrent enterprise load requires high GPU throughput. Standard Hugging Face inference loops suffer from KV-cache memory fragmentation and lack continuous batching. Furthermore, multi-turn RAG queries repeatedly transmit invariant system instructions (`RAG_SYSTEM_TEMPLATE`) and shared document chunks, incurring redundant prefill computations.
* **Decision:** Deploy **vLLM** as an OpenAI-compatible inference service with `--enable-lora` and `--enable-prefix-caching`, updating `LLMService` (`ADR-011`) to route requests to this endpoint. Prompts are formatted such that static system directives and retrieved chunks precede dynamic user queries, ensuring shared token sequences match the prefix cache.
* **Alternatives:** Hugging Face text-generation-inference (TGI) or merging weights for Ollama (GGUF formats lack flexible runtime switching between departmental LoRA adapters on a single base model).
* **Consequences:** PagedAttention prevents KV-cache fragmentation during high concurrency, while Automatic Prefix Caching reduces Time-To-First-Token (TTFT) by reusing precomputed KV blocks for overlapping context windows. Because the Stage 2 `dpo_adapter` is trained on top of the merged Stage 1 SFT weights (`outputs/sft_merged`), Phase 9 vLLM serving will load either the fully merged `outputs/sft_dpo_merged` checkpoint or `outputs/sft_merged` + `outputs/dpo_adapter` (not raw `Qwen/Qwen3-8B` + `dpo_adapter`).
* **Observed Outcome:** Implemented and verified in Phase 9 via `ADR-022` and Gate 3 benchmarking (`docs/benchmarks/gate_3_vllm_serving.md`): `4.17x` p50 TTFT prefix-cache speedup (`154.4 ms → 37.0 ms`), `3.20x` output throughput scaling (`1 → 8` concurrency, `0` preemptions), verified `0`-token cross-adapter KV isolation, and exact-or-better FP8 vs. 4-bit NF4 accuracy parity on `n=95`.

## ADR-020: Server-Sent Events (SSE) over WebSockets for Token Streaming & Citations
* **Date:** 2026-11-10
* **Status:** Accepted
* **Context:** The API returns a monolithic `QueryResponse` JSON object only after full sequence generation completes, creating 2–5 seconds of perceived user latency. The React single-page application (`frontend/`) requires immediate visual confirmation of retrieval and incremental text generation.
* **Decision:** Expose a `POST /query/stream` endpoint using FastAPI's `StreamingResponse` configured for **Server-Sent Events (`text/event-stream`)**. The stream transmits an initial `citations` event containing reranked source nodes immediately following retrieval, followed by incremental `token` text deltas, concluding with a `telemetry` event.
* **Alternatives:** WebSockets (introduces stateful connection management, complicates horizontal autoscaling on serverless infrastructure, and introduces unnecessary bi-directional protocol overhead for what is strictly a server-to-client stream).
* **Consequences:** Reduces perceived end-user latency to the initial Time-To-First-Token (<500ms) while keeping API endpoints stateless and fully compatible with Cloud Run load balancers and reverse proxies.
* **Observed Outcome:** Implemented and verified in Phase 10 (`frontend/` + `POST /query/stream` + `frontend/nginx.conf`):
  * **Custom `fetch` + `ReadableStream` + `AbortController` SSE client (`frontend/src/lib/sse.ts`):** Chosen over native `EventSource` because `EventSource` cannot send `POST` JSON request bodies or `X-API-Key` authentication headers; the custom parser buffers arbitrary TCP chunk boundaries cleanly and supports mid-stream decode cancellation via `AbortController`.
  * **Unbuffered Nginx reverse proxy (`frontend/nginx.conf`):** Configured `/api/` with `proxy_buffering off`, `X-Accel-Buffering: no`, and dynamic Docker DNS `resolver 127.0.0.11 valid=10s` to stream tokens immediately without buffering and eliminate stale-IP `502 Bad Gateway` errors after `rag-api` container restarts.
  * **Live UI hardening surfaced during end-to-end testing:** Added exact-tokenizer context-window packing (`VLLM_CONTEXT_WINDOW - VLLM_MAX_TOKENS - 96`) to prevent `4097 > 4096` overflows on bullet-heavy PDFs, exposed `GET /documents` with pre-retrieval `document_ids` `pgvector` metadata filtering for scoped chat, and set `id_=document_id` on `LlamaDocument` so LlamaIndex's `node_to_metadata_dict()` does not overwrite `metadata_->>'document_id'`.

## ADR-021: Offline-Baked Models & Tokenizers for Deterministic Cloud Run Cold Starts
* **Date:** 2026-11-21
* **Status:** Accepted
* **Context:** Cloud Run cold starts triggered Hugging Face Hub network calls to resolve embedding/reranker models and tokenizers, and the OpenTelemetry stack attempted telemetry export to localhost, intermittently exceeding the 4-minute startup probe timeout.
* **Decision:** Bake `BAAI/bge-small-en-v1.5`, `BAAI/bge-reranker-base`, and the `Qwen/Qwen3-8B` tokenizer into `/app/models/` during the Docker build. At runtime, set `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, and `ENABLE_TELEMETRY=false`, and enable `startup_cpu_boost = true` on Cloud Run.
* **Consequences:** Eliminates external model/tokenizer resolution and localhost telemetry attempts during cold starts, guaranteeing startup completes within the 4-minute probe window.

## ADR-022: Offline FP8 W8A8 Quantization, Isolated GPU Sidecar & Explicit Grounded Chat Pipeline for vLLM Serving
* **Date:** 2026-12-06
* **Status:** Accepted
* **Context:** Implementing `ADR-019` on a single 16 GB consumer GPU (RTX 5070 Ti, `15.92 GiB`, Blackwell `sm_120`) while preserving the lightweight CPU-only Cloud Run image (`ADR-005`, `ADR-017`) and exact training-time prompt/decoding parity (`ADR-018`) surfaced four concrete systems-engineering constraints:
  1. Loading the `15.27 GB` BF16 `outputs/sft_merged` checkpoint onto a `15.92 GiB` GPU for online quantization risks load-time OOM and leaves insufficient VRAM for PagedAttention KV cache.
  2. Serving both `rag-sft` and `rag-dpo` for live A/B comparison on a single GPU cannot duplicate full model weights.
  3. Bundling CUDA/vLLM dependencies into the root `Dockerfile` would break CPU-only Cloud Run deployments and GitHub Actions CI.
  4. LlamaIndex's `RetrieverQueryEngine` wraps retrieved nodes in multi-turn refine templates (`ADR-008`) that break static-before-dynamic prefix ordering and diverge from the `[system, user]` `[1]..[5]` prompt schema used during SFT/DPO training, while the standard LlamaIndex `OpenAI` client rejects non-OpenAI model names like `rag-dpo` and Qwen3's default `generation_config.json` overrides greedy sampling.
* **Decision:** Adopt four coordinated Phase 9 serving mechanisms:
  1. **Offline `FP8_DYNAMIC` Quantization (`training/scripts/quantize_fp8.py`):** Pre-quantize `outputs/sft_merged` on CPU via `llmcompressor` (`QuantizationModifier(targets="Linear", scheme="FP8_DYNAMIC", ignore=["lm_head"])`), retaining `lm_head` in BF16 and executing via vLLM's `CutlassFP8ScaledMMLinearKernel` (`CompressedTensorsW8A8Fp8`).
  2. **Dynamic Punica LoRA Serving:** Serve the FP8 base checkpoint as `rag-sft` and mount `outputs/dpo_adapter` dynamically via `--enable-lora --lora-modules rag-dpo=/models/dpo_adapter --max-lora-rank 16` (`PunicaWrapperGPU`), enabling per-request model routing (`VLLM_MODEL=rag-dpo` or `rag-sft`) on one GPU with LoRA-keyed KV-cache isolation.
  3. **Isolated Compose GPU Sidecar (`docker-compose.yaml`):** Run `vllm/vllm-openai:latest` under `profiles: ["gpu"]` with `ipc: host`, persistent `vllm_cache` and `flashinfer_cache` volumes, read-only model mounts, `HF_HUB_OFFLINE=1`, and internal Docker DNS routing (`rag-api -> http://vllm:8000/v1`), while forwarding `API_KEY=${API_KEY}` and `LLM_PROVIDER=${LLM_PROVIDER:-}` to `rag-api` without altering the CPU-only `Dockerfile`.
  4. **Explicit Grounded Chat Pipeline via `OpenAILike`:** Replace `RetrieverQueryEngine` with an explicit `retrieve -> postprocess -> build_grounded_messages() -> llm.chat()` flow in `backend/app/rag/retrieval.py` (`RAG_SYSTEM_PROMPT -> [1]..[5] sources -> Question:`), routed through `LLMService` (`vllm | gemini | ollama`) using LlamaIndex's `OpenAILike` client with `temperature=0.0`, `enable_thinking=False` (client `extra_body` + server `--default-chat-template-kwargs`), `--generation-config vllm`, `--reasoning-parser qwen3`, and structured `cached_prompt_tokens` telemetry extracted from `usage.prompt_tokens_details.cached_tokens`.
* **Alternatives:**
  * *vLLM online `--quantization fp8`:* Loads full BF16 weights before casting, risking load-time OOM on 16 GB GPUs.
  * *4-bit NF4 / AWQ:* Lower weight precision (4-bit vs. 8-bit) and slower dequantization kernels on Blackwell FP8 Tensor Cores.
  * *Merging DPO weights (`sft_dpo_merged`) or running two vLLM containers:* Eliminates single-GPU live A/B serving between `rag-sft` and `rag-dpo` or doubles VRAM requirements.
  * *Bundling vLLM/CUDA in root `Dockerfile`:* Bloats the Cloud Run image by >8 GB and breaks CPU-only CI.
  * *LlamaIndex `RetrieverQueryEngine` + standard `OpenAI` client:* Breaks prefix-cache alignment, diverges from training prompts, and fails model-name validation on custom served model IDs (`rag-dpo`).
* **Consequences:** Keeps Cloud Run and CI 100% CPU-only and backward compatible (unset `LLM_PROVIDER` still auto-detects `gemini` or `ollama`), guarantees deterministic greedy RAG synthesis with exact training-serving prompt parity, and unlocks 95%+ warm prefix-cache reuse and real-time `cached_prompt_tokens` observability.
* **Observed Outcome:** Gate 3 benchmarking (`docs/benchmarks/gate_3_vllm_serving.md`, `training/artifacts/phase_9c_vllm_benchmark.json`) verified `15.27 GB → 8.80 GB` (`1.73x`) offline FP8 compression in `27.1s`, `2.39 GiB` (`17,408` tokens) PagedAttention KV cache, `4.17x` p50 TTFT prefix-cache speedup (`154.4 ms → 37.0 ms`), `3.20x` output throughput scaling (`62.2 → 199.3 tok/s` at concurrency 8, `0` preemptions), `0`-token cross-adapter KV isolation, and exact-or-better FP8 vs. 4-bit NF4 accuracy parity on `n=95` (`rag-dpo`: `93.7%` strict grounding, `+1.1pp` gold recall, `+0.7pp` citation precision; `rag-sft`: `+2.1pp` strict grounding, `-2.2pp` false refusal).