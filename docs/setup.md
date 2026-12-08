# Setup & Deployment Guide

> *Commands target Linux, macOS, and Windows WSL2.*

This guide covers local full-stack execution (CPU/Ollama or Gemini), local GPU serving with vLLM (FP8 + dynamic LoRA), post-training workflows, and GCP Cloud Run deployment via Terraform.

---

## 0. Data Retrievl
This project was test using attention is all you need. You can fetch this by using:
curl -L -o data/attention_is_all_you_need.pdf https://arxiv.org/pdf/1706.03762.pdf

## 1. Prerequisites

| Requirement | Purpose |
|-------------|---------|
| **Docker Engine / Docker Desktop + Docker Compose v2** | Runs PostgreSQL + `pgvector`, Arize Phoenix, FastAPI (`rag-api`), React/Nginx (`rag-frontend`), and optional vLLM (`rag-vllm`). |
| **`uv` + Python 3.12** | Local backend CLI scripts (`init_db.py`), tests, linting, and isolated `training/` workspace. |
| **Ollama** *(optional, Mode A local LLM)* | Local CPU/GPU LLM inference (`qwen3:8b`) when not using Gemini or vLLM. |
| **NVIDIA Driver + NVIDIA Container Toolkit** *(optional, Mode B & `training/`)* | GPU passthrough for the `profiles: ["gpu"]` vLLM sidecar and QLoRA post-training (tested on RTX 5070 Ti 16 GB, Blackwell `sm_120`). |
| **Node.js 22 + npm** *(optional)* | Only needed for standalone Vite hot-reload development (`frontend/`). Docker builds the production frontend bundle automatically. |
| **Terraform 1.10+ & `gcloud` CLI** *(optional)* | Required only for GCP Cloud Run + Cloud SQL + Pub/Sub provisioning. |

---

## 2. Environment Configuration

Copy the template environment file at the repository root and populate the required values:

```bash
cp .env.example .env
```

Edit `.env` and set at minimum:

```dotenv
POSTGRES_PASSWORD=change-me-strong-password
API_KEY=change-me-api-key
CORS_ORIGINS=http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000,http://127.0.0.1:3000
```

Optional LLM provider configuration:

- **Auto-detect (default when `LLM_PROVIDER` is blank):** Uses Gemini when `GEMINI_API_KEY` is set, otherwise falls back to local Ollama (`OLLAMA_HOST`, `LLM_MODEL=qwen3:8b`).
- **Explicit override:** Set `LLM_PROVIDER` to `vllm`, `gemini`, or `ollama`.
- **GCP Secret Manager uploads (`infra/scripts/load_secrets.sh`):** Also reads `LLM_API_KEY` from `.env` and maps it into GCP Secret Manager for Cloud Run.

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

---

## 3. Mode A — Local Full Stack (CPU / Ollama or Gemini + React UI)

If using local Ollama, ensure the model is pulled on the host first:

```bash
ollama pull qwen3:8b
```

Start PostgreSQL (`pgvector`), Arize Phoenix, the FastAPI backend, and the React/Nginx workbench:

```bash
docker compose up -d --build
```

Services exposed by default:

| Service | Container | URL |
|---------|-----------|-----|
| **React/Nginx Workbench** | `rag-frontend` | `http://localhost:3000` |
| **FastAPI Backend & OpenAPI** | `rag-api` | `http://localhost:8000` (`/docs`) |
| **Arize Phoenix Tracing UI** | `rag-phoenix` | `http://localhost:6006` |
| **PostgreSQL 16 + `pgvector`** | `rag-postgres` | `localhost:5432` |

### Initialize Database Schema (if needed)

The API initializes core tables on startup, and you can also explicitly initialize/verify the `pgvector` extension and tables from the host:

```bash
uv sync
uv run python backend/scripts/init_db.py
```

### Optional Host-Native Development Loop

To iterate with live reload on the API and Vite frontend while keeping Postgres and Phoenix in Docker:

```bash
# 1. Start backing services only
docker compose up -d db phoenix

# 2. Terminal A — FastAPI with auto-reload (http://localhost:8000)
uv run uvicorn backend.app.main:app --reload

# 3. Terminal B — Vite dev server (http://localhost:5173, proxies /api/* -> :8000)
cd frontend
npm install
npm run dev
```

See [`frontend/README.md`](../frontend/README.md) for frontend scripts (`typecheck`, `test`, `build`).

---

## 4. Mode B — Local GPU vLLM Serving (FP8 + Dynamic LoRA + React UI)

Requires an NVIDIA GPU with Docker GPU passthrough (`nvidia-smi` working inside containers) and the Phase 8 checkpoints (`training/outputs/sft_merged` and `training/outputs/dpo_adapter`).

### Step 1: Offline FP8 Quantization

Quantize the merged SFT checkpoint offline to `FP8_DYNAMIC` (`lm_head` kept in BF16; ~27s, `15.27 GB -> 8.80 GB`):

```bash
cd training
env -u VIRTUAL_ENV uv run --with llmcompressor python scripts/quantize_fp8.py \
  --input-dir outputs/sft_merged \
  --output-dir outputs/sft_merged_fp8
cd ..
```

### Step 2: Launch the Full Stack with the GPU vLLM Sidecar

```bash
LLM_PROVIDER=vllm docker compose --profile gpu up -d --build
```

This mounts `training/outputs/sft_merged_fp8` (served as `rag-sft`) and `training/outputs/dpo_adapter` (served dynamically as `rag-dpo`) into `rag-vllm` (`127.0.0.1:8001` on host, `http://vllm:8000/v1` over internal Docker DNS) with `--enable-prefix-caching` and `--enable-lora`.

### Step 3: Query via the Workbench or SSE `curl`

- **Browser UI:** Open `http://localhost:3000`, enter your `API_KEY` in the header bar, upload a PDF, and stream grounded answers with live citation cards and prefix-cache telemetry.
- **CLI SSE Stream:**

```bash
curl -N -sS -X POST http://localhost:8000/query/stream \
  -H "Content-Type: application/json" \
  -H "X-API-Key: ${API_KEY}" \
  -d '{"query": "What is scaled dot-product attention?"}'
```

### Step 4: Stop `vllm` to Free GPU VRAM

When you finish querying, stop just the GPU sidecar while leaving Postgres, Phoenix, API, and frontend intact (or run `docker compose --profile gpu down`):

```bash
docker compose --profile gpu stop vllm
```

---

## 5. Post-Training & Benchmarks (`training/`)

All CUDA training, dataset curation, and Gate 2 / Gate 3 evaluation scripts live in an isolated `uv` workspace (`training/`) so the production `backend/` runtime stays CPU-only.

See [`training/README.md`](../training/README.md) for the full pipeline:

- Environment verification (`scripts/check_gpu_env.py`)
- QLoRA SFT (`scripts/train_sft.py`) and adapter merging (`scripts/merge_adapter.py`)
- Direct Preference Optimization (`scripts/train_dpo.py`)
- Gate 2 3-way ablation (`scripts/run_eval_inference.py`, `scripts/score_eval.py`, `scripts/build_eval_report.py`)
- Gate 3 vLLM serving & FP8 parity benchmark (`scripts/benchmark_vllm.py`)

---

## 6. Cloud Deployment (GCP Cloud Run + Cloud SQL + Pub/Sub + Terraform)

> **Scope Note:** Cloud Run currently serves the CPU-only FastAPI backend (`Dockerfile`) backed by Private Cloud SQL (`pgvector`), Cloud Storage, and Pub/Sub push ingestion. The React/Nginx workbench (`frontend/`) is currently containerized for local Docker Compose; cloud frontend hosting (Cloud Run or GCS + Cloud CDN) is tracked in [`docs/roadmap.md`](./roadmap.md).

### One-Time GCP Bootstrap

1. Authenticate with GCP and select your project:

```bash
gcloud auth login
gcloud auth application-default login
gcloud config set project <YOUR_GCP_PROJECT_ID>
```

2. Review and run the bootstrap commands in [`infra/scripts/bootstrap_gcp.sh`](../infra/scripts/bootstrap_gcp.sh) (replace project ID, project number, GitHub username, and billing account placeholders). This provisions the Terraform GCS state bucket, Artifact Registry (`rag-platform-repo`), Workload Identity Federation (`github-actions-pool`), `tf-runner` / `docker-publisher` service accounts, Pub/Sub service identity, and permanent Secret Manager vaults (`RAG_API_KEY`, `LLM_API_KEY`).

3. Push your secrets from `.env` into GCP Secret Manager:

```bash
bash infra/scripts/load_secrets.sh
```

4. Copy `infra/terraform/terraform.tfvars.example` to `infra/terraform/terraform.tfvars` and set your project/region variables if running Terraform locally.

### Provision, Deploy, and Tear Down

**Option 1 — Local CLI / `Makefile`:**

```bash
# Preview Terraform changes
make plan

# Provision Terraform stack, build & push Docker image, deploy Cloud Run
make deploy
# (equivalent to: bash infra/scripts/deploy_stack.sh)

# Tear down all billable GCP resources (includes 60s retry for VPC IP release)
make destroy
# (equivalent to: bash infra/scripts/destroy_stack.sh)
```

**Option 2 — GitHub Actions (`Ops: Manual Infra Control`):**

- Merging to `main` automatically builds and pushes the `:latest` API image to Artifact Registry via `.github/workflows/docker_publish.yml` (without auto-provisioning cloud resources).
- To spin infrastructure up or down on demand, run **Actions → `Ops: Manual Infra Control`** (`.github/workflows/infra_control.yml`) with `action = apply` (runs `terraform apply` + `gcloud run deploy :latest`) or `action = destroy` (runs `terraform destroy` to halt billing).
