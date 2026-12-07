import os
from pathlib import Path

from dotenv import load_dotenv

# Automatically locate the .env file at the project root
ROOT_DIR = Path(__file__).resolve().parent.parent.parent.parent
load_dotenv(dotenv_path=ROOT_DIR / ".env")


def get_env_int(key: str, default: int) -> int:
    val = os.getenv(key)
    if not val or val.strip().lower() in ("none", ""):
        return default
    return int(val)


def get_env_float(key: str, default: float) -> float:
    val = os.getenv(key)
    if not val or val.strip().lower() in ("none", ""):
        return default
    return float(val)


class Settings:
    APP_NAME: str = "Enterprise Document Intelligence RAG"
    APP_VERSION: str = "0.1.0"

    # Security Configuration
    API_KEY: str = os.getenv("API_KEY")
    CORS_ORIGINS: list[str] = [
        origin.strip()
        for origin in os.getenv(
            "CORS_ORIGINS",
            "http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000,http://127.0.0.1:3000",
        ).split(",")
        if origin.strip()
    ]

    # Database Configuration
    DATABASE_URL: str = os.getenv("DATABASE_URL")
    if not DATABASE_URL:
        raise ValueError("DATABASE_URL environment variable is not set")

    # Ollama Configuration
    OLLAMA_HOST: str = os.getenv("OLLAMA_HOST", "http://localhost:11434")

    # RAG Configuration
    EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "bge-small-en-v1.5")
    EMBEDDING_TOKENIZER_ID: str = os.getenv("EMBEDDING_TOKENIZER_ID", "BAAI/bge-small-en-v1.5")
    EMBEDDING_DIMENSION: int = int(os.getenv("EMBEDDING_DIMENSION", "384"))

    # Chunking Strategy
    CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "512"))
    CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "50"))

    # Ranking and Retrieval
    RERANK_TOP_N: int = int(os.getenv("RERANK_TOP_N", "5"))
    SENTENCE_WINDOW_SIZE: int = int(os.getenv("SENTENCE_WINDOW_SIZE", "3"))
    RERANKER_MODEL: str = os.getenv("RERANKER_MODEL", "BAAI/bge-reranker-base")
    TOP_K_RETRIEVAL: int = int(os.getenv("TOP_K_RETRIEVAL", "25"))

    # Generation LLM Configuration
    LLM_MODEL: str = os.getenv("LLM_MODEL", "qwen3:8b")
    LLM_TOKENIZER_ID: str = os.getenv("LLM_TOKENIZER_ID", "Qwen/Qwen3-8B")
    LLM_TEMPERATURE: float = float(os.getenv("LLM_TEMPERATURE", "0.1"))
    LLM_ENABLE_THINKING: bool = os.getenv("LLM_ENABLE_THINKING", "true").lower() in (
        "true",
        "1",
        "yes",
    )

    # LLM Provider Routing (`vllm`, `gemini`, or `ollama`; unset = auto-detect)
    LLM_PROVIDER: str | None = os.getenv("LLM_PROVIDER") or None

    # vLLM Configuration
    VLLM_BASE_URL: str = os.getenv("VLLM_BASE_URL", "http://127.0.0.1:8001/v1")
    VLLM_MODEL: str = os.getenv("VLLM_MODEL", "rag-dpo")
    VLLM_API_KEY: str = os.getenv("VLLM_API_KEY", "EMPTY")
    VLLM_TEMPERATURE: float = get_env_float("VLLM_TEMPERATURE", 0.0)
    VLLM_MAX_TOKENS: int = get_env_int("VLLM_MAX_TOKENS", 320)
    VLLM_CONTEXT_WINDOW: int = get_env_int("VLLM_CONTEXT_WINDOW", 4096)

    # File Upload Constraints
    MAX_FILE_SIZE_BYTES: int = int(os.getenv("MAX_FILE_SIZE_BYTES", str(50 * 1024 * 1024)))  # 50MB

    # Telemetry (Arize Phoenix / OpenTelemetry)
    ENABLE_TELEMETRY: bool = os.getenv("ENABLE_TELEMETRY", "true").lower() in ("true", "1", "yes")
    PHOENIX_COLLECTOR_ENDPOINT: str = os.getenv(
        "PHOENIX_COLLECTOR_ENDPOINT", "http://localhost:6006/v1/traces"
    )

    # Async Ingestion (GCS & Cloud Pub/Sub)
    GCP_PROJECT_ID: str = os.getenv("GCP_PROJECT_ID", "")
    GCS_BUCKET_NAME: str = os.getenv("GCS_BUCKET_NAME", "")
    PUBSUB_TOPIC_ID: str = os.getenv("PUBSUB_TOPIC_ID", "")
    STORAGE_BACKEND: str = os.getenv("STORAGE_BACKEND", "")
    LOCAL_STAGING_DIR: str = os.getenv("LOCAL_STAGING_DIR", "")
    WORKER_OIDC_AUDIENCE: str = os.getenv("WORKER_OIDC_AUDIENCE", "")


settings = Settings()
