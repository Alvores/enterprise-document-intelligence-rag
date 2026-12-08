import os

from llama_index.llms.gemini import Gemini
from llama_index.llms.ollama import Ollama
from llama_index.llms.openai_like import OpenAILike

from backend.app.core.config import settings
from backend.app.core.logging import logger

VALID_PROVIDERS = ("vllm", "gemini", "ollama")


class LLMService:
    """Manages generative LLM instances across vLLM, Gemini, and Ollama environments."""

    def __init__(self):
        self.model_name = settings.LLM_MODEL
        self.temperature = settings.LLM_TEMPERATURE
        self._llm = None

    @property
    def provider(self) -> str | None:
        raw = (settings.LLM_PROVIDER or "").strip().lower()
        return raw or None

    @property
    def llm(self):
        if self._llm is None:
            provider = self.provider
            if provider is None:
                # Auto-detect: Gemini when a key is present, otherwise Ollama.
                provider = "gemini" if os.getenv("GEMINI_API_KEY") else "ollama"

            if provider == "vllm":
                self._llm = self._build_vllm()
            elif provider == "gemini":
                self._llm = self._build_gemini()
            elif provider == "ollama":
                self._llm = self._build_ollama()
            else:
                raise ValueError(
                    f"Unsupported LLM_PROVIDER={provider!r}. "
                    f"Valid providers: {', '.join(VALID_PROVIDERS)}"
                )
        return self._llm

    def _build_vllm(self):
        logger.info(
            "Initializing vLLM OpenAI-compatible client...",
            extra={"model": settings.VLLM_MODEL, "base_url": settings.VLLM_BASE_URL},
        )
        return OpenAILike(
            model=settings.VLLM_MODEL,
            api_base=settings.VLLM_BASE_URL,
            api_key=settings.VLLM_API_KEY,
            is_chat_model=True,
            is_function_calling_model=False,
            context_window=settings.VLLM_CONTEXT_WINDOW,
            max_tokens=settings.VLLM_MAX_TOKENS,
            temperature=settings.VLLM_TEMPERATURE,
            # LlamaIndex OpenAI._get_model_kwargs() preserves stream_options when
            # stream=True (stream_chat/astream_chat) and strips it on non-streaming
            # chat()/complete() calls so vLLM returns final usage/cached_tokens safely.
            additional_kwargs={
                "extra_body": {"chat_template_kwargs": {"enable_thinking": False}},
                "stream_options": {"include_usage": True},
            },
        )

    def _build_gemini(self):
        model_id = (
            self.model_name
            if self.model_name.startswith("models/")
            else f"models/{self.model_name}"
        )
        logger.info(
            "Initializing Gemini Generative Model for Cloud Runtime...",
            extra={"model": model_id},
        )
        return Gemini(
            model=model_id,
            api_key=os.getenv("GEMINI_API_KEY"),
            temperature=self.temperature,
        )

    def _build_ollama(self):
        logger.info(
            "Initializing Ollama Generative Model for Local Runtime...",
            extra={"model": self.model_name, "host": settings.OLLAMA_HOST},
        )
        return Ollama(
            model=self.model_name,
            base_url=settings.OLLAMA_HOST,
            temperature=self.temperature,
            request_timeout=300.0,
            thinking=settings.LLM_ENABLE_THINKING,
        )


llm_service = LLMService()
