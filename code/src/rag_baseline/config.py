from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class CorpusSource(BaseModel):
    path: Path
    id_prefix: str
    norm_name: str


class BaselineSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_ignore_empty=True,
        extra="ignore",
    )

    OPENROUTER_API_KEY: SecretStr | None = None
    OPENROUTER_BASE_URL: str = "https://openrouter.ai/api/v1"
    OPENROUTER_APP_NAME: str = "normative-agentic-rag-ufpi"
    OPENROUTER_HTTP_REFERER: str | None = None
    OPENROUTER_TIMEOUT_SECONDS: float = 30

    EMBEDDING_MODEL: str = "openai/text-embedding-3-small"
    EMBEDDING_BATCH_SIZE: int = 64

    LLM_MODEL: str = "qwen/qwen3-30b-a3b-instruct-2507"
    ROUTER_MODEL: str | None = None
    ROUTING_MODE: Literal["intent_v1", "adaptive_distribution_v2", "adaptive_llm_v2"] = "intent_v1"
    ROUTER_PROBE_TOP_K: int = Field(default=10, ge=1)
    ROUTER_DISTRIBUTION_THRESHOLD: float | None = Field(default=None, gt=0.5, le=1)
    LLM_TEMPERATURE: float = 0
    LLM_MAX_TOKENS: int = 800
    # Release v3.4 uses citation-anchored generation and the canonical corpus.
    GENERATION_MODE: Literal["free_text_v2", "cited_v3"] = "cited_v3"
    CORPUS_PROFILE: str = "duas-regulacoes-v4"

    RETRIEVAL_TOP_K: int = 5
    COMPARISON_PER_NORM_TOP_K: int = Field(default=10, ge=1)
    CALCULATION_RECOMPUTE: bool = True
    SPAN_CONTEXT_IN_PROMPT: bool = True
    SPAN_CONTEXT_IN_VERIFIER: bool = True
    DEDUP_SPAN_BLOCKS: bool = True
    INFER_CALCULATION: bool = True
    QUOTE_REATTRIBUTION: bool = True
    LLM_MODULO_VERIFIER: bool = False
    ENTAILMENT_RESCUE: bool = False
    QUESTION_PARTS: bool = False
    REPAIR_FEEDBACK: bool = False
    COMPLEMENT_PASS: bool = False
    COMPLEMENT_VETTING: bool = False
    COMPLEMENT_MAX_ADDED: int = 3
    COMPLEMENT_GROUNDED_RELEVANCE: bool = False
    RESCUE_CALCULATION: bool = False
    CALCULATION_PRECEDENCE: bool = False
    CHROMA_COLLECTION: str = "ufpi_graduacao_177_2012"
    CHROMA_PERSIST_DIR: Path = Path(".local/chroma")
    CORPUS_PATH: Path = Path("scripts/chunks_v2.json")
    CORPUS_ID_PREFIX: str = "ufpi-177-2012"
    CORPUS_NAME: str = "Resolução nº 177/2012 CEPEX/UFPI"
    CORPUS_SOURCES: tuple[CorpusSource, ...] = ()

    def api_key_value(self) -> str | None:
        return self.OPENROUTER_API_KEY.get_secret_value() if self.OPENROUTER_API_KEY else None
