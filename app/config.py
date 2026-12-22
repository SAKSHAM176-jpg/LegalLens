"""Application settings, loaded once from environment variables / .env."""
from functools import lru_cache
from pathlib import Path

from pydantic import SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=BASE_DIR / ".env", env_file_encoding="utf-8", env_ignore_empty=True, extra="ignore")

    # Groq (SecretStr stops keys from showing up in logs or tracebacks)
    groq_api_key: SecretStr = SecretStr("")
    groq_model: str = "openai/gpt-oss-120b"
    groq_rewrite_model: str = "openai/gpt-oss-20b"
    groq_reasoning_effort: str = "low"  # "none" omits it, for models without this parameter
    groq_timeout_seconds: float = 45.0
    groq_max_output_tokens: int = 2000

    # Qdrant. Empty URL = on-disk local mode, for development only.
    qdrant_url: str = ""
    qdrant_api_key: SecretStr = SecretStr("")
    qdrant_local_path: str = "qdrant_local"
    collection_name: str = "legallens_documents"

    # Models
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_dim: int = 384
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    # Storage
    database_url: str = "sqlite:///./legallens.db"
    upload_dir: str = "uploads"
    max_upload_mb: int = 20
    max_pages: int = 500
    allowed_hosts: str = "localhost,127.0.0.1,testserver"  # add your domain when deploying

    # Chunking (characters). MiniLM truncates input at 256 tokens, so keep chunks small.
    chunk_size: int = 900
    chunk_overlap: int = 150

    # Retrieval
    top_k: int = 5
    candidate_k: int = 20
    similarity_threshold: float = 0.30  # cosine, dense search
    rerank_threshold: float = 0.05  # sigmoid of cross-encoder score
    rerank_enabled: bool = True
    query_rewrite_enabled: bool = True
    max_context_chars: int = 9000  # about 2,300 tokens; free Groq tiers are small

    @model_validator(mode="after")
    def check_chunking(self):
        if not 0 <= self.chunk_overlap < self.chunk_size // 2:
            raise ValueError("CHUNK_OVERLAP must be >= 0 and less than half of CHUNK_SIZE")
        return self

    def _resolve(self, value: str) -> Path:
        path = Path(value)
        return path if path.is_absolute() else BASE_DIR / path

    @property
    def upload_path(self) -> Path:
        return self._resolve(self.upload_dir)

    @property
    def database_path(self) -> Path:
        prefix = "sqlite:///"
        if not self.database_url.startswith(prefix):
            raise ValueError("Only sqlite:/// database URLs are supported")
        return self._resolve(self.database_url[len(prefix):])

    @property
    def qdrant_path(self) -> Path:
        return self._resolve(self.qdrant_local_path)


@lru_cache
def get_settings() -> Settings:
    return Settings()
