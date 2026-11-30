"""This service's settings: the shared AppSettings plus database, model and embedding values (per stage)."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import ClassVar, Literal, Self

from pydantic import Field, SecretStr, model_validator
from sqlalchemy import URL

from sk_ai_rag.config.base import AppSettings, env_file
from sk_ai_rag.llm.client import LlmConfig


class Settings(AppSettings):
    public_base_url: str = ""
    docs_enabled: bool = False
    db_host: str = "127.0.0.1"
    db_port: int = 12132
    db_name: str = "sk_ai_rag"
    db_user: str = "sk_ai_rag"
    db_password: SecretStr | None = None
    # The model is configuration (masterplan §2.5): change it here, never in code.
    llm_provider: Literal["anthropic", "bedrock"] = "anthropic"
    llm_model: str = "claude-opus-5-5"
    llm_effort: Literal["low", "medium", "high", "xhigh", "max"] = "medium"
    llm_max_tokens: int = Field(default=16000, ge=256)
    llm_mode: Literal["live", "recorded", "record"] = "live"
    llm_cassette_dir: Path = Path("tests/cassettes")
    llm_cassette: str = "demo"
    aws_region: str = "eu-north-1"
    anthropic_api_key: SecretStr | None = None
    embeddings: Literal["voyage", "local", "hash"] = "voyage"
    embedding_model: str = "voyage-3.5"
    embedding_dim: int = 1024
    voyage_api_key: SecretStr | None = None
    search_top_k: int = Field(default=8, ge=1, le=50)
    chunk_chars: int = Field(default=1200, ge=200)
    chunk_overlap: int = Field(default=150, ge=0)

    SECRET_FIELDS: ClassVar[tuple[str, ...]] = (
        "db_password",
        "anthropic_api_key",
        "voyage_api_key",
    )

    @model_validator(mode="after")
    def _invariants(self) -> Self:
        if self.is_deployed and not self.public_base_url.startswith("https://"):
            raise ValueError(f"PUBLIC_BASE_URL must be https in {self.app_env}")
        if self.app_env == "prod" and self.llm_mode != "live":
            raise ValueError("prod calls the real model: LLM_MODE must be live")
        if self.app_env == "prod" and self.embeddings == "hash":
            raise ValueError("the hashing embedder is for tests only")
        if self.chunk_overlap >= self.chunk_chars:
            raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_CHARS")
        return self

    def require_secrets(self) -> None:
        """Only the secrets this stage actually needs (recorded mode needs no key; bedrock never does)."""
        needed = ["db_password"]
        if self.llm_mode == "live" and self.llm_provider == "anthropic":
            needed.append("anthropic_api_key")
        if self.embeddings == "voyage":
            needed.append("voyage_api_key")
        missing = [name for name in needed if getattr(self, name) is None]
        if self.is_deployed and missing:
            raise RuntimeError(f"{self.app_env}: secrets not injected: {', '.join(missing)}")

    @property
    def llm(self) -> LlmConfig:
        return LlmConfig(
            model=self.llm_model,
            effort=self.llm_effort,
            max_tokens=self.llm_max_tokens,
            provider=self.llm_provider,
            mode=self.llm_mode,
            cassette_dir=self.llm_cassette_dir,
            cassette=self.llm_cassette,
            aws_region=self.aws_region,
        )

    @property
    def database_url(self) -> URL:
        return URL.create(
            "postgresql+psycopg",
            username=self.db_user,
            password=self.secret("db_password"),
            host=self.db_host,
            port=self.db_port,
            database=self.db_name,
        )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Settings for ``APP_ENV`` (default ``local``), read from ``config/<APP_ENV>.env``."""
    return Settings(_env_file=env_file(os.environ.get("APP_ENV", "local")))  # type: ignore[call-arg]
