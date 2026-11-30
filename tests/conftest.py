"""Shared fixtures: settings for tests (recorded model, hashing embedder), a client on a cassette."""

from __future__ import annotations

import os
from pathlib import Path

import anthropic
import pytest

os.environ.setdefault("APP_CONFIG_DIR", str(Path(__file__).resolve().parents[1] / "config"))

from sk_ai_rag.config.settings import Settings, get_settings
from sk_ai_rag.llm.client import LlmConfig, make_client

CASSETTES = Path(__file__).parent / "cassettes"


@pytest.fixture(autouse=True)
def _fresh_settings() -> None:
    get_settings.cache_clear()


@pytest.fixture
def settings() -> Settings:
    return Settings(
        app_env="local",
        log_format="console",
        docs_enabled=True,
        llm_mode="recorded",
        llm_cassette_dir=CASSETTES,
        embeddings="hash",
        llm_provider="anthropic",
    )


def cassette_client(name: str) -> tuple[anthropic.Anthropic, LlmConfig]:
    config = LlmConfig(mode="recorded", cassette_dir=CASSETTES, cassette=name)
    return make_client(config), config
