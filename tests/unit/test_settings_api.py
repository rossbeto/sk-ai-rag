from __future__ import annotations

from typing import Any

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from sk_ai_rag.api import routes
from sk_ai_rag.config.settings import Settings, get_settings
from sk_ai_rag.ingest.embed import HashEmbedder
from sk_ai_rag.main import create_app
from sk_ai_rag.search.repository import Hit
from tests.conftest import cassette_client


@pytest.mark.parametrize("env", ["local", "ci", "stg", "prod"])
def test_every_environment_file_loads(monkeypatch: pytest.MonkeyPatch, env: str) -> None:
    monkeypatch.setenv("APP_ENV", env)
    settings = get_settings()
    assert settings.app_env == env
    assert settings.llm.model == "claude-opus-5-5"
    assert (settings.llm_mode == "live") is (env in {"stg", "prod"})


def test_prod_rules() -> None:
    with pytest.raises(ValidationError, match="LLM_MODE"):
        Settings(app_env="prod", public_base_url="https://x", llm_mode="recorded")
    with pytest.raises(ValidationError, match="hashing"):
        Settings(app_env="prod", public_base_url="https://x", embeddings="hash")


def test_ask_over_http(settings: Settings, monkeypatch: pytest.MonkeyPatch) -> None:
    import uuid  # noqa: PLC0415

    hit = Hit(
        1,
        uuid.uuid4(),
        "policy.md",
        1,
        "Customers may request a refund within 30 days of purchase.",
    )
    monkeypatch.setattr(routes, "hybrid", lambda *_, **__: [hit])
    client, _ = cassette_client("demo")
    with TestClient(create_app(settings, client=client, embedder=HashEmbedder(1024))) as http:
        body: dict[str, Any] = http.post(
            "/api/v1/ask", json={"question": "Can I get a refund?"}
        ).json()
        assert body["citations"][0]["page"] == 1
        assert http.get("/healthz").json()["status"] == "ok"
        assert http.post("/api/v1/ask", json={"question": "x"}).status_code == 422
