"""The API process: ``uvicorn sk_ai_rag.main:create_app --factory``. Wiring only."""

from __future__ import annotations

import anthropic
from fastapi import FastAPI

from sk_ai_rag.api.routes import Deps, router
from sk_ai_rag.config.logging import configure_logging
from sk_ai_rag.config.settings import Settings, get_settings
from sk_ai_rag.ingest.embed import Embedder, make_embedder
from sk_ai_rag.llm.client import make_client


def create_app(
    settings: Settings | None = None,
    *,
    client: anthropic.Anthropic | None = None,
    embedder: Embedder | None = None,
) -> FastAPI:
    settings = settings or get_settings()
    settings.require_secrets()
    configure_logging(
        level=settings.log_level,
        fmt=settings.log_format,
        env=settings.app_env,
        service=settings.service_name,
        version=settings.version,
    )
    app = FastAPI(
        title=settings.service_name,
        version=settings.version,
        docs_url="/docs" if settings.docs_enabled else None,
        redoc_url=None,
        openapi_url="/openapi.json" if settings.docs_enabled else None,
    )
    app.state.deps = Deps(
        settings,
        client or make_client(settings.llm),
        embedder
        or make_embedder(settings.embeddings, settings.embedding_model, settings.embedding_dim),
    )
    app.include_router(router)
    return app
