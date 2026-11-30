"""The one integration test (strategy v2): a real pgvector Postgres, migrated; ingest + hybrid search."""

from __future__ import annotations

from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import create_engine
from testcontainers.community.postgres import PostgresContainer

from sk_ai_rag import db
from sk_ai_rag.ingest import service
from sk_ai_rag.ingest.embed import HashEmbedder
from sk_ai_rag.search.repository import hybrid

pytestmark = pytest.mark.integration
ROOT = Path(__file__).resolve().parents[2]


def test_ingest_and_hybrid_search() -> None:
    with PostgresContainer(
        "pgvector/pgvector:pg18",
        username="test",
        password="test-only",
        dbname="rag",
        driver="psycopg",
    ) as pg:
        engine = create_engine(pg.get_connection_url())
        config = Config(str(ROOT / "alembic.ini"))
        config.attributes["configure_logger"] = False
        with engine.begin() as connection:
            config.attributes["connection"] = connection
            command.upgrade(config, "head")
        db.configure(engine)
        embedder = HashEmbedder(1024)
        doc = service.create_document("policy.md", "policy.md")
        pages = [
            "Customers may request a refund within 30 days of purchase.",
            "Shipping takes five days.",
        ]
        assert service.ingest(doc.id, pages, embedder, size=300, overlap=0) == 2
        query = "refund within 30 days"
        hits = hybrid(query, embedder.embed([query], input_type="query")[0], top_k=1)
        assert hits[0].page == 1
        engine.dispose()
