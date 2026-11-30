"""The database: one engine per process, short transactions."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

from sqlalchemy import Engine, create_engine, text
from sqlalchemy.orm import Session, sessionmaker

from sk_ai_rag.config.settings import get_settings

_engine: Engine | None = None
_sessions: sessionmaker[Session] | None = None


def configure(engine: Engine) -> None:
    global _engine, _sessions  # noqa: PLW0603 - the process-wide engine
    _engine = engine
    _sessions = sessionmaker(engine, expire_on_commit=False)


def _factory() -> sessionmaker[Session]:
    if _sessions is None:
        configure(create_engine(get_settings().database_url, pool_pre_ping=True))
    if _sessions is None:  # pragma: no cover - configure() sets it
        raise RuntimeError("the database is not configured")
    return _sessions


@contextmanager
def transaction() -> Iterator[Session]:
    with _factory().begin() as session:
        yield session


def ping() -> None:
    with transaction() as session:
        session.execute(text("SELECT 1"))
