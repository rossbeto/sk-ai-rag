"""Ingest one document: pages → chunks → embeddings → rows; the document ends ``ready`` or ``failed``."""

from __future__ import annotations

import uuid

import structlog
from sqlalchemy import delete, update

from sk_ai_rag import db
from sk_ai_rag.ingest.chunker import chunk_pages
from sk_ai_rag.ingest.embed import Embedder
from sk_ai_rag.models import Chunk, Document

BATCH = 64


def create_document(title: str, source: str) -> Document:
    with db.transaction() as session:
        document = Document(title=title, source=source)
        session.add(document)
    return document


def ingest(
    document_id: uuid.UUID, pages: list[str], embedder: Embedder, *, size: int, overlap: int
) -> int:
    """Idempotent: re-ingesting replaces the document's chunks."""
    log = structlog.get_logger().bind(document_id=str(document_id))
    try:
        pieces = list(chunk_pages(pages, size=size, overlap=overlap))
        vectors: list[list[float]] = []
        for start in range(0, len(pieces), BATCH):
            batch = pieces[start : start + BATCH]
            vectors += embedder.embed([p.text for p in batch], input_type="document")
        with db.transaction() as session:
            session.execute(delete(Chunk).where(Chunk.document_id == document_id))
            session.add_all(
                Chunk(document_id=document_id, seq=i, page=p.page, text=p.text, embedding=v)
                for i, (p, v) in enumerate(zip(pieces, vectors, strict=True))
            )
            session.execute(
                update(Document)
                .where(Document.id == document_id)
                .values(status="ready", chunks_count=len(pieces), error="")
            )
    except Exception as exc:
        log.exception("ingest.failed")
        with db.transaction() as session:
            session.execute(
                update(Document)
                .where(Document.id == document_id)
                .values(status="failed", error=str(exc)[:2000])
            )
        raise
    log.info("ingest.done", chunks=len(pieces))
    return len(pieces)
