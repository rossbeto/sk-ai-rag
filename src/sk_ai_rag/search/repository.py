"""Search over chunks in Postgres: cosine distance (pgvector) and ``ts_rank`` (full text)."""

from __future__ import annotations

import uuid
from dataclasses import dataclass

from sqlalchemy import func, select

from sk_ai_rag import db
from sk_ai_rag.models import Chunk, Document
from sk_ai_rag.search.rrf import fuse


@dataclass(frozen=True, slots=True)
class Hit:
    chunk_id: int
    document_id: uuid.UUID
    title: str
    page: int
    text: str


def vector_ids(embedding: list[float], limit: int) -> list[int]:
    query = select(Chunk.id).order_by(Chunk.embedding.cosine_distance(embedding)).limit(limit)
    with db.transaction() as session:
        return list(session.scalars(query))


def text_ids(question: str, limit: int) -> list[int]:
    ts_query = func.websearch_to_tsquery("english", question)
    query = (
        select(Chunk.id)
        .where(Chunk.tsv.op("@@")(ts_query))
        .order_by(func.ts_rank(Chunk.tsv, ts_query).desc())
        .limit(limit)
    )
    with db.transaction() as session:
        return list(session.scalars(query))


def hits(ids: list[int]) -> list[Hit]:
    if not ids:
        return []
    query = (
        select(Chunk, Document.title)
        .join(Document, Document.id == Chunk.document_id)
        .where(Chunk.id.in_(ids))
    )
    with db.transaction() as session:
        rows = {
            chunk.id: Hit(chunk.id, chunk.document_id, title, chunk.page, chunk.text)
            for chunk, title in session.execute(query)
        }
    return [rows[i] for i in ids if i in rows]


def hybrid(question: str, embedding: list[float], *, top_k: int) -> list[Hit]:
    pool = top_k * 3
    return hits(fuse([vector_ids(embedding, pool), text_ids(question, pool)], limit=top_k))
