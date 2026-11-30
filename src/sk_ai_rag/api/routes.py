"""``/api/v1/documents`` (upload → background ingestion) and ``/api/v1/ask`` (JSON, or SSE with ``stream=true``)."""

from __future__ import annotations

import json
import uuid
from collections.abc import Iterator
from dataclasses import asdict
from typing import Annotated

import anthropic
from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    File,
    HTTPException,
    Request,
    UploadFile,
    status,
)
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy import select

from sk_ai_rag import db
from sk_ai_rag.answer import service as answers
from sk_ai_rag.config.settings import Settings
from sk_ai_rag.ingest import service as ingestion
from sk_ai_rag.ingest.embed import Embedder
from sk_ai_rag.ingest.extract import UnsupportedFileError, pages_of
from sk_ai_rag.llm.client import RefusalError
from sk_ai_rag.models import Document
from sk_ai_rag.search.repository import hybrid

router = APIRouter()
MAX_UPLOAD = 20 * 1024 * 1024


class Deps:
    """What the routes need, built once per app (tests pass fakes)."""

    def __init__(self, settings: Settings, client: anthropic.Anthropic, embedder: Embedder) -> None:
        self.settings, self.client, self.embedder = settings, client, embedder


def deps(request: Request) -> Deps:
    value: Deps = request.app.state.deps
    return value


D = Annotated[Deps, Depends(deps)]


class DocumentOut(BaseModel):
    id: uuid.UUID
    title: str
    status: str
    chunks_count: int
    error: str


class AskIn(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=50)


@router.get("/healthz")
def healthz(request: Request) -> dict[str, str]:
    return {"status": "ok", "version": request.app.version}


@router.get("/readyz")
def readyz() -> JSONResponse:
    try:
        db.ping()
    except Exception as exc:  # any failure means "not ready"
        return JSONResponse(
            {"status": "unavailable", "reason": type(exc).__name__}, status_code=503
        )
    return JSONResponse({"status": "ready"})


@router.post("/api/v1/documents", status_code=status.HTTP_202_ACCEPTED, response_model=DocumentOut)
async def upload(
    d: D, background: BackgroundTasks, file: Annotated[UploadFile, File()]
) -> Document:
    data = await file.read(MAX_UPLOAD + 1)
    if len(data) > MAX_UPLOAD:
        raise HTTPException(status.HTTP_413_CONTENT_TOO_LARGE, "file larger than 20 MB")
    try:
        pages = pages_of(file.filename or "upload.txt", data)
    except UnsupportedFileError as exc:
        raise HTTPException(status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, str(exc)) from exc
    document = ingestion.create_document(file.filename or "upload", source=file.filename or "")
    background.add_task(
        ingestion.ingest,
        document.id,
        pages,
        d.embedder,
        size=d.settings.chunk_chars,
        overlap=d.settings.chunk_overlap,
    )
    return document


@router.get("/api/v1/documents", response_model=list[DocumentOut])
def documents() -> list[Document]:
    with db.transaction() as session:
        return list(
            session.scalars(select(Document).order_by(Document.created_at.desc()).limit(100))
        )


@router.get("/api/v1/documents/{document_id}", response_model=DocumentOut)
def document(document_id: uuid.UUID) -> Document:
    with db.transaction() as session:
        found = session.get(Document, document_id)
    if found is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"document {document_id} does not exist")
    return found


@router.post("/api/v1/ask", response_model=None)
def ask(d: D, body: AskIn, stream: bool = False) -> JSONResponse | StreamingResponse:
    embedding = d.embedder.embed([body.question], input_type="query")[0]
    hits = hybrid(body.question, embedding, top_k=body.top_k or d.settings.search_top_k)
    if not stream:
        try:
            answer = answers.ask(d.client, d.settings.llm, body.question, hits)
        except RefusalError as exc:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(exc)) from exc
        return JSONResponse(
            {"answer": answer.text, "citations": [asdict(c) for c in answer.citations]}
        )

    def events() -> Iterator[str]:
        try:
            for part in answers.ask_stream(d.client, d.settings.llm, body.question, hits):
                if isinstance(part, str):
                    yield f"event: delta\ndata: {json.dumps({'text': part})}\n\n"
                else:
                    yield f"event: citations\ndata: {json.dumps([asdict(c) for c in part.citations])}\n\n"
        except RefusalError as exc:
            yield f"event: refusal\ndata: {json.dumps({'detail': str(exc)})}\n\n"
        yield "event: done\ndata: {}\n\n"

    return StreamingResponse(events(), media_type="text/event-stream")
