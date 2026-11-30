# sk-ai-rag

sk-ai-rag: generated from the skeletons catalog

Generated from the `ai-rag` template (A1) of the skeletons catalog: retrieval-augmented answers **with citations**
on FastAPI + Postgres/pgvector, the model chosen per stage, recorded model responses in `local` and `ci`.

> Generated in the catalog's generation pass (2026-11-28) and **not yet verified** by the catalog harness.

## Quick start

```bash
make setup && make up        # API + pgvector on http://127.0.0.1:12100 (recorded model, hashing embedder)
curl -F file=@policy.pdf localhost:12100/api/v1/documents          # 202, ingested in the background
curl -X POST localhost:12100/api/v1/ask -H 'Content-Type: application/json' -d '{"question": "..."}'
curl -N -X POST 'localhost:12100/api/v1/ask?stream=true' -H 'Content-Type: application/json' -d '{"question": "..."}'
make ci                      # no model calls: the SDK replays tests/cassettes
```
Locally the model answers from the recorded cassette `tests/cassettes/demo.json`. To use the real model, set
`LLM_MODE=live` and `ANTHROPIC_API_KEY` (or `LLM_PROVIDER=bedrock` with AWS credentials) and an embedder
(`EMBEDDINGS=voyage` + `VOYAGE_API_KEY`, or `local` with `uv sync --extra local`).

## How it works

1. **Ingest** (`ingest/`): text per page (pypdf for PDF), chunks on sentence boundaries with overlap (page kept),
   embeddings (Voyage AI, fastembed, or the deterministic hashing embedder for tests), rows in `chunks` with a
   generated `tsvector`. Re-ingesting replaces a document's chunks.
2. **Search** (`search/`): pgvector cosine distance (HNSW) and Postgres full text (`websearch_to_tsquery`), merged
   by **reciprocal rank fusion**.
3. **Answer** (`answer/`): each retrieved chunk is a citable `document` block titled "<document> (page N)", the
   versioned prompt `answer/prompts/answer.v1.md` is the system prompt, documents come first and are cached
   (`cache_control`), the answer streams over SSE; citations map back to document id, title and page.
4. **Model calls** (`llm/`): model, effort and token budget per stage; adaptive thinking; server-side fallback on
   refusals (Anthropic provider); `stop_reason == "refusal"` becomes a 422 / an SSE `refusal` event; one log line per
   call with tokens and cost.

## Environments

| | local | ci | stg | prod |
|---|---|---|---|---|
| Model | recorded | recorded | live | live |
| Embeddings | hash | hash | voyage | voyage |
| Secrets | none | database | database, model key, Voyage key | same as stg |

`LLM_PROVIDER=bedrock` uses the service's AWS role (no model key). config-check refuses a prod that is not live or
uses the hashing embedder.

## Commands

| Target | Does |
|---|---|
| `make test` | unit tests: chunker (hypothesis), rank fusion, embedder, answers on recorded responses (citations, streaming, refusal), API in process, settings, import-linter contracts with negatives |
| `make test-int` | one test on a real pgvector Postgres: migrations, ingestion, hybrid search |
| `make smoke` | the built image: readiness, upload, ingestion, a cited answer (recorded) |
| `make ask-live` | one real model call (spends tokens) |
| `make ci` | setup, lint, typecheck, test, test-int, config-check, docker-build, smoke |

## Re-recording

`LLM_MODE=record LLM_CASSETTE=<name>` sends real requests and stores the responses in
`tests/cassettes/<name>.json` (status, content type, body; no request headers, so no key). Review and commit it.
