# syntax=docker/dockerfile:1
# Multi-stage: uv builds a virtualenv from the lock file; the runtime image has no build tools, runs as a
# non-root user, works with a read-only root file system and reports its health (masterplan §4.2).
# One image: the API (default command) and the one-off migration (see compose.yaml).
ARG PYTHON_VERSION=3.14

FROM ghcr.io/astral-sh/uv:0.11.3 AS uv

FROM python:${PYTHON_VERSION}-slim-trixie AS build
COPY --from=uv /uv /bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never UV_PROJECT_ENVIRONMENT=/app/.venv
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv uv sync --frozen --no-dev --no-install-project --extra voyage
COPY README.md ./
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv uv sync --frozen --no-dev --no-editable --extra voyage

FROM python:${PYTHON_VERSION}-slim-trixie AS runtime
ARG VERSION=dev
LABEL org.opencontainers.image.title="sk-ai-rag" \
      org.opencontainers.image.description="sk-ai-rag: generated from the skeletons catalog" \
      org.opencontainers.image.version="${VERSION}"
RUN useradd --uid 10001 --no-create-home --shell /usr/sbin/nologin app
WORKDIR /app
COPY --from=build /app/.venv /app/.venv
COPY config ./config
COPY alembic.ini ./
COPY migrations ./migrations
COPY tests/cassettes ./tests/cassettes
ENV PATH=/app/.venv/bin:$PATH PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 VERSION=${VERSION} APP_ENV=prod
USER 10001
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=3s --start-period=10s --retries=3 \
  CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=2)"]
CMD ["uvicorn", "sk_ai_rag.main:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000", "--proxy-headers", "--no-server-header", "--no-access-log"]
