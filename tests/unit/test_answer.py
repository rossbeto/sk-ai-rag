"""Answers through the real SDK on recorded responses (tests/cassettes): citations, streaming, refusals."""

from __future__ import annotations

import uuid
from typing import Any

import pytest

from sk_ai_rag.answer import service
from sk_ai_rag.llm.client import RefusalError, request_options
from sk_ai_rag.search.repository import Hit
from tests.conftest import cassette_client

HITS = [
    Hit(
        1,
        uuid.uuid4(),
        "policy.md",
        1,
        "Customers may request a refund within 30 days of purchase.",
    )
]


def test_a_cited_answer() -> None:
    client, config = cassette_client("demo")
    answer = service.ask(client, config, "Can I get a refund?", HITS)
    assert answer.text.startswith("Refunds are possible within 30 days")
    assert [(c.title, c.page) for c in answer.citations] == [("policy.md", 1)]
    assert answer.usage is not None
    assert answer.usage.cost_usd > 0


def test_a_streamed_answer() -> None:
    client, config = cassette_client("ask-stream")
    parts = list(service.ask_stream(client, config, "Can I get a refund?", HITS))
    assert (
        "".join(p for p in parts if isinstance(p, str)).strip()
        == "Refunds are possible within 30 days."
    )
    final = parts[-1]
    assert isinstance(final, service.Answer)
    assert final.citations[0].cited_text.startswith("Customers may request")


def test_a_refusal_is_an_error() -> None:
    client, config = cassette_client("refusal")
    with pytest.raises(RefusalError, match="cyber"):
        service.ask(client, config, "?", HITS)


def test_documents_come_first_and_are_cached() -> None:
    messages = service.messages_for("q?", HITS)
    message: dict[str, Any] = dict(messages[0])  # TypedDicts, read as plain dicts here
    blocks: list[Any] = list(message["content"])
    assert blocks[0]["type"] == "document"
    assert blocks[0]["citations"] == {"enabled": True}
    assert blocks[-2]["cache_control"] == {"type": "ephemeral"}
    assert blocks[-1] == {"type": "text", "text": "q?"}


def test_request_options_follow_the_config() -> None:
    _, config = cassette_client("demo")
    options = request_options(config)
    assert options["model"] == "claude-opus-5-5"
    assert options["output_config"] == {"effort": "medium"}
    assert options["fallbacks"] == "default"
    assert service.system_prompt().startswith("You answer questions")
