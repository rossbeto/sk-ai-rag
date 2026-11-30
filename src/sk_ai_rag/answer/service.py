"""Ask: hybrid search → citable document blocks → Claude → answer text + citations (document title and page)."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from typing import Any, cast

import anthropic
from anthropic.types.beta import BetaMessageParam

from sk_ai_rag.llm.client import LlmConfig, Usage, check_stop, request_options, usage_of
from sk_ai_rag.search.repository import Hit

PROMPT_VERSION = "answer.v1"


@cache
def system_prompt() -> str:
    """Prompts are versioned files, reviewed in PRs (masterplan §2.5)."""
    return (Path(__file__).parent / "prompts" / f"{PROMPT_VERSION}.md").read_text(encoding="utf-8")


@dataclass(frozen=True, slots=True)
class Citation:
    document_id: str
    title: str
    page: int
    cited_text: str


@dataclass(slots=True)
class Answer:
    text: str
    citations: list[Citation] = field(default_factory=list)
    usage: Usage | None = None


def document_blocks(hits: list[Hit]) -> list[dict[str, Any]]:
    """One citable document per retrieved chunk; the title carries the page so citations can name it."""
    return [
        {
            "type": "document",
            "source": {"type": "text", "media_type": "text/plain", "data": hit.text},
            "title": f"{hit.title} (page {hit.page})",
            "citations": {"enabled": True},
        }
        for hit in hits
    ]


def messages_for(question: str, hits: list[Hit]) -> list[BetaMessageParam]:
    content: list[dict[str, Any]] = document_blocks(hits)
    if content:
        content[-1]["cache_control"] = {
            "type": "ephemeral"
        }  # documents first: a repeated context is cached
    content.append({"type": "text", "text": question})
    return [cast("BetaMessageParam", {"role": "user", "content": content})]


def citations_of(content: list[Any], hits: list[Hit]) -> list[Citation]:
    found: list[Citation] = []
    for block in content:
        for citation in getattr(block, "citations", None) or []:
            index = getattr(citation, "document_index", None)
            if index is not None and 0 <= index < len(hits):
                hit = hits[index]
                found.append(
                    Citation(
                        str(hit.document_id),
                        hit.title,
                        hit.page,
                        getattr(citation, "cited_text", ""),
                    )
                )
    return found


def text_of(content: list[Any]) -> str:
    return "".join(block.text for block in content if getattr(block, "type", "") == "text")


def ask(client: anthropic.Anthropic, config: LlmConfig, question: str, hits: list[Hit]) -> Answer:
    response = client.beta.messages.create(
        **request_options(config), system=system_prompt(), messages=messages_for(question, hits)
    )
    check_stop(response)
    return Answer(
        text_of(response.content),
        citations_of(response.content, hits),
        usage_of(response, purpose="ask"),
    )


def ask_stream(
    client: anthropic.Anthropic, config: LlmConfig, question: str, hits: list[Hit]
) -> Iterator[str | Answer]:
    """Yields text deltas as they arrive, then the final Answer (with citations and usage)."""
    with client.beta.messages.stream(
        **request_options(config), system=system_prompt(), messages=messages_for(question, hits)
    ) as stream:
        yield from stream.text_stream
        final = stream.get_final_message()
    check_stop(final)
    yield Answer(
        text_of(final.content), citations_of(final.content, hits), usage_of(final, purpose="ask")
    )
