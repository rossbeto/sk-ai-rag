"""The model client of an AI service: one place for provider, model, effort, replay, usage and refusals.

The model is configuration, never code (masterplan §2.5): ``LlmConfig`` comes from the stage's settings.
``mode=recorded`` puts a replay transport under the real SDK client, so ``ci`` runs the actual SDK code paths with
no network and no spend; ``mode=live`` calls the API (``stg``/``prod``, or a manual ``make eval-live``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import anthropic
import httpx2
import structlog

from .replay import CassetteTransport

Provider = Literal["anthropic", "bedrock"]
Mode = Literal["live", "recorded", "record"]
FALLBACK_BETA = "server-side-fallback-2026-07-01"

# USD per million tokens: input, output, cache read (cache writes cost 1.25x input). Check the pricing page when
# you change models; the table only feeds the cost log line.
PRICES: dict[str, tuple[float, float, float]] = {
    "claude-opus-5-5": (4.00, 20.00, 0.20),
    "claude-sonnet-5-5": (2.00, 10.00, 0.10),
    "claude-haiku-5-5": (0.10, 0.50, 0.01),
}


class RefusalError(Exception):
    """The model declined (``stop_reason == "refusal"``) even after the server-side fallback."""

    def __init__(self, category: str | None, explanation: str | None) -> None:
        super().__init__(
            f"the model declined ({category or 'uncategorised'}): {explanation or ''}".strip()
        )
        self.category = category
        self.explanation = explanation


@dataclass(frozen=True, slots=True)
class LlmConfig:
    model: str = "claude-opus-5-5"
    effort: Literal["low", "medium", "high", "xhigh", "max"] = "medium"
    max_tokens: int = 16000
    provider: Provider = "anthropic"
    mode: Mode = "recorded"
    cassette_dir: Path = Path("tests/cassettes")
    cassette: str = "default"
    aws_region: str = "eu-north-1"
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def model_id(self) -> str:
        """Bedrock model ids carry the ``anthropic.`` prefix."""
        return f"anthropic.{self.model}" if self.provider == "bedrock" else self.model


@dataclass(frozen=True, slots=True)
class Usage:
    input_tokens: int
    output_tokens: int
    cache_read_tokens: int
    cache_write_tokens: int
    cost_usd: float


def make_client(
    config: LlmConfig, *, transport: httpx2.BaseTransport | None = None
) -> anthropic.Anthropic:
    """The SDK client for the configured provider; recorded/record modes go through the cassette transport."""
    if transport is None and config.mode != "live":
        transport = CassetteTransport(
            config.cassette_dir / f"{config.cassette}.json", record=config.mode == "record"
        )
    http_client = httpx2.Client(transport=transport, timeout=600) if transport is not None else None
    if config.provider == "bedrock":
        client: anthropic.Anthropic = anthropic.AnthropicBedrockMantle(  # type: ignore[assignment]
            aws_region=config.aws_region, http_client=http_client
        )
        return client
    if http_client is not None and config.mode == "recorded":
        return anthropic.Anthropic(api_key="recorded-mode", http_client=http_client)
    return (
        anthropic.Anthropic(http_client=http_client)
        if http_client is not None
        else anthropic.Anthropic()
    )


def request_options(config: LlmConfig) -> dict[str, Any]:
    """Model, budget, effort and adaptive thinking for ``client.beta.messages.create/stream``.

    On the Anthropic API a refusal is retried on a fallback model chosen by the server (``fallbacks="default"``);
    Bedrock has no server-side fallback (use the SDK's refusal middleware there if you need one).
    """
    options: dict[str, Any] = {
        "model": config.model_id,
        "max_tokens": config.max_tokens,
        "output_config": {"effort": config.effort},
        "thinking": {"type": "adaptive"},
    }
    if config.provider == "anthropic":
        options["betas"] = [FALLBACK_BETA]
        options["fallbacks"] = "default"
    return options


def check_stop(response: Any) -> None:
    """Raise on a refusal; warn when the answer was cut off."""
    if response.stop_reason == "refusal":
        details = getattr(response, "stop_details", None)
        raise RefusalError(
            getattr(details, "category", None), getattr(details, "explanation", None)
        )
    if response.stop_reason == "max_tokens":
        structlog.get_logger().warning("llm.truncated", model=response.model)


def usage_of(response: Any, *, purpose: str) -> Usage:
    """Token usage and cost of one call, logged as one structured line."""
    u = response.usage
    read = getattr(u, "cache_read_input_tokens", 0) or 0
    write = getattr(u, "cache_creation_input_tokens", 0) or 0
    price_in, price_out, price_read = PRICES.get(
        str(response.model).removeprefix("anthropic."), (0.0, 0.0, 0.0)
    )
    cost = (
        u.input_tokens * price_in
        + write * price_in * 1.25
        + read * price_read
        + u.output_tokens * price_out
    ) / 1e6
    usage = Usage(u.input_tokens, u.output_tokens, read, write, round(cost, 6))
    structlog.get_logger().info(
        "llm.call",
        purpose=purpose,
        model=response.model,
        stop_reason=response.stop_reason,
        input_tokens=usage.input_tokens,
        output_tokens=usage.output_tokens,
        cache_read_tokens=read,
        cache_write_tokens=write,
        cost_usd=usage.cost_usd,
    )
    return usage
