"""Token accounting and price tables.

Prices are per 1M tokens in USD and are declared as data, not code, so they can be
updated without touching routing logic. Anything the gateway cannot price is recorded
at zero cost and flagged, rather than silently guessed at.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional

# USD per 1,000,000 tokens. Keep provider ids stable - they are used in metrics labels.
PRICES: Dict[str, Dict[str, float]] = {
    "mock-cheap": {"input": 0.0, "output": 0.0},
    "mock-premium": {"input": 0.0, "output": 0.0},
    "claude-haiku": {"input": 0.80, "output": 4.00},
    "claude-sonnet": {"input": 3.00, "output": 15.00},
    "claude-opus": {"input": 15.00, "output": 75.00},
    "gpt-4o-mini": {"input": 0.15, "output": 0.60},
    "gpt-4o": {"input": 2.50, "output": 10.00},
}


@dataclass(frozen=True)
class Usage:
    """Token counts for a single completion."""

    input_tokens: int = 0
    output_tokens: int = 0

    def __add__(self, other: "Usage") -> "Usage":
        return Usage(
            self.input_tokens + other.input_tokens,
            self.output_tokens + other.output_tokens,
        )


def price_of(model: str, usage: Usage) -> Optional[float]:
    """USD cost of `usage` on `model`, or None when the model has no price entry.

    None is deliberate: an unknown model should surface as unpriced in the ledger
    rather than be reported as free, which would understate spend.
    """
    table = PRICES.get(model)
    if table is None:
        return None
    return (
        usage.input_tokens * table["input"] + usage.output_tokens * table["output"]
    ) / 1_000_000


@dataclass
class Ledger:
    """Running spend, aggregated per model and in total.

    Held in memory on purpose - this is the reference implementation. Swap
    `record` for a metrics emit or a database write in a real deployment.
    """

    by_model: Dict[str, float] = field(default_factory=dict)
    tokens: Dict[str, Usage] = field(default_factory=dict)
    unpriced: Dict[str, int] = field(default_factory=dict)
    saved_by_cache: float = 0.0

    def record(self, model: str, usage: Usage) -> float:
        """Record a real (uncached) call. Returns the cost charged, 0.0 if unpriced."""
        self.tokens[model] = self.tokens.get(model, Usage()) + usage
        cost = price_of(model, usage)
        if cost is None:
            self.unpriced[model] = self.unpriced.get(model, 0) + 1
            return 0.0
        self.by_model[model] = self.by_model.get(model, 0.0) + cost
        return cost

    def record_cache_hit(self, model: str, usage: Usage) -> float:
        """Record spend avoided by serving from cache. Never counts as spend."""
        avoided = price_of(model, usage) or 0.0
        self.saved_by_cache += avoided
        return avoided

    @property
    def total(self) -> float:
        return sum(self.by_model.values())

    def snapshot(self) -> Dict[str, object]:
        return {
            "total_usd": round(self.total, 6),
            "saved_by_cache_usd": round(self.saved_by_cache, 6),
            "by_model_usd": {k: round(v, 6) for k, v in self.by_model.items()},
            "tokens": {
                k: {"input": v.input_tokens, "output": v.output_tokens}
                for k, v in self.tokens.items()
            },
            "unpriced_calls": dict(self.unpriced),
        }
