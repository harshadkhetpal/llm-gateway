"""llm-gateway: one API in front of many LLM providers.

Cheapest-first routing, an exact-match response cache, automatic failover with
per-provider circuit breaking, and a token-cost ledger that reports both what you
spent and what the cache saved you.
"""
from .cache import ResponseCache
from .cost import Ledger, Usage, price_of
from .providers.base import Completion, Provider, ProviderError
from .providers.mock import MockProvider
from .router import Breaker, Router, RouteResult

__version__ = "0.1.0"

__all__ = [
    "ResponseCache",
    "Ledger",
    "Usage",
    "price_of",
    "Completion",
    "Provider",
    "ProviderError",
    "MockProvider",
    "Router",
    "RouteResult",
    "Breaker",
]
