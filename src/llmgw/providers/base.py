"""Provider interface.

Every backend the gateway can call implements `Provider`. Keeping this surface tiny
is what makes failover possible: the router only needs `complete()` and a model id,
so a provider outage is a swap, not a rewrite.
"""
from __future__ import annotations

import abc
from dataclasses import dataclass
from typing import Optional

from ..cost import Usage


class ProviderError(RuntimeError):
    """Raised when a provider fails in a way the router should treat as retryable.

    Anything that is *not* retryable (a malformed request, an auth failure that a
    different provider would also reject) should raise a plain exception so the
    router surfaces it instead of burning the whole failover chain on it.
    """


@dataclass(frozen=True)
class Completion:
    text: str
    model: str
    usage: Usage
    provider: str


class Provider(abc.ABC):
    """A callable model backend."""

    #: Stable id used in metrics labels, config and the cost table.
    name: str = "provider"

    @abc.abstractmethod
    def complete(self, prompt: str, *, max_tokens: int = 512) -> Completion:
        """Return a completion for `prompt`, or raise ProviderError to trigger failover."""

    def health(self) -> bool:
        """Cheap liveness signal. Default assumes healthy until a call fails."""
        return True


def approx_tokens(text: str) -> int:
    """Rough token estimate (~4 chars/token) for providers that do not report usage.

    Deliberately approximate. It is used only when a backend returns no usage data,
    and the ledger marks such models so the number is never mistaken for exact.
    """
    return max(1, len(text) // 4)
