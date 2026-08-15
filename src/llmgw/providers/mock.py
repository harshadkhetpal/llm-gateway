"""In-process providers used by the tests, the demo and the local quickstart.

These exist so the gateway is runnable and testable with no API keys and no network,
which is what makes the CI pipeline deterministic. Real providers live alongside them
and share the same interface.
"""
from __future__ import annotations

import hashlib
from typing import Optional

from ..cost import Usage
from .base import Completion, Provider, ProviderError, approx_tokens


class MockProvider(Provider):
    """Deterministic echo provider.

    `fail_times` makes a provider fail its first N calls, which is how the failover
    tests reproduce a provider outage without patching internals.
    """

    def __init__(
        self,
        name: str = "mock-cheap",
        *,
        prefix: str = "",
        fail_times: int = 0,
        always_fail: bool = False,
    ) -> None:
        self.name = name
        self._prefix = prefix
        self._remaining_failures = fail_times
        self._always_fail = always_fail
        self.calls = 0

    def complete(self, prompt: str, *, max_tokens: int = 512) -> Completion:
        self.calls += 1
        if self._always_fail:
            raise ProviderError(f"{self.name}: simulated permanent outage")
        if self._remaining_failures > 0:
            self._remaining_failures -= 1
            raise ProviderError(f"{self.name}: simulated transient outage")

        digest = hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:8]
        text = f"{self._prefix}[{self.name}] {digest} :: {prompt[:200]}"
        return Completion(
            text=text,
            model=self.name,
            usage=Usage(
                input_tokens=approx_tokens(prompt),
                output_tokens=approx_tokens(text),
            ),
            provider=self.name,
        )

    def health(self) -> bool:
        return not self._always_fail
