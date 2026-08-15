"""Cost-tier routing with failover and per-provider circuit breaking.

The routing rule is deliberately simple and inspectable: try the cheapest tier that is
allowed for the request, and escalate only when a provider fails. Most gateway spend is
wasted by sending easy prompts to expensive models, so the default is cheapest-first and
escalation is the exception, not the norm.

A provider that keeps failing is tripped open for a cooldown so every request does not
pay its timeout before failing over.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

from .cache import ResponseCache
from .cost import Ledger, Usage
from .providers.base import Completion, Provider, ProviderError

log = logging.getLogger("llmgw.router")


@dataclass
class Breaker:
    """Per-provider circuit breaker.

    Opens after `threshold` consecutive failures and stays open for `cooldown`
    seconds. A single success closes it - there is no half-open ramp, because for
    a stateless completion call the next request is itself a sufficient probe.
    """

    threshold: int = 3
    cooldown: float = 30.0
    failures: int = 0
    opened_at: Optional[float] = None

    def record_failure(self) -> None:
        self.failures += 1
        if self.failures >= self.threshold and self.opened_at is None:
            self.opened_at = time.monotonic()
            log.warning("circuit opened after %d consecutive failures", self.failures)

    def record_success(self) -> None:
        self.failures = 0
        self.opened_at = None

    @property
    def is_open(self) -> bool:
        if self.opened_at is None:
            return False
        if (time.monotonic() - self.opened_at) >= self.cooldown:
            # Cooldown elapsed: let the next request through as the probe.
            self.opened_at = None
            self.failures = 0
            return False
        return True


@dataclass
class RouteResult:
    completion: Completion
    cached: bool
    attempts: List[str] = field(default_factory=list)
    cost_usd: float = 0.0
    saved_usd: float = 0.0
    latency_ms: float = 0.0


class Router:
    """Routes a prompt across an ordered chain of providers.

    `providers` is ordered cheapest-first. The router never reorders it - routing
    policy stays where a reader can see it (the config), not buried in logic.
    """

    def __init__(
        self,
        providers: Sequence[Provider],
        *,
        cache: Optional[ResponseCache] = None,
        ledger: Optional[Ledger] = None,
        breaker_threshold: int = 3,
        breaker_cooldown: float = 30.0,
    ) -> None:
        if not providers:
            raise ValueError("router needs at least one provider")
        self.providers: List[Provider] = list(providers)
        self.cache = cache if cache is not None else ResponseCache()
        self.ledger = ledger if ledger is not None else Ledger()
        self.breakers: Dict[str, Breaker] = {
            p.name: Breaker(threshold=breaker_threshold, cooldown=breaker_cooldown)
            for p in self.providers
        }

    def complete(
        self,
        prompt: str,
        *,
        max_tokens: int = 512,
        use_cache: bool = True,
        min_tier: int = 0,
    ) -> RouteResult:
        """Complete `prompt`, escalating through the provider chain on failure.

        min_tier pins a request to a floor in the chain - use it when a caller knows
        the cheap model is not good enough, so the gateway does not waste a call
        discovering that.
        """
        started = time.monotonic()

        if use_cache:
            hit = self.cache.get(prompt)
            if hit is not None:
                assert isinstance(hit, Completion)
                saved = self.ledger.record_cache_hit(hit.model, hit.usage)
                return RouteResult(
                    completion=hit,
                    cached=True,
                    attempts=[],
                    cost_usd=0.0,
                    saved_usd=saved,
                    latency_ms=(time.monotonic() - started) * 1000,
                )

        attempts: List[str] = []
        last_error: Optional[Exception] = None

        for provider in self.providers[min_tier:]:
            breaker = self.breakers[provider.name]
            if breaker.is_open:
                log.info("skipping %s: circuit open", provider.name)
                continue

            attempts.append(provider.name)
            try:
                completion = provider.complete(prompt, max_tokens=max_tokens)
            except ProviderError as exc:
                # Retryable: record it and fall through to the next tier.
                breaker.record_failure()
                last_error = exc
                log.warning("provider %s failed: %s", provider.name, exc)
                continue

            breaker.record_success()
            cost = self.ledger.record(completion.model, completion.usage)
            if use_cache:
                self.cache.put(prompt, completion)
            return RouteResult(
                completion=completion,
                cached=False,
                attempts=attempts,
                cost_usd=cost,
                latency_ms=(time.monotonic() - started) * 1000,
            )

        raise ProviderError(
            "all providers failed or are circuit-open "
            f"(tried={attempts or 'none'}): {last_error}"
        )

    def stats(self) -> Dict[str, object]:
        return {
            "cache": {
                "hits": self.cache.stats.hits,
                "misses": self.cache.stats.misses,
                "hit_rate": round(self.cache.stats.hit_rate, 4),
                "evictions": self.cache.stats.evictions,
                "expired": self.cache.stats.expired,
                "entries": len(self.cache),
            },
            "spend": self.ledger.snapshot(),
            "providers": [
                {
                    "name": p.name,
                    "circuit_open": self.breakers[p.name].is_open,
                    "consecutive_failures": self.breakers[p.name].failures,
                }
                for p in self.providers
            ],
        }
