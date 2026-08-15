"""Router behaviour: failover, caching, cost accounting, circuit breaking."""
from __future__ import annotations

import time

import pytest

from llmgw import MockProvider, ProviderError, ResponseCache, Router
from llmgw.cost import Ledger, Usage, price_of


def build(**kwargs):
    cheap = MockProvider("mock-cheap", **kwargs.pop("cheap", {}))
    premium = MockProvider("mock-premium", **kwargs.pop("premium", {}))
    return cheap, premium, Router([cheap, premium], **kwargs)


def test_uses_cheapest_provider_first():
    cheap, premium, router = build()
    result = router.complete("hello world")
    assert result.completion.provider == "mock-cheap"
    assert premium.calls == 0
    assert result.attempts == ["mock-cheap"]


def test_fails_over_to_next_tier_when_cheap_provider_errors():
    cheap, premium, router = build(cheap={"fail_times": 1})
    result = router.complete("hello world")
    assert result.completion.provider == "mock-premium"
    assert result.attempts == ["mock-cheap", "mock-premium"]
    assert cheap.calls == 1 and premium.calls == 1


def test_raises_when_every_provider_is_down():
    _, _, router = build(
        cheap={"always_fail": True}, premium={"always_fail": True}
    )
    with pytest.raises(ProviderError, match="all providers failed"):
        router.complete("hello world")


def test_second_identical_prompt_is_served_from_cache():
    cheap, _, router = build()
    router.complete("What is the capital of France?")
    second = router.complete("what is   the CAPITAL of France?")  # normalised match
    assert second.cached is True
    assert cheap.calls == 1, "cache hit must not reach the provider"
    assert router.cache.stats.hits == 1


def test_cache_can_be_bypassed_per_request():
    cheap, _, router = build()
    router.complete("ping")
    router.complete("ping", use_cache=False)
    assert cheap.calls == 2


def test_min_tier_pins_request_above_the_cheap_provider():
    cheap, premium, router = build()
    result = router.complete("hard question", min_tier=1)
    assert result.completion.provider == "mock-premium"
    assert cheap.calls == 0


def test_circuit_opens_after_threshold_and_skips_provider():
    cheap = MockProvider("mock-cheap", always_fail=True)
    premium = MockProvider("mock-premium")
    router = Router([cheap, premium], breaker_threshold=2, breaker_cooldown=60)

    router.complete("one")
    router.complete("two")
    assert router.breakers["mock-cheap"].is_open

    calls_before = cheap.calls
    router.complete("three")
    assert cheap.calls == calls_before, "open circuit must not be called"


def test_circuit_closes_again_after_cooldown():
    cheap = MockProvider("mock-cheap", fail_times=2)
    premium = MockProvider("mock-premium")
    router = Router([cheap, premium], breaker_threshold=2, breaker_cooldown=0.05)

    router.complete("a")
    router.complete("b")
    assert router.breakers["mock-cheap"].is_open

    time.sleep(0.06)
    result = router.complete("c")
    assert result.completion.provider == "mock-cheap"


def test_stats_report_cache_and_spend():
    _, _, router = build()
    router.complete("x")
    router.complete("x")
    stats = router.stats()
    assert stats["cache"]["hits"] == 1
    assert stats["cache"]["misses"] == 1
    assert stats["cache"]["hit_rate"] == 0.5
    assert "spend" in stats


class TestCostAccounting:
    def test_price_of_known_model(self):
        cost = price_of("gpt-4o-mini", Usage(1_000_000, 1_000_000))
        assert cost == pytest.approx(0.15 + 0.60)

    def test_unknown_model_is_unpriced_not_free(self):
        assert price_of("no-such-model", Usage(1000, 1000)) is None

    def test_ledger_flags_unpriced_models_instead_of_counting_them_as_zero(self):
        ledger = Ledger()
        charged = ledger.record("no-such-model", Usage(1000, 1000))
        assert charged == 0.0
        assert ledger.unpriced["no-such-model"] == 1
        assert ledger.total == 0.0

    def test_cache_hits_are_recorded_as_savings_not_spend(self):
        ledger = Ledger()
        ledger.record_cache_hit("gpt-4o", Usage(1_000_000, 0))
        assert ledger.saved_by_cache == pytest.approx(2.50)
        assert ledger.total == 0.0
