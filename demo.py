#!/usr/bin/env python3
"""Runnable demo - no API keys, no network, no server.

    python3 demo.py

Shows the three behaviours the gateway exists for: serving repeat prompts from cache,
failing over when a provider goes down, and reporting what was spent versus saved.
"""
from __future__ import annotations

import json
import logging
import sys

sys.path.insert(0, "src")

# The router logs failover events at WARNING. That is right in production and noise
# in a walkthrough, so the demo quiets it and narrates the same events itself.
logging.getLogger("llmgw.router").setLevel(logging.ERROR)

from llmgw import MockProvider, ProviderError, Router  # noqa: E402
from llmgw.cost import Usage, price_of  # noqa: E402


def rule(title: str) -> None:
    print(f"\n\033[1m{title}\033[0m\n" + "-" * 62)


def main() -> int:
    rule("1. Cheapest-first routing")
    cheap = MockProvider("mock-cheap")
    premium = MockProvider("mock-premium", prefix="(escalated) ")
    router = Router([cheap, premium])
    r = router.complete("Summarise the Q3 revenue report")
    print(f"  served by : {r.completion.provider}")
    print(f"  attempts  : {r.attempts}")
    print(f"  premium calls used: {premium.calls}  <- the expensive model was never touched")

    rule("2. Repeat prompts never reach a provider")
    before = cheap.calls
    r2 = router.complete("summarise the   Q3 REVENUE report")  # same prompt, different shape
    print(f"  cached    : {r2.cached}")
    print(f"  provider calls added: {cheap.calls - before}")
    print(f"  cache hit rate: {router.cache.stats.hit_rate:.0%}")

    rule("3. A provider outage is survived, not surfaced")
    down = MockProvider("mock-cheap", always_fail=True)
    backup = MockProvider("mock-premium", prefix="(escalated) ")
    failover = Router([down, backup], breaker_threshold=2, breaker_cooldown=30)
    r3 = failover.complete("still needs an answer")
    print(f"  primary   : down")
    print(f"  served by : {r3.completion.provider}")
    print(f"  attempts  : {r3.attempts}")
    failover.complete("another one")
    print(f"  circuit now open for mock-cheap: {failover.breakers['mock-cheap'].is_open}")
    print("  -> further requests skip the dead provider instead of paying its timeout")

    rule("4. What this saves, on real prices")
    # 10k requests/day, 40% repeat rate, 800 in / 400 out tokens, on gpt-4o.
    per_call = price_of("gpt-4o", Usage(800, 400)) or 0.0
    daily = 10_000 * per_call
    saved = daily * 0.40
    print(f"  per call (gpt-4o, 800 in / 400 out) : ${per_call:.5f}")
    print(f"  10,000 calls/day                    : ${daily:,.2f}/day")
    print(f"  at a 40% cache hit rate             : ${saved:,.2f}/day saved")
    print(f"                                        ${saved * 30:,.0f}/month")
    print("\n  Routing the easy 60% to gpt-4o-mini instead of gpt-4o:")
    mini = price_of("gpt-4o-mini", Usage(800, 400)) or 0.0
    print(f"    gpt-4o-mini per call: ${mini:.5f}  ({per_call / mini:.0f}x cheaper)")

    rule("5. Ledger")
    print(json.dumps(router.stats(), indent=2))

    print("\nAll of the above runs offline against mock providers.")
    print("Point it at real backends by implementing llmgw.providers.base.Provider.\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
