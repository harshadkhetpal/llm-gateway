"""Cache behaviour: normalisation, TTL expiry, LRU eviction."""
from __future__ import annotations

import time

from llmgw.cache import ResponseCache, normalise


def test_normalise_collapses_whitespace_and_case():
    assert normalise("  Hello   WORLD \n") == "hello world"


def test_differing_whitespace_and_case_share_an_entry():
    cache = ResponseCache()
    cache.put("Hello   World", "answer")
    assert cache.get("hello world") == "answer"


def test_distinct_prompts_do_not_collide():
    cache = ResponseCache()
    cache.put("what is 2+2", "4")
    assert cache.get("what is 3+3") is None


def test_entry_expires_after_ttl():
    cache = ResponseCache(ttl_seconds=0.05)
    cache.put("k", "v")
    assert cache.get("k") == "v"
    time.sleep(0.06)
    assert cache.get("k") is None
    assert cache.stats.expired == 1


def test_lru_evicts_the_least_recently_used_entry():
    cache = ResponseCache(max_entries=2)
    cache.put("a", 1)
    cache.put("b", 2)
    cache.get("a")          # 'a' becomes most-recently-used
    cache.put("c", 3)       # evicts 'b'
    assert cache.get("b") is None
    assert cache.get("a") == 1
    assert cache.get("c") == 3
    assert cache.stats.evictions == 1


def test_hit_rate_is_zero_before_any_lookup():
    assert ResponseCache().stats.hit_rate == 0.0
