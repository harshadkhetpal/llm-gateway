"""Response cache.

Exact-match on a normalised prompt, with a TTL and an LRU bound. This is deliberately
not a semantic/embedding cache: an exact cache can never return a wrong answer for a
different question, which makes it safe to switch on by default. Semantic caching is a
documented extension point (see README) rather than the default, because it trades
correctness for hit rate and that trade should be an explicit choice.
"""
from __future__ import annotations

import re
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Optional, Tuple

_WHITESPACE = re.compile(r"\s+")


def normalise(prompt: str) -> str:
    """Collapse whitespace and case so trivially different prompts share a cache entry."""
    return _WHITESPACE.sub(" ", prompt).strip().lower()


@dataclass
class CacheStats:
    hits: int = 0
    misses: int = 0
    evictions: int = 0
    expired: int = 0

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return (self.hits / total) if total else 0.0


class ResponseCache:
    """TTL + LRU cache keyed on the normalised prompt.

    Uses a monotonic clock so entries do not expire early or late if the system
    wall clock is adjusted.
    """

    def __init__(self, max_entries: int = 1024, ttl_seconds: float = 3600.0) -> None:
        if max_entries <= 0:
            raise ValueError("max_entries must be positive")
        self._max = max_entries
        self._ttl = ttl_seconds
        self._data: "OrderedDict[str, Tuple[float, object]]" = OrderedDict()
        self.stats = CacheStats()

    def get(self, prompt: str) -> Optional[object]:
        key = normalise(prompt)
        entry = self._data.get(key)
        if entry is None:
            self.stats.misses += 1
            return None
        stored_at, value = entry
        if (time.monotonic() - stored_at) > self._ttl:
            # Expired: drop it and report a miss so the caller refetches.
            del self._data[key]
            self.stats.expired += 1
            self.stats.misses += 1
            return None
        self._data.move_to_end(key)
        self.stats.hits += 1
        return value

    def put(self, prompt: str, value: object) -> None:
        key = normalise(prompt)
        if key in self._data:
            self._data.move_to_end(key)
        self._data[key] = (time.monotonic(), value)
        while len(self._data) > self._max:
            self._data.popitem(last=False)
            self.stats.evictions += 1

    def clear(self) -> None:
        self._data.clear()

    def __len__(self) -> int:
        return len(self._data)
