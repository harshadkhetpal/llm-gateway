"""HTTP surface for the gateway.

Kept thin on purpose: the routing, caching and accounting logic is in `router.py` and
is fully testable without starting a server. This module only translates HTTP to that
API, so the interesting behaviour is covered by unit tests rather than integration ones.

Run:
    uvicorn llmgw.server:app --reload
"""
from __future__ import annotations

import os
from typing import List, Optional

try:
    from fastapi import FastAPI, HTTPException
    from pydantic import BaseModel, Field
except ImportError as exc:  # pragma: no cover - exercised only without extras installed
    raise SystemExit(
        "The HTTP server needs the 'server' extra:\n"
        "    pip install -e '.[server]'"
    ) from exc

from .cache import ResponseCache
from .cost import Ledger
from .providers.base import ProviderError
from .providers.mock import MockProvider
from .router import Router


class CompletionRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=100_000)
    max_tokens: int = Field(512, ge=1, le=8192)
    use_cache: bool = True
    min_tier: int = Field(0, ge=0, description="Pin the request to a floor in the provider chain")


class CompletionResponse(BaseModel):
    text: str
    model: str
    cached: bool
    attempts: List[str]
    cost_usd: float
    saved_usd: float
    latency_ms: float


def build_default_router() -> Router:
    """Default chain.

    Ships with mock providers so the service starts and is explorable with no API keys.
    Swap these for real providers - anything implementing `Provider` slots in, ordered
    cheapest-first.
    """
    ttl = float(os.getenv("LLMGW_CACHE_TTL", "3600"))
    max_entries = int(os.getenv("LLMGW_CACHE_MAX", "1024"))
    return Router(
        [MockProvider("mock-cheap"), MockProvider("mock-premium", prefix="(escalated) ")],
        cache=ResponseCache(max_entries=max_entries, ttl_seconds=ttl),
        ledger=Ledger(),
    )


app = FastAPI(
    title="llm-gateway",
    version="0.1.0",
    description="Cheapest-first LLM routing with caching, failover and cost accounting.",
)
router = build_default_router()


@app.post("/v1/complete", response_model=CompletionResponse)
def complete(req: CompletionRequest) -> CompletionResponse:
    try:
        result = router.complete(
            req.prompt,
            max_tokens=req.max_tokens,
            use_cache=req.use_cache,
            min_tier=req.min_tier,
        )
    except ProviderError as exc:
        # Every backend is down or circuit-open. 503 tells the caller to retry later,
        # which is true here in a way that a 500 would not be.
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    return CompletionResponse(
        text=result.completion.text,
        model=result.completion.model,
        cached=result.cached,
        attempts=result.attempts,
        cost_usd=round(result.cost_usd, 6),
        saved_usd=round(result.saved_usd, 6),
        latency_ms=round(result.latency_ms, 2),
    )


@app.get("/v1/stats")
def stats() -> dict:
    """Cache hit rate, spend by model, and spend avoided by the cache."""
    return router.stats()


@app.get("/healthz")
def healthz() -> dict:
    """Liveness. Reports degraded (not down) while at least one provider is usable."""
    open_circuits = [n for n, b in router.breakers.items() if b.is_open]
    healthy = len(open_circuits) < len(router.providers)
    return {
        "status": "ok" if not open_circuits else ("degraded" if healthy else "down"),
        "open_circuits": open_circuits,
    }
