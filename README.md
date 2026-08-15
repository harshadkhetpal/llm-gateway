# llm-gateway

One API in front of many LLM providers: **cheapest-first routing**, an **exact-match
response cache**, **automatic failover** with per-provider circuit breaking, and a
**cost ledger** that reports what you spent *and* what the cache saved you.

Runs offline against mock providers, so you can clone it and see it work in one command.

```bash
git clone https://github.com/harshadkhetpal/llm-gateway
cd llm-gateway
python3 demo.py
```

---

## The problem

Most LLM spend is wasted in two ways that have nothing to do with the model:

1. **Repeat prompts get paid for twice.** Support tools, internal search and doc-QA
   see the same question constantly. Every repeat is a full-price API call.
2. **Easy prompts go to expensive models.** A request that `gpt-4o-mini` answers
   correctly costs **17x less** than the same request on `gpt-4o`. Most stacks send
   everything to one model because routing is fiddly to build.

And when a provider has an incident, an application wired directly to one vendor goes
down with it.

## What it does

| | |
|---|---|
| **Cheapest-first routing** | Providers are an ordered chain, cheapest first. Escalation happens on failure, not by default. `min_tier` pins a request higher when the caller already knows the cheap model won't do. |
| **Response cache** | TTL + LRU, keyed on a whitespace/case-normalised prompt. A hit never touches a provider. |
| **Failover** | A provider raising `ProviderError` is retryable — the router moves to the next tier. Non-retryable errors propagate instead of burning the chain. |
| **Circuit breaking** | After N consecutive failures a provider is skipped for a cooldown, so requests stop paying its timeout before failing over. |
| **Cost ledger** | Spend per model, tokens per model, and spend avoided by the cache — as separate numbers. |

## What it costs you not to have

At 10,000 requests/day, 800 in / 400 out tokens, on `gpt-4o`:

```
per call                          $0.00600
10,000 calls/day                  $60.00/day
at a 40% cache hit rate           $24.00/day saved   →  $720/month
routing the easy 60% to 4o-mini   17x cheaper on those calls
```

`python3 demo.py` prints this from the real price table, not from a slide.

## Usage

```python
from llmgw import Router, MockProvider

router = Router([
    MockProvider("mock-cheap"),      # tier 0 — tried first
    MockProvider("mock-premium"),    # tier 1 — only on failure, or min_tier=1
])

result = router.complete("Summarise this incident report")
result.completion.text   # the answer
result.cached            # served from cache?
result.attempts          # ['mock-cheap'] — which providers were tried
result.cost_usd          # what this call cost

router.stats()           # cache hit rate, spend by model, spend avoided
```

### As a service

```bash
pip install -e '.[server]'
uvicorn llmgw.server:app --reload
```

```
POST /v1/complete   {"prompt": "...", "max_tokens": 512, "min_tier": 0}
GET  /v1/stats      cache hit rate, spend by model, savings
GET  /healthz       ok | degraded | down, plus which circuits are open
```

`/healthz` reports **degraded** rather than **down** while at least one provider is
still usable — a gateway with one dead backend out of three is not an outage, and
paging as though it were is how alert fatigue starts.

## Adding a real provider

Implement one method:

```python
from llmgw.providers.base import Provider, Completion, ProviderError
from llmgw.cost import Usage

class BedrockClaude(Provider):
    name = "claude-haiku"          # must match a key in llmgw.cost.PRICES

    def complete(self, prompt, *, max_tokens=512):
        try:
            resp = self._client.invoke_model(...)
        except TransientError as exc:
            raise ProviderError(str(exc)) from exc   # retryable → router fails over
        return Completion(
            text=resp["text"],
            model=self.name,
            usage=Usage(resp["input_tokens"], resp["output_tokens"]),
            provider=self.name,
        )
```

Then add it to the chain in cost order. Prices live in `llmgw/cost.py` as data.

## Design decisions worth arguing with

**The cache is exact-match, not semantic.** A semantic cache gets a higher hit rate by
returning a stored answer for a *similar* prompt — which means it can return a wrong
answer for a different question. An exact cache cannot, so it is safe to enable by
default. Semantic caching belongs behind an explicit flag, and this repo does not
pretend that trade-off away.

**Unknown models are unpriced, not free.** If a model has no entry in the price table,
the ledger records the call under `unpriced_calls` and charges nothing, rather than
guessing. Reporting an unknown model as $0 understates spend, and understated spend is
worse than missing spend.

**Routing policy lives in config, not in logic.** The router never reorders the chain.
If you want different routing, you change the list you passed in — you don't go
reading the router to find out what it decided.

**The breaker has no half-open state.** For a stateless completion call the next
request after cooldown *is* the probe, so a separate half-open ramp adds a state
machine without adding information.

**The clock is monotonic.** Cache TTLs and breaker cooldowns use `time.monotonic()`, so
an NTP correction or a DST change can't expire the cache early or wedge a breaker open.

## Testing

```bash
PYTHONPATH=src python3 -m pytest tests -q
```

19 tests, no network, no API keys, deterministic. Failure modes are tested directly:
provider outage, total outage, circuit opening, circuit recovering after cooldown,
cache expiry, LRU eviction, and unpriced-model accounting.

## Status

Reference implementation, v0.1.0. The routing, caching, failover and accounting are
complete and tested. Real provider adapters (Bedrock, Anthropic, OpenAI) are the
documented extension point above — the mock providers exist so the behaviour that
matters is testable without them.

## Licence

MIT
