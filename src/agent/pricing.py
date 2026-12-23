"""Versioned Standard API rate snapshot; all prices are USD per 1M tokens."""

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class TokenPricing:
    input: float
    cached_input: float
    output: float
    cache_write: float | None = None
    source: str = "configuration"
    checked_at: str | None = None
    long_context_threshold: int | None = None

    def estimate(self, usage: dict, *, service_tier: str | None = None) -> dict | None:
        # Built-in rates describe Standard processing. Custom rates are caller-supplied.
        if self.source != "configuration" and service_tier not in (None, "default", "auto"):
            return None
        input_tokens, output_tokens = usage.get("input_tokens"), usage.get("output_tokens")
        details = usage.get("input_token_details") or {}
        cached = sum(value or 0 for key, value in details.items() if key == "cache_read" or key.endswith("_cache_read"))
        writes = sum(value or 0 for key, value in details.items() if key == "cache_creation" or key.endswith("_cache_creation"))
        counts = (input_tokens, output_tokens, cached, writes)
        if any(not isinstance(value, int) or value < 0 for value in counts):
            return None
        if cached + writes > input_tokens or (writes and self.cache_write is None):
            return None
        long = self.long_context_threshold is not None and input_tokens > self.long_context_threshold
        input_multiplier, output_multiplier = (2, 1.5) if long else (1, 1)
        cost = {
            "uncached_input_usd": (input_tokens - cached - writes) * self.input * input_multiplier / 1_000_000,
            "cached_input_usd": cached * self.cached_input * input_multiplier / 1_000_000,
            "cache_write_usd": writes * (self.cache_write or 0) * input_multiplier / 1_000_000,
            # Reasoning is already part of output_tokens; do not add it again.
            "output_usd": output_tokens * self.output * output_multiplier / 1_000_000,
        }
        cost["total_usd"] = sum(cost.values())
        return {key: round(value, 12) for key, value in cost.items()}

    def metadata(self):
        return asdict(self)


# Official model pages checked on 2026-10-06. No inferred prices for other names.
PRICES = {
    "gpt-6-luna": TokenPricing(0.10, 0.01, 0.50, 0.125,
        source="https://developers.openai.com/api/docs/models/gpt-6-luna",
        checked_at="2026-10-06", long_context_threshold=272_000),
    "gpt-6-sol": TokenPricing(2, 0.2, 10, 2.5,
       source="https://developers.openai.com/api/docs/models/gpt-6-sol",
       checked_at="2026-10-06", long_context_threshold=272_000),
    "gpt-4.1-mini": TokenPricing(0.40, 0.10, 1.60,
        source="https://developers.openai.com/api/docs/models/gpt-4.1-mini", checked_at="2026-10-06"),
}


def resolve_pricing(settings, model=None):
    model = model or settings.llm_model
    if rates := settings.cost_model_rates.get(model):
        return TokenPricing(rates.input, rates.cached_input, rates.output, rates.cache_write)
    if model == settings.llm_model and settings.cost_input_per_million is not None:
        return TokenPricing(settings.cost_input_per_million, settings.cost_cached_input_per_million,
                            settings.cost_output_per_million, settings.cost_cache_write_per_million)
    return PRICES.get(model)
