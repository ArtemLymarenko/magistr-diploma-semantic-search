"""Embedding API transport and accounting, independent of storage."""
import math
from time import perf_counter
from openai import OpenAI

def normalized(vector) -> list[float]:
    if not isinstance(vector, list) or not vector or any(isinstance(value, bool) or not isinstance(value, (int, float)) for value in vector):
        raise ValueError("Некоректний embedding-вектор.")
    try:
        vector = [float(value) for value in vector]
        norm = math.sqrt(sum(value * value for value in vector))
    except OverflowError:
        raise ValueError("Некоректний embedding-вектор.") from None
    if not math.isfinite(norm) or norm == 0:
        raise ValueError("Некоректна довжина embedding-вектора.")
    return [value / norm for value in vector]


class Embedder:
    def __init__(self, settings, telemetry):
        self.settings, self.telemetry = settings, telemetry
        self.client = OpenAI(api_key=settings.require_api_key(), timeout=60, max_retries=2)

    def embed(self, text: str):
        started = perf_counter()
        try:
            response = self.client.embeddings.create(input=text, model=self.settings.cache_embedding_model, encoding_format="float")
        except Exception as error:
            self.telemetry.record_embedding(self.settings.cache_embedding_model, None, perf_counter() - started,
                rate=self.settings.cost_embedding_per_million, error=type(error).__name__)
            raise
        tokens = getattr(getattr(response, "usage", None), "prompt_tokens", None)
        self.telemetry.record_embedding(self.settings.cache_embedding_model, tokens, perf_counter() - started,
                                       rate=self.settings.cost_embedding_per_million)
        if len(response.data) != 1:
            raise ValueError("API повернув некоректний embedding.")
        return normalized(response.data[0].embedding)
