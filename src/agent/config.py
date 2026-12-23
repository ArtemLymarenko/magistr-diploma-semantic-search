from pathlib import Path
import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class ModelRates(BaseModel):
    model_config = ConfigDict(extra="forbid")
    input: float = Field(ge=0, allow_inf_nan=False)
    cached_input: float = Field(ge=0, allow_inf_nan=False)
    output: float = Field(ge=0, allow_inf_nan=False)
    cache_write: float | None = Field(default=None, ge=0, allow_inf_nan=False)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    llm_provider: Literal["openai"] = "openai"
    llm_model: str = Field(default="gpt-4.1-mini", min_length=1)
    llm_prompt_cache_policy: Literal["disabled", "direct_disabled", "default"] = "default"
    cost_model_rates: dict[str, ModelRates] = Field(default_factory=dict)
    openai_api_key: SecretStr | None = None
    database_path: Path = Path("data/hardware.sqlite3")
    workflow_max_steps: int = Field(default=100, ge=2, le=1000)
    tool_local_latency_ms: float = Field(default=20, ge=0, le=10000, allow_inf_nan=False)
    tool_integration_latency_ms: float = Field(default=150, ge=0, le=10000, allow_inf_nan=False)
    cache_scope: str | None = Field(default=None, min_length=1)
    cache_go_url: str = 'http://localhost:8091'
    cache_go_timeout_seconds: float = Field(default=65, gt=0, le=120, allow_inf_nan=False)
    plan_builder_token: SecretStr | None = None
    cache_gliner_model: str = Field(default="urchade/gliner_multi-v2.1", min_length=1)
    cache_gliner_local_files_only: bool = False
    cache_gliner_revision: str | None = None
    cache_gliner_threshold: float = Field(default=0.3, ge=0, le=1, allow_inf_nan=False)
    cache_ttl_seconds: int = Field(default=86400, ge=1)
    cache_embedding_model: str = Field(default="text-embedding-3-large", min_length=1)
    cache_similarity_threshold: float = Field(default=0.80, ge=-1, le=1, allow_inf_nan=False)
    cache_top_k: int = Field(default=5, ge=1, le=20)
    # Intent_Match: plans must share the rule-based request operator.
    cache_intent_match: bool = True
    cost_embedding_per_million: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    cost_input_per_million: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    cost_cached_input_per_million: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    cost_output_per_million: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    cost_cache_write_per_million: float | None = Field(default=None, ge=0, allow_inf_nan=False)

    @model_validator(mode="after")
    def validate_cost_rates(self):
        values = (self.cost_input_per_million, self.cost_cached_input_per_million, self.cost_output_per_million)
        if any(value is not None for value in values) or self.cost_cache_write_per_million is not None:
            if any(value is None for value in values):
                raise ValueError("Для власного cost задайте всі три тарифи: COST_INPUT_PER_MILLION, COST_CACHED_INPUT_PER_MILLION, COST_OUTPUT_PER_MILLION.")
        return self

    def require_api_key(self) -> str:
        if not self.openai_api_key or not self.openai_api_key.get_secret_value().strip():
            raise ValueError("Задайте OPENAI_API_KEY у середовищі або .env.")
        return self.openai_api_key.get_secret_value()

    def prompt_cache_policy(self, mode: str) -> str:
        if self.llm_prompt_cache_policy == "direct_disabled":
            return "disabled" if mode == "direct" else "default"
        return self.llm_prompt_cache_policy

    def prompt_cache_options(self, mode: str) -> dict | None:
        if self.prompt_cache_policy(mode) != "disabled":
            return None
        version = re.match(r"^gpt-(\d+)(?:\.(\d+))?(?:-|$)", self.llm_model)
        if not version or (int(version[1]), int(version[2] or 0)) < (5, 6):
            raise ValueError(
                f"Модель {self.llm_model} не підтримує вимкнення API prompt cache. "
                "Цей режим потребує GPT-5.6 або новішої моделі; "
                "LLM_PROMPT_CACHE_POLICY=default явно дозволяє автоматичний кеш для старіших моделей."
            )
        # No explicit breakpoints are placed in workflow messages or tool definitions.
        return {"mode": "explicit"}
