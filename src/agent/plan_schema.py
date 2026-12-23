"""Data contracts for stored strategies and execution results."""

import hashlib
import json
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue

from .importer import Text


class Schema(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


PLAN_FORMAT = "step_tool_hints_v1"


class ToolSuggestion(Schema):
    name: Text = Field(pattern=r"^[a-z][a-z0-9_]*$")
    note: Text


class PlanStep(Schema):
    goal: Text
    tools: list[ToolSuggestion] = Field(min_length=1)


class PlanTemplate(Schema):
    """Reusable strategy without request-specific argument values."""
    steps: list[PlanStep] = Field(min_length=1)


class TaskResult(Schema):
    status: Literal["satisfied", "infeasible", "insufficient_data", "failed", "needs_clarification"]
    answer: Text
    # Optional structured facts for later validation and benchmarking.
    data: dict[str, JsonValue] = Field(default_factory=dict)


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def namespace_for(tools, model: str | dict, prompts: list) -> str:
    return digest({"version": 17, "model": model, "prompts": prompts,
        "plan_schema": PlanTemplate.model_json_schema(),
        "tools": [{"name": tool.name, "description": tool.description,
                   "schema": tool.args_schema.model_json_schema()} for tool in tools]})


def canonical(text: str) -> str:
    return " ".join(text.casefold().split())
