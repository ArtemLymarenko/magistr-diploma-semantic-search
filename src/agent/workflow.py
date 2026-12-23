"""One executor with optional hints retrieved from a fixed plan database."""
from typing import Literal

from langgraph.graph import END, START, StateGraph
from .cache.service import PlanCacheService
from .config import Settings
from .db import connect
from .plan_schema import TaskResult, namespace_for
from .pricing import resolve_pricing
from .telemetry import RunTelemetry
from .workflow_nodes import (
    EXECUTOR_PROMPT, INFEASIBLE_LIMIT, TERMINAL_STATUSES, WorkflowNodes, WorkflowState,
    result_tool_schema,
)
from .tools import build_tools

ExecutionMode = Literal["cache", "direct"]


def create_plan_cache(settings, telemetry, *, tools=None, result_tool=None):
    """Use the same cache namespace for execution and fixed benchmark seeds."""
    models = {"executor": settings.llm_model}
    namespace = namespace_for(tools if tools is not None else build_tools(settings.database_path,
        local_latency_ms=settings.tool_local_latency_ms, integration_latency_ms=settings.tool_integration_latency_ms), models,
        [EXECUTOR_PROMPT, result_tool if result_tool is not None else result_tool_schema()])
    return PlanCacheService(settings, telemetry, namespace)


class WorkflowRoutes:
    def __init__(self, mode: ExecutionMode, telemetry):
        self.mode = mode
        self.telemetry = telemetry

    def start(self, state):
        return {"cache": "retrieve", "direct": "initialize_execution"}[self.mode]

    @staticmethod
    def after_retrieve(state):
        return "initialize_execution"

    def after_execution(self, state):
        if state.get("result") is None:
            return "model"
        if state["result"].status in TERMINAL_STATUSES:
            return END
        if (state["result"].status == "infeasible"
                and state.get("infeasible_results", 0) >= INFEASIBLE_LIMIT):
            return END
        if (self.mode == "cache" and self.telemetry.metrics["cache"]["status"] == "hit"
                and not state.get("fallback_direct")):
            return "cache_fallback"
        return "continue_execution"


def build_workflow(settings: Settings, telemetry: RunTelemetry, *, mode: ExecutionMode):
    nodes = WorkflowNodes(settings, telemetry, mode=mode)
    routes = WorkflowRoutes(mode, telemetry)
    graph = StateGraph(WorkflowState)
    graph.add_node("initialize_execution", nodes.initialize_execution)
    graph.add_node("model", nodes.model)
    graph.add_node("tools", nodes.tools)
    graph.add_node("continue_execution", nodes.continue_execution)
    if mode == "cache":
        cache = create_plan_cache(settings, telemetry, tools=nodes.data_tools, result_tool=nodes.result_tool)
        for name, node in (("retrieve", cache.lookup), ("cache_fallback", cache.fallback)):
            graph.add_node(name, node)
        graph.add_conditional_edges("retrieve", routes.after_retrieve)
        graph.add_edge("cache_fallback", "initialize_execution")
    else:
        telemetry.metrics["cache"] = {"status": "disabled", "stored": False}
    graph.add_conditional_edges(START, routes.start)
    graph.add_edge("initialize_execution", "model")
    graph.add_edge("model", "tools")
    graph.add_edge("continue_execution", "model")
    graph.add_conditional_edges("tools", routes.after_execution)
    return graph.compile()


def run_task(request: str, *, mode: ExecutionMode, settings: Settings | None = None,
             telemetry: RunTelemetry | None = None) -> TaskResult:
    """Execute through the same tools and completion protocol in both modes."""
    if not request.strip():
        raise ValueError("Запит не може бути порожнім.")
    if mode not in ("cache", "direct"):
        raise ValueError(f"Невідомий метод: {mode}")
    settings = settings or Settings()
    key = settings.require_api_key()
    own_trace = telemetry is None
    trace = telemetry or RunTelemetry(mode, settings.llm_model, secrets=[key], pricing=resolve_pricing(settings))
    trace.configure_models(settings)
    status = "failed"
    try:
        with connect(settings.database_path, readonly=True):
            pass
        trace.log("DATABASE", settings.database_path.resolve())
        state = build_workflow(settings, trace, mode=mode).invoke({"request": request}, config={
            "recursion_limit": settings.workflow_max_steps, "callbacks": [trace],
        })
        result = state["result"]
        status = result.status
        return result
    finally:
        if own_trace:
            trace.finish(status)
