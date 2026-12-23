from types import SimpleNamespace

from langchain_core.messages import AIMessage
from langgraph.graph import END

from agent.plan_schema import TaskResult
from agent.workflow import WorkflowRoutes
from agent.workflow_nodes import INFEASIBLE_LIMIT, WorkflowNodes


class Telemetry:
    def __init__(self, status="miss"):
        self.metrics = {"cache": {"status": status}, "execution_retries": 0, "result_retries": 0}

    def log(self, *args):
        pass


def submit(status):
    return AIMessage(content="", tool_calls=[{"id": "call-1", "name": "submit_result",
        "args": {"status": status, "answer": "Операції купівлі немає; підбір підтверджено."}}])


def nodes(telemetry):
    node = WorkflowNodes.__new__(WorkflowNodes)
    node.telemetry = telemetry
    return node


def test_repeated_infeasible_stops_execution():
    telemetry = Telemetry()
    node, routes = nodes(telemetry), WorkflowRoutes("direct", telemetry)
    state = {"messages": [submit("infeasible")]}
    first = node.tools(state, {})
    assert first["infeasible_results"] == 1
    assert routes.after_execution({**state, **first}) == "continue_execution"
    state = {"messages": [submit("infeasible")], "infeasible_results": 1}
    second = node.tools(state, {})
    assert second["infeasible_results"] == INFEASIBLE_LIMIT
    assert routes.after_execution({**state, **second}) == END
    assert telemetry.metrics["infeasible_stop"] is True


def test_first_unsatisfied_result_after_hit_falls_back():
    telemetry = Telemetry("hit")
    routes = WorkflowRoutes("cache", telemetry)
    state = {"result": TaskResult(status="infeasible", answer="x"), "infeasible_results": 1}
    assert routes.after_execution(state) == "cache_fallback"


def test_terminal_statuses_end():
    routes = WorkflowRoutes("direct", Telemetry())
    for status in ("satisfied", "needs_clarification"):
        assert routes.after_execution({"result": TaskResult(status=status, answer="x")}) == END
