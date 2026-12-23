from pathlib import Path

from agent.tools import build_tools, money

DB = Path(__file__).resolve().parents[1] / "data" / "benchmark" / "benchmark.sqlite3"


def test_money_formats_minor_units():
    assert money(280000, "UAH") == "2 800,00 UAH"
    assert money(8720000, "UAH") == "87 200,00 UAH"
    assert money(-5, "UAH") == "-0,05 UAH"
    assert money(None, "UAH") is None


def test_check_budget_returns_display_values():
    tools = {tool.name: tool for tool in build_tools(DB, local_latency_ms=0, integration_latency_ms=0)}
    offers = tools["search_offers"].invoke({"currency": "UAH", "limit": 1})["offers"]
    offer = offers[0]
    assert offer["price_display"] == money(offer["price_minor"], "UAH")
    budget = offer["price_minor"] + 123456
    result = tools["check_budget"].invoke({"items": [{"offer_id": offer["id"], "quantity": 1}],
                                           "budget_minor": budget, "currency": "UAH"})
    assert result["remaining_minor"] == 123456
    assert result["remaining_display"] == "1 234,56 UAH"
