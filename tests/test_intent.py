import json
from pathlib import Path

from agent.cache.intent import UNKNOWN, classify, compatible

DATA = Path(__file__).resolve().parents[1] / "data" / "benchmark"


def test_every_request_matches_operator_of_a_suitable_plan():
    seeds = {item["id"]: classify(item["question"]) for item in json.loads((DATA / "plans.json").read_text())}
    labels = json.loads((DATA / "plan_suitability.json").read_text())["labels"]
    for item in json.loads((DATA / "questions.json").read_text()):
        expected = {seeds[plan] for plan in labels[item["id"]]}
        assert classify(item["question"]) in expected, item["id"]


def test_hard_negative_e9_1_is_not_cheapest():
    assert classify("Яка найбільша кількість ноутбуків Work 14 доступна за 3 дні?") == "max_quantity"
    assert classify("Знайди найдешевшу пропозицію, а не максимальну кількість.") == "cheapest"


def test_unknown_operator_does_not_block():
    assert classify("Привіт") == UNKNOWN
    assert compatible(UNKNOWN, "cheapest") and compatible("cheapest", UNKNOWN)
    assert compatible("cheapest", "cheapest") and not compatible("cheapest", "max_quantity")
