from experiments.threshold import Candidate, absent_false_hits, decide, outcome, select_threshold, summarize


def candidates():
    return [Candidate("E3", 0.86, "cheapest"), Candidate("E9", 0.84, "max_quantity")]


def test_decision_mirrors_go_lookup():
    assert decide(candidates(), "max_quantity", 0.80, "similarity").plan_id == "E3"
    assert decide(candidates(), "max_quantity", 0.80, "similarity+intent").plan_id == "E9"
    assert decide(candidates(), "max_quantity", 0.90, "similarity") is None


def test_outcomes_and_metrics():
    assert outcome(Candidate("E3", .9, "x"), {"E9"}) == "false_hit"
    assert outcome(None, {"E9"}) == "missed"
    assert outcome(None, set()) == "correct_miss"
    stats = summarize(["correct_hit", "correct_hit", "false_hit", "missed"])
    assert stats["hit_rate"] == 0.75
    assert abs(stats["false_hit_share"] - 1 / 3) < 1e-9
    assert abs(stats["recall"] - 2 / 3) < 1e-9


def test_threshold_selection_prefers_recall_under_precision_target():
    rows = [
        {"threshold": 0.7, "hits": 10, "precision": 0.80, "recall": 1.0, "f05": 0.83},
        {"threshold": 0.8, "hits": 8, "precision": 1.00, "recall": 0.9, "f05": 0.97},
        {"threshold": 0.9, "hits": 4, "precision": 1.00, "recall": 0.5, "f05": 0.83},
    ]
    assert select_threshold(rows, 0.95) == 0.8
    assert select_threshold(rows, 1.01) == 0.8  # unreachable target: best F0.5


def test_absent_plan_scenario_counts_irrelevant_hits():
    assert absent_false_hits(candidates(), "max_quantity", {"E9"}, 0.80, "similarity")
    assert not absent_false_hits(candidates(), "max_quantity", {"E9"}, 0.80, "similarity+intent")


def test_selection_respects_absent_plan_limit():
    rows = [
        {"threshold": 0.7, "hits": 10, "precision": 1.0, "recall": 1.0, "f05": 1.0, "absent_false_hit_rate": 0.4},
        {"threshold": 0.85, "hits": 6, "precision": 1.0, "recall": 0.6, "f05": 0.88, "absent_false_hit_rate": 0.05},
    ]
    assert select_threshold(rows, 0.95, 0.10) == 0.85
