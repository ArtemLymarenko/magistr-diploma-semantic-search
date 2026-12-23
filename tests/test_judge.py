import json

from experiments.judge import CRITERIA, judge_run, load_verdicts, message


def make_run(tmp_path, rows):
    directory = tmp_path / "20261201T000000Z-cache-test"
    directory.mkdir()
    (directory / "results.json").write_text(json.dumps(rows, ensure_ascii=False))
    return directory


def rows(n=20):
    return [{"instance_id": f"E{i}-1", "query_id": f"E{i}-1", "phase": "evaluation", "mode": "cache",
             "cache_status": "hit", "question": f"q{i}", "expected_answer": f"e{i}",
             "answer": f"a{i}" if i % 5 else None} for i in range(1, n + 1)]


def test_judge_is_blind_to_condition():
    text = message(rows()[0])
    for leaked in ("cache", "hit", "mode", "plan"):
        assert leaked not in text


def test_judge_run_resumes_and_repeats_share(tmp_path):
    calls = []

    def fake(row):
        calls.append(row["instance_id"])
        verdict = {name: row["instance_id"] != "E2-1" for name in CRITERIA}
        return json.dumps(verdict | {"rationale": "ok"}), "fake-judge", None

    directory = make_run(tmp_path, rows())
    path, first_count = judge_run(directory, tmp_path / "out", fake, workers=2)
    assert first_count == 22  # 20 answers + 10 % graded twice
    first, stability = load_verdicts(path)
    assert len(first) == 20 and stability["repeated"] == 2 and stability["agreement"] == 1.0
    assert first["E5-1"]["correct"] is False and first["E5-1"]["judge_model"] is None  # no answer
    assert first["E2-1"]["correct"] is False and first["E1-1"]["correct"] is True
    _, second_count = judge_run(directory, tmp_path / "out", fake, workers=2)
    assert second_count == 0  # already graded
    assert "E5-1" not in calls and "E10-1" not in calls


def test_paired_difference_uses_query_means_and_families():
    from experiments.analysis import paired_difference
    control = [{"query_id": f"E{i}-1", "tokens": 100} for i in range(1, 6)]
    treatment = [{"query_id": f"E{i}-1", "tokens": t} for i, t in zip(range(1, 6), (60, 60, 60, 60, 60))]
    treatment += [{"query_id": "E1-1", "tokens": 80}]  # second repeat averages to 70
    result = paired_difference(treatment, control, "tokens", rounds=200)
    assert result["queries"] == 5
    assert abs(result["difference"] - (-38)) < 1e-9
    assert result["ci95"][0] <= -38 <= result["ci95"][1]


def test_hit_only_comparison_restricts_queries():
    from experiments.analysis import hit_queries, paired_difference
    control = [{"query_id": q, "tokens": 100, "hit": False} for q in ("E1-1", "E2-1")]
    treatment = [{"query_id": "E1-1", "tokens": 50, "hit": True}, {"query_id": "E2-1", "tokens": 100, "hit": False}]
    assert hit_queries(treatment) == {"E1-1"}
    assert paired_difference(treatment, control, "tokens", rounds=50, only={"E1-1"})["difference"] == -50
    assert paired_difference(treatment, control, "tokens", rounds=50)["difference"] == -25
