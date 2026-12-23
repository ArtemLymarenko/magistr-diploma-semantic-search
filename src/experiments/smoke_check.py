"""Readiness checks after the smoke run of experiment B (6 queries per condition)."""
import json
import sys
from pathlib import Path

from .analysis import load_run, summarize

FULL_RUNS_PER_CONDITION = 45 * 3


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    labels = json.loads(Path("data/benchmark/plan_suitability.json").read_text())["labels"]
    seeds = {json.dumps(i["plan"], sort_keys=True, ensure_ascii=False): i["id"]
             for i in json.loads(Path("data/benchmark/plans.json").read_text())}
    problems, projected = [], 0
    for directory in map(Path, argv):
        run = load_run(directory, labels, seeds, Path("results/judgements"))
        records, stats = run["records"], summarize(run["records"])
        label = run["label"]
        failed = [r["query_id"] for r in records if r["status"] in (None, "failed", "error") or r["tokens"] in (None, 0)]
        if failed:
            problems.append(f"{label}: незавершені або без обліку токенів {failed}")
        if run["mode"] == "cache":
            if len(run["manifest"].get("seed_entries") or {}) != 15:
                problems.append(f"{label}: імпортовано не 15 фіксованих планів")
            e91 = next((r for r in records if r["query_id"] == "E9-1"), None)
            if e91 and (run["manifest"].get("cache_settings") or {}).get("intent_match") and e91["selected_plan"] == "E3":
                problems.append(f"{label}: E9-1 отримав план E3 попри перевірку наміру")
            print(f"{label}: E9-1 → {e91 and (e91['selected_plan'] or 'промах')}")
        projected += (stats["tokens_mean"] or 0) * FULL_RUNS_PER_CONDITION
        print(f"{label}: n={stats['n']} влучання={stats['hit_rate']} хибні={stats['false_hits']} "
              f"токенів/задачу={round(stats['tokens_mean'] or 0)} вартість={round(stats['cost_total'], 4)} USD "
              f"p50={stats['latency_p50']} зупинок infeasible={stats['infeasible_stops']}")
    print(f"Прогноз повного запуску: ≈{projected / 1e6:.1f} млн токенів (за середнім на задачу)")
    if problems:
        print("ПРОБЛЕМИ:\n  " + "\n  ".join(problems))
        return 1
    print("Готово до повного запуску.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
