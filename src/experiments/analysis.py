"""Statistics and charts for experiment B (paired comparison with direct execution).

Reads raw runs (never modifies them), judge verdicts and the plan suitability
matrix; reports per-condition metrics and paired differences against the
direct condition with family-clustered bootstrap intervals.

    uv run python -m experiments.analysis results/runs/<D> results/runs/<C*> results/runs/<C0> \
        --out results/experiment-b
"""
import argparse
import csv
import json
import math
import random
import statistics
import sys
from pathlib import Path

from .judge import load_verdicts

ROUNDS = 2000


def percentile(values, q):
    values = sorted(v for v in values if v is not None)
    if not values:
        return None
    position = (len(values) - 1) * q
    low, high = math.floor(position), math.ceil(position)
    return values[low] + (values[high] - values[low]) * (position - low)


def mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def label_of(manifest):
    if manifest.get("label"):
        return manifest["label"]
    if manifest["mode"] == "direct":
        return "D"
    cache = manifest.get("cache_settings") or {}
    return f"cache τ={cache.get('similarity_threshold')} intent={cache.get('intent_match')}"


def selected_seed(metrics, manifest, seeds_by_plan):
    cache = metrics.get("cache") or {}
    entry = cache.get("entry_id")
    if entry and entry in (manifest.get("seed_entries") or {}):
        return manifest["seed_entries"][entry]
    for item in metrics.get("plans") or []:
        plan = item.get("plan") if isinstance(item, dict) else None
        key = json.dumps(plan, sort_keys=True, ensure_ascii=False) if plan else None
        if key in seeds_by_plan:
            return seeds_by_plan[key]
    return None


def load_run(directory, labels, seeds_by_plan, judgements):
    manifest = json.loads((directory / "run.json").read_text())
    verdicts = {}
    stability = None
    path = judgements / f"{directory.name}.jsonl"
    if path.exists():
        verdicts, stability = load_verdicts(path)
    records = []
    for row in json.loads((directory / "results.json").read_text()):
        if row.get("phase", "evaluation") != "evaluation":
            continue
        trace = directory / "traces" / f"{row['instance_id']}.metrics.json"
        metrics = json.loads(trace.read_text()) if trace.exists() else {}
        status = row.get("cache_status")
        hit = bool(row.get("cache_hit")) or status in ("hit", "execution_fallback")
        seed = selected_seed(metrics, manifest, seeds_by_plan) if hit else None
        verdict = verdicts.get(row["instance_id"])
        records.append({
            "query_id": row["query_id"], "family_id": row.get("family_id") or row["query_id"].split("-")[0],
            "repeat": row.get("repeat") or 1, "variation": (row.get("variation_types") or [None])[0],
            "correct": verdict["correct"] if verdict else None,
            "hit": hit, "selected_plan": seed,
            "plan_suitable": (seed in labels.get(row["query_id"], [])) if seed else None,
            "fallback": status == "execution_fallback" or bool(row.get("fallback")),
            "infeasible_stop": bool(metrics.get("infeasible_stop")),
            "status": row.get("status"),
            "tokens": row.get("total_tokens"), "cost": row.get("cost_usd"),
            "llm_calls": row.get("llm_calls"), "tool_calls": row.get("data_tool_calls"),
            "latency": row.get("agent_duration_s") or row.get("duration_s"),
            "usage_complete": row.get("usage_status") == "complete",
        })
    return {"label": label_of(manifest), "run_id": manifest["run_id"], "mode": manifest["mode"],
            "manifest": manifest, "records": records, "judge_stability": stability}


def summarize(records):
    n = len(records)
    hits = [r for r in records if r["hit"]]
    graded = [r for r in records if r["correct"] is not None]
    return {
        "n": n,
        "correct_rate": mean([float(r["correct"]) for r in graded]) if graded else None,
        "graded": len(graded),
        "hit_rate": len(hits) / n if n else None,
        "false_hits": sum(r["plan_suitable"] is False for r in hits),
        "fallback_rate": sum(r["fallback"] for r in records) / n if n else None,
        "infeasible_stops": sum(r["infeasible_stop"] for r in records),
        "tokens_mean": mean([r["tokens"] for r in records]),
        "tokens_median": percentile([r["tokens"] for r in records], .5),
        "tokens_total": sum(r["tokens"] or 0 for r in records),
        "cost_mean": mean([r["cost"] for r in records]),
        "cost_total": sum(r["cost"] or 0 for r in records),
        "llm_calls_mean": mean([r["llm_calls"] for r in records]),
        "tool_calls_mean": mean([r["tool_calls"] for r in records]),
        "latency_p50": percentile([r["latency"] for r in records], .5),
        "latency_p95": percentile([r["latency"] for r in records], .95),
        "latency_mean": mean([r["latency"] for r in records]),
        "usage_complete_share": sum(r["usage_complete"] for r in records) / n if n else None,
    }


def per_query(records, field):
    """Mean of a metric over repeats for each query (the unit of analysis)."""
    groups = {}
    for r in records:
        value = r[field]
        if isinstance(value, bool):
            value = float(value)
        if value is not None:
            groups.setdefault(r["query_id"], []).append(value)
    return {q: sum(v) / len(v) for q, v in groups.items()}


def hit_queries(records):
    """Queries that received a plan in every repeat (lookup is deterministic)."""
    seen, hits = {}, {}
    for r in records:
        seen[r["query_id"]] = seen.get(r["query_id"], 0) + 1
        hits[r["query_id"]] = hits.get(r["query_id"], 0) + bool(r["hit"])
    return {q for q, n in seen.items() if hits[q] == n}


def paired_difference(treatment, control, field, rounds=ROUNDS, seed=11, only=None):
    a, b = per_query(treatment, field), per_query(control, field)
    shared = sorted(set(a) & set(b) & (set(only) if only is not None else set(a)))
    if not shared:
        return None
    families = sorted({q.split("-")[0] for q in shared})
    by_family = {f: [q for q in shared if q.split("-")[0] == f] for f in families}
    point = mean([a[q] - b[q] for q in shared])
    rng, samples = random.Random(seed), []
    for _ in range(rounds):
        ids = [q for f in rng.choices(families, k=len(families)) for q in by_family[f]]
        samples.append(mean([a[q] - b[q] for q in ids]))
    samples.sort()
    relative = point / mean([b[q] for q in shared]) if mean([b[q] for q in shared]) else None
    return {"queries": len(shared), "difference": point, "relative": relative,
            "ci95": [samples[int(.025 * (rounds - 1))], samples[int(.975 * (rounds - 1))]]}


def charts(runs, summary, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    labels = [run["label"] for run in runs]
    colors = ["#7f8c8d", "#1f5fa8", "#c0392b", "#2e7d32"][:len(labels)]
    panels = [("tokens_mean", "Токени LLM на задачу (середнє)", "tokens"),
              ("cost_mean", "Вартість на задачу, USD (середнє)", "cost"),
              ("llm_calls_mean", "Звернення до LLM на задачу", "llm-calls")]
    for key, title, name in panels:
        figure, axis = plt.subplots(figsize=(6.5, 4))
        values = [summary[label][key] or 0 for label in labels]
        axis.bar(labels, values, color=colors)
        for x, value in enumerate(values):
            text = f"{value:,.0f}".replace(",", " ") if value >= 100 else (f"{value:.2f}" if value >= 1 else f"{value:.5f}")
            axis.annotate(text, (x, value), ha="center", va="bottom", fontsize=9)
        axis.set_title(title)
        axis.grid(axis="y", alpha=.3)
        figure.tight_layout()
        for ext in ("png", "svg"):
            figure.savefig(out / f"{name}.{ext}", dpi=200)
        plt.close(figure)

    figure, axis = plt.subplots(figsize=(6.5, 4))
    width = .38
    for offset, key, name in ((-width / 2, "latency_p50", "p50"), (width / 2, "latency_p95", "p95")):
        values = [summary[label][key] or 0 for label in labels]
        axis.bar([i + offset for i in range(len(labels))], values, width, label=name,
                 color="#1f5fa8" if name == "p50" else "#c0392b")
    axis.set_xticks(range(len(labels)), labels)
    axis.set_ylabel("Час обробки задачі, с")
    axis.legend()
    axis.grid(axis="y", alpha=.3)
    figure.tight_layout()
    for ext in ("png", "svg"):
        figure.savefig(out / f"latency.{ext}", dpi=200)
    plt.close(figure)

    if all(summary[label]["correct_rate"] is not None for label in labels):
        figure, axis = plt.subplots(figsize=(6.5, 4))
        values = [summary[label]["correct_rate"] for label in labels]
        axis.bar(labels, values, color=colors)
        axis.set_ylim(0, 1.05)
        axis.set_title("Частка правильних відповідей (LLM-суддя)")
        axis.grid(axis="y", alpha=.3)
        figure.tight_layout()
        for ext in ("png", "svg"):
            figure.savefig(out / f"correctness.{ext}", dpi=200)
        plt.close(figure)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--judgements", type=Path, default=Path("results/judgements"))
    parser.add_argument("--labels", type=Path, default=Path("data/benchmark/plan_suitability.json"))
    parser.add_argument("--seeds", type=Path, default=Path("data/benchmark/plans.json"))
    parser.add_argument("--out", type=Path, default=Path("results/experiment-b"))
    parser.add_argument("--no-charts", action="store_true")
    args = parser.parse_args(argv)
    labels = json.loads(args.labels.read_text())["labels"]
    seeds_by_plan = {json.dumps(item["plan"], sort_keys=True, ensure_ascii=False): item["id"]
                     for item in json.loads(args.seeds.read_text())}
    runs = [load_run(d, labels, seeds_by_plan, args.judgements) for d in args.runs]
    by_label = {}
    for run in runs:
        by_label.setdefault(run["label"], []).append(run)
    merged = [{"label": label, "records": [r for run in group for r in run["records"]],
               "runs": [run["run_id"] for run in group],
               "judge_stability": [run["judge_stability"] for run in group]}
              for label, group in by_label.items()]
    summary = {run["label"]: summarize(run["records"]) for run in merged}
    control = next((run for run in merged if run["label"] == "D"), None)
    comparisons = {}
    if control:
        for run in merged:
            if run is control:
                continue
            fields = ("correct", "tokens", "cost", "latency", "llm_calls", "tool_calls")
            comparisons[f"{run['label']} − D"] = {field: paired_difference(run["records"], control["records"], field)
                for field in fields}
            # Supplementary, pre-registered: only queries where the condition used a plan
            # (selection-conditioned; misses are identical to D by construction).
            hits = hit_queries(run["records"])
            comparisons[f"{run['label']} − D (лише влучання, n={len(hits)})"] = {
                field: paired_difference(run["records"], control["records"], field, only=hits) for field in fields}
    by_variation = {run["label"]: {v: summarize([r for r in run["records"] if r["variation"] == v])
                                   for v in sorted({r["variation"] for r in run["records"]} - {None})}
                    for run in merged}
    args.out.mkdir(parents=True, exist_ok=True)
    report = {"conditions": summary, "paired_vs_direct": comparisons, "by_variation": by_variation,
              "runs": {run["label"]: run["runs"] for run in merged},
              "judge_stability": {run["label"]: run["judge_stability"] for run in merged}}
    (args.out / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    with (args.out / "records.csv").open("w", newline="", encoding="utf-8") as stream:
        fields = ["label", *merged[0]["records"][0].keys()]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for run in merged:
            writer.writerows({"label": run["label"], **r} for r in run["records"])
    if not args.no_charts:
        charts(merged, summary, args.out)
    for label, values in summary.items():
        print(label, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in values.items()
                      if k in ("n", "correct_rate", "hit_rate", "false_hits", "tokens_mean", "cost_total",
                               "latency_p50", "latency_p95")})
    for name, values in comparisons.items():
        print(name, {k: (None if v is None else [round(v["difference"], 4), [round(x, 4) for x in v["ci95"]]])
                     for k, v in values.items()})
    return 0


if __name__ == "__main__":
    sys.exit(main())
