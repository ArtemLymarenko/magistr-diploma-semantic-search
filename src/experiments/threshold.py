"""Offline similarity-threshold sweep for plan selection (no agent execution).

For every evaluation request the same normalization (GLiNER + rules) and
embedding model as the online lookup are applied; cosine similarity is then
computed against every fixed plan. A manual suitability matrix turns each
lookup decision into a correct hit, a false hit, a missed opportunity or a
correct miss. Every request has a suitable plan in the fixed cache, so a
second, "absent-plan" scenario removes the suitable plans of each request:
any hit is then irrelevant, which measures the protection a threshold gives
when the cache holds no applicable strategy. Thresholds are selected on
calibration families and reported on held-out test families.

    uv run --extra gliner --extra benchmark python -m experiments.threshold \
        --env-file .env --out results/threshold
"""
import argparse
import csv
import hashlib
import json
import math
import random
import sys
from dataclasses import dataclass
from pathlib import Path

from .dataset import load_dataset
from agent.cache.intent import INTENT_VERSION, classify, compatible

CALIBRATION = ("E1", "E3", "E5", "E7", "E9", "E11", "E13")
POLICIES = ("similarity", "similarity+intent")


@dataclass(frozen=True)
class Candidate:
    plan_id: str
    similarity: float
    intent: str


def cosine(a, b):
    return sum(x * y for x, y in zip(a, b))


def decide(candidates, query_intent, threshold, policy):
    """Mirror Go lookup: filter, keep scores >= threshold, return the best one."""
    allowed = [c for c in candidates if c.similarity >= threshold and
               (policy == "similarity" or compatible(query_intent, c.intent))]
    return max(allowed, key=lambda c: c.similarity, default=None)


def outcome(choice, suitable):
    if choice is not None:
        return "correct_hit" if choice.plan_id in suitable else "false_hit"
    return "missed" if suitable else "correct_miss"


def summarize(outcomes):
    n = len(outcomes)
    count = {k: sum(o == k for o in outcomes) for k in ("correct_hit", "false_hit", "missed", "correct_miss")}
    hits = count["correct_hit"] + count["false_hit"]
    reusable = count["correct_hit"] + count["missed"]
    precision = count["correct_hit"] / hits if hits else math.nan
    recall = count["correct_hit"] / reusable if reusable else math.nan
    beta2 = 0.25  # F0.5: a false hit costs more than a missed reuse.
    f05 = ((1 + beta2) * precision * recall / (beta2 * precision + recall)
           if hits and reusable and (precision + recall) > 0 else 0.0)
    return {"n": n, **count, "hits": hits,
            "hit_rate": hits / n if n else math.nan,
            "false_hit_share": count["false_hit"] / hits if hits else 0.0,
            "false_hit_rate": count["false_hit"] / n if n else math.nan,
            "precision": precision, "recall": recall, "f05": f05}


def absent_false_hits(candidates, query_intent, suitable, threshold, policy):
    """Hit when the cache lacks every suitable plan for this request."""
    remaining = [c for c in candidates if c.plan_id not in suitable]
    return decide(remaining, query_intent, threshold, policy) is not None


def sweep(queries, candidates, labels, thresholds, policy, subset=None):
    rows = []
    ids = [q for q in queries if subset is None or queries[q]["family_id"] in subset]
    for threshold in thresholds:
        outcomes = [outcome(decide(candidates[q], queries[q]["intent"], threshold, policy),
                            set(labels[q])) for q in ids]
        absent = sum(absent_false_hits(candidates[q], queries[q]["intent"], set(labels[q]), threshold, policy)
                     for q in ids)
        rows.append({"policy": policy, "threshold": round(threshold, 4), **summarize(outcomes),
                     "absent_false_hits": absent,
                     "absent_false_hit_rate": absent / len(ids) if ids else math.nan})
    return rows


def select_threshold(rows, min_precision=0.95, max_absent=0.10):
    """Highest recall with precision >= target and absent-plan false hits <= limit.

    Ties keep the stricter threshold. The selection uses calibration families
    only and never sees test labels.
    """
    eligible = [r for r in rows if r["hits"] and r["precision"] >= min_precision
                and r.get("absent_false_hit_rate", 0.0) <= max_absent]
    if not eligible:
        # The precision target is unreachable: fall back to the best F0.5.
        return max(rows, key=lambda r: (r["f05"], r["threshold"]))["threshold"]
    return max(eligible, key=lambda r: (r["recall"], r["f05"], r["threshold"]))["threshold"]


def bootstrap(queries, candidates, labels, threshold, policy, subset, rounds=2000, seed=7):
    """Family-clustered percentile intervals for hit rate, false-hit share, recall."""
    families = sorted({queries[q]["family_id"] for q in queries if queries[q]["family_id"] in subset})
    by_family = {f: [q for q in queries if queries[q]["family_id"] == f] for f in families}
    rng = random.Random(seed)
    samples = {"hit_rate": [], "false_hit_share": [], "recall": [], "precision": []}
    for _ in range(rounds):
        ids = [q for f in rng.choices(families, k=len(families)) for q in by_family[f]]
        stats = summarize([outcome(decide(candidates[q], queries[q]["intent"], threshold, policy),
                                   set(labels[q])) for q in ids])
        for key in samples:
            if not math.isnan(stats[key]):
                samples[key].append(stats[key])
    def interval(values):
        values = sorted(values)
        if not values:
            return [math.nan, math.nan]
        return [values[int(0.025 * (len(values) - 1))], values[int(0.975 * (len(values) - 1))]]
    return {key: interval(values) for key, values in samples.items()}


class _Usage:
    """Embedding accounting without the full run telemetry."""
    def __init__(self):
        self.metrics, self.tokens, self.calls = {}, 0, 0

    def record_embedding(self, model, tokens, duration, rate=None, error=None):
        self.calls += 1
        self.tokens += tokens or 0


def embed_all(texts, settings, cache_path):
    """Normalize and embed texts once; reuse cached vectors keyed by model and search text."""
    from agent.cache.embeddings import Embedder
    from agent.cache.search_text import GlinerNormalizer
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    normalizer = GlinerNormalizer(settings)
    normalizer.initialize()
    usage, embedder, result = _Usage(), None, {}
    for key, text in texts.items():
        search_text = normalizer.analyze(text).search_text
        digest = hashlib.sha256(f"{settings.cache_embedding_model}\n{search_text}".encode()).hexdigest()
        if digest not in cache:
            embedder = embedder or Embedder(settings, usage)
            cache[digest] = embedder.embed(search_text)
        result[key] = {"search_text": search_text, "vector": cache[digest]}
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(cache))
    return result, usage


def build_candidates(queries, seeds, vectors):
    return {q: [Candidate(s, cosine(vectors[q]["vector"], vectors[s]["vector"]), seeds[s]["intent"])
                for s in seeds] for q in queries}


def charts(rows, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    styles = {"similarity": "-", "similarity+intent": "--"}
    names = {"similarity": "лише подібність", "similarity+intent": "подібність + намір"}
    figure, axis = plt.subplots(figsize=(8, 4.5))
    for policy in POLICIES:
        data = [r for r in rows if r["policy"] == policy and r["subset"] == "all"]
        x = [r["threshold"] for r in data]
        axis.plot(x, [r["hit_rate"] for r in data], styles[policy], color="#1f5fa8",
                  label=f"Частка влучань ({names[policy]})")
        axis.plot(x, [r["false_hit_share"] for r in data], styles[policy], color="#c0392b",
                  label=f"Частка хибних серед влучань ({names[policy]})")
    axis.set_xlabel("Поріг косинусної подібності τ")
    axis.set_ylabel("Частка")
    axis.set_ylim(0, 1.02)
    axis.grid(alpha=.3)
    axis.legend(fontsize=8)
    figure.tight_layout()
    for ext in ("png", "svg"):
        figure.savefig(out / f"threshold-hit-false.{ext}", dpi=200)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(8, 4.5))
    for policy in POLICIES:
        data = [r for r in rows if r["policy"] == policy and r["subset"] == "all"]
        x = [r["threshold"] for r in data]
        axis.plot(x, [r["precision"] for r in data], styles[policy], color="#2e7d32",
                  label=f"Точність ({names[policy]})")
        axis.plot(x, [r["recall"] for r in data], styles[policy], color="#6a1b9a",
                  label=f"Повнота ({names[policy]})")
    axis.set_xlabel("Поріг косинусної подібності τ")
    axis.set_ylabel("Значення")
    axis.set_ylim(0, 1.02)
    axis.grid(alpha=.3)
    axis.legend(fontsize=8)
    figure.tight_layout()
    for ext in ("png", "svg"):
        figure.savefig(out / f"threshold-precision-recall.{ext}", dpi=200)
    plt.close(figure)


def tradeoff_chart(rows, out, selected):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    styles = {"similarity": "-", "similarity+intent": "--"}
    names = {"similarity": "лише подібність", "similarity+intent": "подібність + намір"}
    figure, axis = plt.subplots(figsize=(8, 4.5))
    for policy in POLICIES:
        data = [r for r in rows if r["policy"] == policy and r["subset"] == "all"]
        x = [r["threshold"] for r in data]
        axis.plot(x, [r["recall"] for r in data], styles[policy], color="#1f5fa8",
                  label=f"Повторне використання придатного плану ({names[policy]})")
        axis.plot(x, [r["absent_false_hit_rate"] for r in data], styles[policy], color="#c0392b",
                  label=f"Нерелевантні влучання, якщо плану немає ({names[policy]})")
    for policy, threshold in selected.items():
        axis.axvline(threshold, color="#555", linestyle=styles[policy], linewidth=.8)
    axis.set_xlabel("Поріг косинусної подібності τ")
    axis.set_ylabel("Частка запитів")
    axis.set_ylim(0, 1.02)
    axis.grid(alpha=.3)
    axis.legend(fontsize=8)
    figure.tight_layout()
    for ext in ("png", "svg"):
        figure.savefig(out / f"threshold-tradeoff.{ext}", dpi=200)
    plt.close(figure)


def similarity_chart(pairs, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    good = [p["similarity"] for p in pairs if p["suitable"]]
    bad = [p["similarity"] for p in pairs if not p["suitable"]]
    figure, axis = plt.subplots(figsize=(8, 4.5))
    low = math.floor(min(good + bad) * 20) / 20
    bins = [low + i / 50 for i in range(int(round((1 - low) * 50)) + 1)]
    axis.hist(bad, bins=bins, alpha=.6, color="#c0392b", label="Непридатні пари запит–план")
    axis.hist(good, bins=bins, alpha=.7, color="#1f5fa8", label="Придатні пари запит–план")
    axis.set_xlabel("Косинусна подібність")
    axis.set_ylabel("Кількість пар")
    axis.legend()
    axis.grid(alpha=.3)
    figure.tight_layout()
    for ext in ("png", "svg"):
        figure.savefig(out / f"similarity-distribution.{ext}", dpi=200)
    plt.close(figure)


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--env-file", type=Path, default=Path(".env"))
    parser.add_argument("--questions", type=Path, default=Path("data/benchmark/questions.json"))
    parser.add_argument("--seeds", type=Path, default=Path("data/benchmark/plans.json"))
    parser.add_argument("--labels", type=Path, default=Path("data/benchmark/plan_suitability.json"))
    parser.add_argument("--out", type=Path, default=Path("results/threshold"))
    parser.add_argument("--start", type=float, default=0.60)
    parser.add_argument("--stop", type=float, default=0.95)
    parser.add_argument("--step", type=float, default=0.01)
    parser.add_argument("--min-precision", type=float, default=0.95)
    parser.add_argument("--max-absent", type=float, default=0.10,
                        help="limit of hits when no suitable plan is cached")
    parser.add_argument("--no-charts", action="store_true")
    args = parser.parse_args(argv)

    from agent.config import Settings
    settings = Settings(_env_file=args.env_file)
    questions = load_dataset(args.questions)
    seeds = load_dataset(args.seeds, seeds=True)
    labels = json.loads(args.labels.read_text())["labels"]
    if set(labels) != set(questions) or any(p not in seeds for v in labels.values() for p in v):
        raise ValueError("Suitability labels must cover every question with known plan IDs")
    for item in (*questions.values(), *seeds.values()):
        item["intent"] = classify(item["request"])

    vectors, usage = embed_all({**{k: v["request"] for k, v in questions.items()},
                                **{k: v["request"] for k, v in seeds.items()}},
                               settings, args.out / "embeddings-cache.json")
    candidates = build_candidates(questions, seeds, vectors)
    steps = int(round((args.stop - args.start) / args.step))
    thresholds = [args.start + i * args.step for i in range(steps + 1)]
    test = tuple(sorted({q["family_id"] for q in questions.values()} - set(CALIBRATION)))

    rows, summary = [], {"intent_version": INTENT_VERSION, "embedding_model": settings.cache_embedding_model,
                         "calibration_families": list(CALIBRATION), "test_families": list(test),
                         "min_precision": args.min_precision, "max_absent_false_hit_rate": args.max_absent,
                         "embedding_calls": usage.calls,
                         "embedding_tokens": usage.tokens, "policies": {}}
    for policy in POLICIES:
        per_subset = {name: sweep(questions, candidates, labels, thresholds, policy, subset)
                      for name, subset in (("all", None), ("calibration", set(CALIBRATION)), ("test", set(test)))}
        for name, data in per_subset.items():
            rows.extend({"subset": name, **r} for r in data)
        chosen = select_threshold(per_subset["calibration"], args.min_precision, args.max_absent)
        at = lambda name, t: min(per_subset[name], key=lambda r: abs(r["threshold"] - t))
        summary["policies"][policy] = {
            "selected_threshold": chosen,
            "calibration": at("calibration", chosen),
            "test": at("test", chosen),
            "test_ci95": bootstrap(questions, candidates, labels, chosen, policy, set(test)),
            "reference_0_80": at("all", 0.8),
        }

    pairs = [{"query_id": q, "family_id": questions[q]["family_id"], "query_intent": questions[q]["intent"],
              "plan_id": c.plan_id, "plan_intent": c.intent, "similarity": round(c.similarity, 6),
              "suitable": c.plan_id in labels[q],
              "rank": sorted(candidates[q], key=lambda x: -x.similarity).index(c) + 1}
             for q in questions for c in candidates[q]]
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / "sweep.csv", rows)
    write_csv(args.out / "pairs.csv", pairs)
    (args.out / "search-texts.json").write_text(json.dumps(
        {k: {"search_text": v["search_text"], "intent": (questions.get(k) or seeds[k])["intent"]}
         for k, v in vectors.items()}, ensure_ascii=False, indent=2))
    (args.out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    if not args.no_charts:
        charts(rows, args.out)
        tradeoff_chart(rows, args.out, {p: s["selected_threshold"] for p, s in summary["policies"].items()})
        similarity_chart(pairs, args.out)
    print(json.dumps({p: {"threshold": s["selected_threshold"], "test": {k: s["test"][k] for k in
                          ("hit_rate", "false_hit_share", "precision", "recall", "absent_false_hit_rate")}}
                      for p, s in summary["policies"].items()}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
