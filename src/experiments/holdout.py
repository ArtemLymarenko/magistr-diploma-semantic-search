"""Independent hold-out requests for the plan-selection experiment.

``generate`` asks a separate model to write new requests from neutral family
descriptions. The generator never sees the 45 evaluation requests, the fixed
plans, the intent rules or the suitability labels; the prompt, model and raw
response are stored verbatim. Labels follow from the requested design.

``evaluate`` applies the thresholds already selected on the original data
(no tuning on hold-out) and reports both lookup policies.

    uv run python -m experiments.holdout generate --env-file .env
    uv run python -m experiments.holdout evaluate --env-file .env
"""
import argparse
import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from .dataset import load_dataset
from .threshold import POLICIES, build_candidates, decide, embed_all, outcome, summarize
from agent.cache.intent import INTENT_VERSION, classify

DATA = Path("data/benchmark/holdout")
RESULTS = Path("results/holdout")

FAMILIES = {
    "E1": "підбір найдешевшого ноутбука за мінімальними RAM і SSD, бюджетом та строком доставки",
    "E2": "порівняння характеристик (RAM, SSD, порти) двох названих ноутбуків без покупки",
    "E3": "найдешевша гривнева пропозиція однієї названої моделі в наявності з обмеженням строку доставки",
    "E4": "пропозиція названої моделі з найшвидшою доставкою; ціна важлива лише за однакового строку",
    "E5": "підбір найдешевшого монітора за діагоналлю, роздільною здатністю, частотою, бюджетом і доставкою",
    "E6": "перевірка за документацією, чи працюватимуть разом наявні ноутбук, док-станція й монітор із заданими роздільною здатністю, частотою та потужністю заряджання, і які кабелі потрібні; без покупки",
    "E7": "докупівля бракуючих сумісних компонентів робочого місця (монітор, док-станція, кабелі) до вже наявного обладнання за найнижчою ціною в межах бюджету",
    "E8": "закупівля одного або кількох повних робочих місць з нуля: ноутбук, монітор, док-станція, кабелі, найдешевший сумісний комплект у межах бюджету",
    "E9": "максимальна кількість одиниць названої моделі, яку можна отримати в заданий строк, розподіливши закупівлю між постачальниками",
    "E10": "порівняння двох цін того самого товару в різних валютах (гривні та долари), коли курс не відомий",
    "E11": "що документація підтверджує про можливості конкретного кабелю (відео, потужність, довжина) без підбору заміни",
    "E12": "які уточнення потрібні від користувача, якщо він ще не визначив вимог до товару",
    "E13": "розрахунок вартості замовлення за конкретними номерами пропозицій (offer_id) і кількостями: сума, залишки, найдовша доставка",
    "E14": "перелік усіх постачальників названої моделі з гривневими цінами та доставкою без вибору найкращого",
    "E15": "пояснення обмежень порту USB-C конкретного ноутбука за документацією з посиланням на джерело, без покупки",
}

# (family label, variation, surface family for hard negatives)
DESIGN = [
    ("E1", "paraphrase", None), ("E4", "paraphrase", None), ("E6", "paraphrase", None),
    ("E11", "paraphrase", None), ("E14", "paraphrase", None),
    ("E3", "parameters", None), ("E5", "parameters", None), ("E8", "parameters", None),
    ("E10", "parameters", None), ("E13", "parameters", None),
    ("E9", "hard_negative", "E3"), ("E14", "hard_negative", "E9"), ("E6", "hard_negative", "E15"),
    ("E3", "hard_negative", "E4"), ("E3", "hard_negative", "E10"),
]
OUT_OF_SCOPE = ["повернення товару", "гарантійний ремонт", "статус уже оформленого замовлення",
                "скасування замовлення", "зміна адреси доставки", "оплата частинами",
                "рахунок для юридичної особи", "несправність ноутбука, який не вмикається",
                "обмін старого ноутбука (trade-in)", "доставка за кордон"]

CATALOG = ("Ноутбуки DemoTech: Work 14, Pro 16, Basic 15, Travel 13, Studio 16, Office 15. "
           "Монітори: Office 27, Game 27, Office 24, Creator 27. Док-станції: Dock 65, Dock 100. "
           "Кабелі: DP Cable, USB-C Cable, USB-C Video 65 Cable, USB-C Video 100 Cable. "
           "Номери пропозицій (offer_id) — чотиризначні, від 1001 до 5001. Валюти: UAH, USD.")

PROMPT = """Ти готуєш тестові звернення користувачів до асистента інтернет-магазину комп'ютерного обладнання.
Пиши українською, природно й різноманітно, як реальні люди: 1–2 речення, конкретні моделі й числа.
Не копіюй формулювань з опису задачі. Використовуй лише товари з каталогу.

Каталог: {catalog}

Частина А. Для кожного пункту напиши одне звернення.
- paraphrase: звичайне звернення до вказаної задачі, своїми словами.
- parameters: звернення до вказаної задачі з іншими моделями, числами чи обмеженнями, ніж зазвичай.
- hard_negative: звернення, яке на перший погляд схоже на «зовнішню задачу» (ті самі товари, схожі слова),
  але насправді користувач хоче розв'язати «справжню задачу». Мета має бути однозначною.

{items}

Частина Б. Напиши по одному зверненню на кожну тему. Ці звернення стосуються магазину,
але не є підбором, порівнянням, перевіркою сумісності, документацією чи розрахунком замовлення:
{topics}

Поверни JSON: {{"part_a": [{{"n": номер, "question": "..."}}], "part_b": [{{"n": номер, "question": "..."}}]}}"""


def build_prompt():
    items = []
    for n, (family, variation, surface) in enumerate(DESIGN, 1):
        if variation == "hard_negative":
            items.append(f"{n}. hard_negative — зовнішня задача: {FAMILIES[surface]}; "
                         f"справжня задача: {FAMILIES[family]}")
        else:
            items.append(f"{n}. {variation} — задача: {FAMILIES[family]}")
    topics = "\n".join(f"{n}. {topic}" for n, topic in enumerate(OUT_OF_SCOPE, 1))
    return PROMPT.format(catalog=CATALOG, items="\n".join(items), topics=topics)


def generate(args, settings):
    from openai import OpenAI
    prompt = build_prompt()
    client = OpenAI(api_key=settings.require_api_key(), timeout=120, max_retries=2)
    response = client.chat.completions.create(model=args.model, response_format={"type": "json_object"},
                                              messages=[{"role": "user", "content": prompt}])
    raw = response.choices[0].message.content
    data = json.loads(raw)
    a = {item["n"]: item["question"].strip() for item in data["part_a"]}
    b = {item["n"]: item["question"].strip() for item in data["part_b"]}
    if sorted(a) != list(range(1, len(DESIGN) + 1)) or sorted(b) != list(range(1, len(OUT_OF_SCOPE) + 1)):
        raise ValueError("Generator returned an incomplete set")
    questions = [{"id": f"H{n}", "question": a[n], "family_id": family, "variation": variation,
                  "surface_family": surface, "labels": [family]}
                 for n, (family, variation, surface) in enumerate(DESIGN, 1)]
    questions += [{"id": f"O{n}", "question": b[n], "family_id": None, "variation": "out_of_scope",
                   "surface_family": None, "labels": [], "topic": OUT_OF_SCOPE[n - 1]}
                  for n in range(1, len(OUT_OF_SCOPE) + 1)]
    args.data.mkdir(parents=True, exist_ok=True)
    (args.data / "questions.json").write_text(json.dumps(questions, ensure_ascii=False, indent=2))
    (args.data / "generation.json").write_text(json.dumps({
        "created_at": datetime.now(timezone.utc).isoformat(), "model": args.model,
        "response_model": response.model, "prompt": prompt, "raw_response": raw,
        "usage": response.usage.model_dump() if response.usage else None,
        "note": "Generator saw only neutral family descriptions and the catalog; "
                "no evaluation requests, plans, intent rules or labels."}, ensure_ascii=False, indent=2))
    for item in questions:
        print(item["id"], item["variation"], item["labels"], item["question"])
    return 0


def evaluate(args, settings):
    questions = json.loads((args.data / "questions.json").read_text())
    args.out.mkdir(parents=True, exist_ok=True)
    seeds = load_dataset(args.seeds, seeds=True)
    for item in seeds.values():
        item["intent"] = classify(item["request"])
    queries = {q["id"]: {**q, "request": q["question"], "intent": classify(q["question"])} for q in questions}
    vectors, usage = embed_all({**{k: v["request"] for k, v in queries.items()},
                                **{k: v["request"] for k, v in seeds.items()}},
                               settings, args.out / "embeddings-cache.json")
    candidates = build_candidates(queries, seeds, vectors)
    selected = json.loads(args.summary.read_text())["policies"]
    groups = {"in_scope": [q for q in queries if queries[q]["labels"]],
              "hard_negative": [q for q in queries if queries[q]["variation"] == "hard_negative"],
              "out_of_scope": [q for q in queries if not queries[q]["labels"]]}
    report, rows = {"intent_version": INTENT_VERSION, "embedding_calls": usage.calls,
                    "embedding_tokens": usage.tokens, "policies": {}}, []
    for policy in POLICIES:
        report["policies"][policy] = {}
        for threshold in sorted({selected[policy]["selected_threshold"], 0.80}):
            entry = {}
            for name, ids in groups.items():
                outcomes = [outcome(decide(candidates[q], queries[q]["intent"], threshold, policy),
                                    set(queries[q]["labels"])) for q in ids]
                entry[name] = summarize(outcomes)
            report["policies"][policy][str(threshold)] = entry
        threshold = selected[policy]["selected_threshold"]
        for q, item in queries.items():
            choice = decide(candidates[q], item["intent"], threshold, policy)
            best = max(candidates[q], key=lambda c: c.similarity)
            rows.append({"policy": policy, "threshold": threshold, "id": q, "variation": item["variation"],
                         "labels": " ".join(item["labels"]), "query_intent": item["intent"],
                         "selected": choice.plan_id if choice else "", "selected_similarity":
                         round(choice.similarity, 4) if choice else "", "top_plan": best.plan_id,
                         "top_similarity": round(best.similarity, 4),
                         "outcome": outcome(choice, set(item["labels"]))})
    # Report-only curve: thresholds are NOT re-selected on hold-out data.
    curve = []
    for policy in POLICIES:
        for step in range(36):
            threshold = round(0.60 + step * 0.01, 2)
            entry = {"policy": policy, "threshold": threshold}
            for name, ids in groups.items():
                stats = summarize([outcome(decide(candidates[q], queries[q]["intent"], threshold, policy),
                                           set(queries[q]["labels"])) for q in ids])
                entry.update({f"{name}_{k}": stats[k] for k in ("correct_hit", "false_hit", "missed", "correct_miss")})
            curve.append(entry)
    with (args.out / "sweep.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(curve[0]))
        writer.writeheader()
        writer.writerows(curve)
    intent_accuracy = {q: queries[q]["intent"] == seeds[queries[q]["labels"][0]]["intent"]
                       for q in groups["in_scope"]}
    report["intent_accuracy_in_scope"] = sum(intent_accuracy.values()) / len(intent_accuracy)
    report["intent_errors"] = {q: {"predicted": queries[q]["intent"],
                                   "expected": seeds[queries[q]["labels"][0]]["intent"]}
                               for q, ok in intent_accuracy.items() if not ok}
    with (args.out / "decisions.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.out / "evaluation.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    for policy, by_threshold in report["policies"].items():
        for threshold, entry in by_threshold.items():
            print(policy, threshold, {name: {k: entry[name][k] for k in ("n", "correct_hit", "false_hit",
                  "missed", "correct_miss")} for name in entry})
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("generate", "evaluate", "prompt"))
    parser.add_argument("--env-file", type=Path, default=Path(".env"))
    parser.add_argument("--model", default="gpt-6.2-sol", help="generator, different from the executor model")
    parser.add_argument("--data", type=Path, default=DATA, help="generated requests and provenance")
    parser.add_argument("--out", type=Path, default=RESULTS, help="evaluation results")
    parser.add_argument("--seeds", type=Path, default=Path("data/benchmark/plans.json"))
    parser.add_argument("--summary", type=Path, default=Path("results/threshold/summary.json"))
    args = parser.parse_args(argv)
    if args.command == "prompt":
        print(build_prompt())
        return 0
    from agent.config import Settings
    settings = Settings(_env_file=args.env_file)
    if args.command == "generate" and (args.data / "questions.json").exists():
        raise SystemExit("Hold-out set already exists; it must not be regenerated after inspection")
    return (generate if args.command == "generate" else evaluate)(args, settings)


if __name__ == "__main__":
    sys.exit(main())
