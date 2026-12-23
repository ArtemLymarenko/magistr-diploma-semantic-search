"""LLM-as-a-judge grading of benchmark answers (blind to the condition).

The judge sees only the user request, the reference answer and the agent
answer. It never receives the mode, cache status, selected plan or traces,
so cache and direct answers are graded identically. Raw run files are not
modified: verdicts are written to ``results/judgements/<run_id>.jsonl``.

    uv run python -m experiments.judge --env-file .env results/runs/<run_id> [...]
"""
import argparse
import hashlib
import json
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

JUDGE_VERSION = "rubric_v3"
CRITERIA = ("conclusion_correct", "constraints_correct", "evidence_correct")
REPEAT_SHARE = 0.10

PROMPT = """Ти — незалежний експерт, який перевіряє відповіді асистента інтернет-магазину
комп'ютерного обладнання. Оціни відповідь за еталоном. Не враховуй стиль, мову чи довжину.

Критерії (кожен true/false):
1. conclusion_correct — підсумковий висновок збігається з еталоном по суті: той самий
   вибраний товар або пропозиція (назва чи ID), ті самі ключові числа (ціна, сума, кількість,
   строк), та сама відповідь «так/ні». Інше формулювання допустиме; інший вибір чи число — ні.
   Якщо еталон каже, що задача нездійсненна або потрібне уточнення, відповідь має дійти
   того самого висновку.
2. constraints_correct — відповідь дотримується всіх обмежень запиту: бюджет, строк доставки,
   валюта, кількість, наявність, заборони (наприклад, «не купуй», «ціни не потрібні»).
   Середовище лише для читання: якщо користувач просить купити, підтверджений підбір
   без фактичного оформлення замовлення вважається виконанням.
3. evidence_correct — конкретні факти у відповіді (ID, ціни, суми, характеристики, строки)
   не суперечать еталону. Еталон короткий: додаткові деталі, яких у ньому немає
   (постачальник, точний строк, інші пропозиції), НЕ є помилкою. Помилка — лише
   розбіжність із фактом еталону (інше число, інший ID, неправильні одиниці) або
   відсутність будь-яких конкретних фактів там, де еталон їх містить.
   Назви інструментів, функцій чи спосіб отримання даних (наприклад, check_budget)
   не є фактами предметної області: інший інструмент із тим самим результатом
   не є помилкою.

Поверни лише JSON: {"conclusion_correct": bool, "constraints_correct": bool,
"evidence_correct": bool, "rationale": "1–2 речення українською"}"""


def fingerprint(row):
    return hashlib.sha256(json.dumps([row["question"], row.get("expected_answer"), row.get("answer")],
                                     ensure_ascii=False).encode()).hexdigest()


def message(row):
    return (f"Запит користувача:\n{row['question']}\n\nЕталонна відповідь:\n{row['expected_answer']}"
            f"\n\nВідповідь асистента:\n{row.get('answer') or '(відповіді немає)'}")


def parse(raw):
    data = json.loads(raw)
    verdict = {name: data[name] for name in CRITERIA}
    if not all(isinstance(value, bool) for value in verdict.values()):
        raise ValueError("Judge returned non-boolean verdicts")
    verdict["rationale"] = str(data.get("rationale", ""))[:1000]
    verdict["correct"] = all(verdict[name] for name in CRITERIA)
    return verdict


def openai_judge(model, api_key):
    from openai import OpenAI
    client = OpenAI(api_key=api_key, timeout=120, max_retries=4)

    def call(row):
        response = client.chat.completions.create(model=model, response_format={"type": "json_object"},
            messages=[{"role": "system", "content": PROMPT}, {"role": "user", "content": message(row)}])
        usage = response.usage.model_dump() if response.usage else None
        return response.choices[0].message.content, response.model, usage
    return call


def grade(row, call, attempt):
    if not row.get("answer"):
        # Missing answers (timeouts, crashes) are incorrect without a model call.
        verdict = {name: False for name in CRITERIA} | {"correct": False, "rationale": "відповідь відсутня"}
        model, usage = None, None
    else:
        raw, model, usage = call(row)
        verdict = parse(raw)
    return {"instance_id": row["instance_id"], "query_id": row["query_id"], "attempt": attempt,
            "fingerprint": fingerprint(row), "judge_version": JUDGE_VERSION, "judge_model": model,
            "usage": usage, "graded_at": datetime.now(timezone.utc).isoformat(), **verdict}


def judge_run(directory, out_root, call, workers=4, repeat_share=REPEAT_SHARE, seed=13):
    rows = [r for r in json.loads((directory / "results.json").read_text()) if r.get("phase", "evaluation") == "evaluation"]
    out_root.mkdir(parents=True, exist_ok=True)
    path = out_root / f"{directory.name}.jsonl"
    done = set()
    if path.exists():
        # Only verdicts of the current rubric count; a rubric change re-grades everything.
        done = {(v["fingerprint"], v["attempt"]) for v in map(json.loads, path.read_text().splitlines())
                if v and v.get("judge_version") == JUDGE_VERSION}
    rng = random.Random(f"{seed}:{directory.name}")
    repeated = set(rng.sample([r["instance_id"] for r in rows], k=max(1, round(len(rows) * repeat_share))))
    jobs = [(row, attempt) for row in rows for attempt in ((1, 2) if row["instance_id"] in repeated else (1,))
            if (fingerprint(row), attempt) not in done]
    # Blind order: shuffle so neighbouring calls do not reveal the run order.
    rng.shuffle(jobs)
    with ThreadPoolExecutor(max_workers=workers) as pool, path.open("a", encoding="utf-8") as stream:
        for verdict in pool.map(lambda job: grade(job[0], call, job[1]), jobs):
            stream.write(json.dumps(verdict, ensure_ascii=False) + "\n")
            stream.flush()
    return path, len(jobs)


def load_verdicts(path, version=JUDGE_VERSION):
    """First-attempt verdict per instance (current rubric) plus agreement on repeated items."""
    verdicts = [v for v in (json.loads(line) for line in Path(path).read_text().splitlines() if line.strip())
                if v.get("judge_version") == version]
    first = {v["instance_id"]: v for v in verdicts if v["attempt"] == 1}
    second = {v["instance_id"]: v for v in verdicts if v["attempt"] == 2}
    agree = [first[i]["correct"] == second[i]["correct"] for i in second if i in first]
    return first, {"repeated": len(agree), "agreement": sum(agree) / len(agree) if agree else None}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--env-file", type=Path, default=Path(".env"))
    parser.add_argument("--model", default="gpt-6.2-sol", help="judge model, different from the executor")
    parser.add_argument("--out", type=Path, default=Path("results/judgements"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args(argv)
    from agent.config import Settings
    settings = Settings(_env_file=args.env_file)
    if args.model == settings.llm_model:
        parser.error("The judge model must differ from the executor model")
    call = openai_judge(args.model, settings.require_api_key())
    for directory in args.runs:
        path, count = judge_run(directory, args.out, call, args.workers)
        first, stability = load_verdicts(path)
        correct = sum(v["correct"] for v in first.values())
        print(f"{directory.name}: +{count} оцінок; правильних {correct}/{len(first)}; "
              f"узгодженість повторів {stability['agreement']} на {stability['repeated']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
