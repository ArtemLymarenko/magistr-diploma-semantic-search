# Семантичне кешування планів виконання для LLM-агентів

Код і експериментальні матеріали магістерської дисертації
«Метод семантичного кешування запитів до великих мовних моделей з мікросервісною
реалізацією» (КПІ ім. Ігоря Сікорського, ІПСА, кафедра системного проєктування).

Система повторно використовує **план виконання** задачі, а не готову відповідь:
для нового запиту шукається схожий збережений план, агент отримує його як
необов'язкову підказку й заново збирає актуальні факти через інструменти.

```mermaid
flowchart LR
    U[Запит] --> E[Python-виконавець<br/>LangGraph]
    E -->|пошук плану| G[Go plan-builder]
    G -->|нормалізація, вектор, намір| M[Модельний сервіс<br/>Python]
    G --> Q[(Qdrant<br/>запити й плани)]
    E --> T[Предметні інструменти]
    G -. фонове групування та генерація .-> M
```

## Структура

| Шлях | Що містить |
| --- | --- |
| `src/agent/` | Виконавець: граф LangGraph, інструменти, конфігурація, телеметрія |
| `src/agent/cache/` | Пошук плану через Go, нормалізація GLiNER, векторизація, оператор запиту (Intent_Match) |
| `src/planner/` | Модельний HTTP-сервіс: векторизація, оператор запиту, генерація планів LLM |
| `services/plan-builder/` | Go-сервіс: корпус запитів, групування, автоматичний допуск, пошук у Qdrant |
| `src/experiments/` | Експерименти: прогони агента, перебір порогу, незалежний набір, LLM-суддя, аналіз |
| `scripts/` | Скрипт запуску експерименту B (сервіси + умови) |
| `tests/` | Тести Python (`pytest`); тести Go — у `services/plan-builder` |
| `data/benchmark/` | Предметна база, 45 оцінюваних запитів, 15 планів, матриця придатності, незалежний набір |
| `results/` | Результати дисертації: перебір порогу, незалежний набір, прогони експерименту B з трасуваннями, оцінки судді, статистика |

## Запуск

Потрібні Python 3.12 з `uv`, Go 1.25, Docker (для Qdrant), ключ OpenAI у `.env`
(зразок — `.env.example`).

```sh
uv sync --extra gliner --extra model-service --extra benchmark --extra test
docker compose up -d qdrant
export PLAN_BUILDER_TOKEN='довгий-випадковий-локальний-секрет'
uv run python -m planner.planner --env-file .env --model gpt-6-luna   # модельний сервіс
(cd services/plan-builder && go run ./cmd/plan-builder)               # Go-сервіс
uv run hardware-agent --help                                          # виконавець
```

Подробиці Go-сервісу — [services/plan-builder/README.md](services/plan-builder/README.md).

## Валідація результатів дисертації

Збережено остаточні прогони експерименту B від 28.11.2026 (45 запитів × 3 повтори на умову):

| Умова | Прогін |
| --- | --- |
| D — без кешу | `results/runs/20261128T150601Z-direct-e3fba74b` |
| C* — подібність + намір, τ = 0,81 | `results/runs/20261128T155120Z-cache-4967d72c` |
| C0 — лише подібність, τ = 0,86 | `results/runs/20261128T163205Z-cache-11e27082` |

У кожному прогоні: `run.json` (параметри), `results.json`/`results.csv` (рядок на
виконання) і `traces/` (журнал, метрики та результат кожної задачі). Оцінки судді —
`results/judgements/`, підсумкова статистика — `results/experiment-b/`.

Перерахунок статистики зі збережених прогонів не звертається до моделей і не
перезаписує збережені результати:

```sh
uv sync --extra benchmark --extra test
uv run python -m experiments.analysis \
  results/runs/20261128T150601Z-direct-e3fba74b \
  results/runs/20261128T155120Z-cache-4967d72c \
  results/runs/20261128T163205Z-cache-11e27082 \
  --out /tmp/experiment-b
```

Отриманий `/tmp/experiment-b/summary.json` порівнюється з
`results/experiment-b/summary.json`.

Прогони виконано на коміті `3cc0c36` з попередньої історії репозиторію, яку згодом
об'єднано в один коміт. Після прогонів змінено формат підписів на графіках
(`src/experiments/analysis.py`), вилучено один рядок із
`data/benchmark/plan_suitability.json` та вилучено модулі звітів переддипломної практики
(`report.py`, `charts.py`, `review.py`, `review.js`).

## Повторення експериментів

Ці команди звертаються до платного API і потребують налаштувань із розділу «Запуск».

```sh
uv run python -m experiments.threshold --env-file .env         # A: перебір порогу → results/threshold
uv run python -m experiments.holdout evaluate --env-file .env  # незалежний набір → results/holdout
scripts/run-experiment-b.sh smoke                              # B: димовий тест → results/smoke
scripts/run-experiment-b.sh full [--parallel]                  # B: повний прогін → results/runs
uv run python -m experiments.judge --env-file .env results/runs/<id> ...   # LLM-суддя → results/judgements
uv run python -m experiments.analysis results/runs/<id> ...                # статистика → results/experiment-b
```

## Перевірка

```sh
uv run pytest
(cd services/plan-builder && go vet ./... && go test ./...)
```
