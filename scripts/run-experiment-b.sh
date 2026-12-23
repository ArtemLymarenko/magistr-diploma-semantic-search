#!/usr/bin/env bash
# Експеримент B: підняти Qdrant, модельний сервіс і Go, виконати умови, зупинити сервіси.
#
#   scripts/run-experiment-b.sh smoke              # 6 запитів × 3 умови, 1 повтор (results/smoke)
#   scripts/run-experiment-b.sh full               # 45 запитів × 3 умови × 3 повтори (results/runs)
#   scripts/run-experiment-b.sh full --parallel    # умови паралельно (3 процеси)
#
# Змінні: CONDITIONS="D CSTAR C0" (підмножина умов), REPEATS=3,
# THRESHOLD=0.81 (C*: подібність + намір), THRESHOLD_C0=0.86 (C0: лише подібність).
# Обидва пороги обрано в експерименті A одним правилом (results/threshold/summary.json).
set -euo pipefail
cd "$(dirname "$0")/.."

MODE="${1:-}"; PARALLEL="${2:-}"
[[ "$MODE" == smoke || "$MODE" == full ]] || { sed -n '2,9p' "$0"; exit 2; }
CONDITIONS="${CONDITIONS:-D CSTAR C0}"
REPEATS="${REPEATS:-3}"
THRESHOLD="${THRESHOLD:-0.81}"
THRESHOLD_C0="${THRESHOLD_C0:-0.86}"
SMOKE_QUERIES="E1-1 E3-3 E8-2 E9-1 E12-1 E13-2"

# Інструменти, встановлені поза PATH термінала (uv, Homebrew, Go, Docker Desktop).
export PATH="$PATH:$HOME/.local/bin:$HOME/.cargo/bin:/opt/homebrew/bin:/usr/local/bin:/usr/local/go/bin:$HOME/go/bin:/Applications/Docker.app/Contents/Resources/bin"
for tool in go docker curl; do
  command -v "$tool" >/dev/null || { echo "Потрібен $tool (не знайдено в PATH)" >&2; exit 1; }
done
# Пакети з src/ (зокрема нові experiments) доступні й без перевстановлення середовища.
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
if command -v uv >/dev/null; then
  PY=(uv run python)
elif [[ -x .venv/bin/python ]]; then
  PY=(.venv/bin/python)
  echo "uv не знайдено: використовую .venv/bin/python без оновлення залежностей"
else
  echo "Потрібен uv або готове середовище .venv" >&2; exit 1
fi
[[ -f .env ]] || { echo "Немає .env" >&2; exit 1; }

if [[ -z "${PLAN_BUILDER_TOKEN:-}" ]]; then
  PLAN_BUILDER_TOKEN="$(grep -E '^PLAN_BUILDER_TOKEN=' .env | tail -1 | cut -d= -f2- || true)"
fi
if [[ ${#PLAN_BUILDER_TOKEN} -lt 16 ]]; then
  PLAN_BUILDER_TOKEN="$(openssl rand -hex 24)"
  printf '\nPLAN_BUILDER_TOKEN=%s\n' "$PLAN_BUILDER_TOKEN" >> .env
  echo "Додано PLAN_BUILDER_TOKEN у .env"
fi
export PLAN_BUILDER_TOKEN

if [[ -n "$(git status --porcelain --untracked-files=no 2>/dev/null)" ]]; then
  echo "УВАГА: є незакомічені зміни; у run.json буде позначка dirty=true." >&2
fi

STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
if [[ "$MODE" == smoke ]]; then OUT=results/smoke; else OUT=results/runs; fi
LOGS="$OUT/logs-$STAMP"; mkdir -p "$LOGS"
PIDS=()
cleanup() {
  for pid in "${PIDS[@]:-}"; do [[ -n "$pid" ]] && kill "$pid" 2>/dev/null || true; done
  wait 2>/dev/null || true
}
trap cleanup EXIT INT TERM

wait_ready() {  # url seconds name
  for _ in $(seq 1 "$2"); do
    curl -fsS "$1" >/dev/null 2>&1 && { echo "  $3 готовий"; return 0; }
    sleep 1
  done
  echo "$3 не відповідає ($1); див. $LOGS" >&2; exit 1
}

echo "== Сервіси (журнали: $LOGS)"
if [[ "${PY[0]}" == uv ]]; then
  uv sync --quiet --extra gliner --extra model-service --extra benchmark --extra test
fi
docker compose up -d qdrant >/dev/null
wait_ready http://127.0.0.1:6333/readyz 60 Qdrant
"${PY[@]}" -m planner.planner --env-file .env --model gpt-6.2-sol >"$LOGS/planner.log" 2>&1 &
PIDS+=($!)
wait_ready http://127.0.0.1:8092/readyz 300 "Модельний сервіс"
(cd services/plan-builder && go build -o bin/plan-builder ./cmd/plan-builder)
services/plan-builder/bin/plan-builder -interval 0 >"$LOGS/plan-builder.log" 2>&1 &
PIDS+=($!)
wait_ready http://127.0.0.1:8091/readyz 120 "Go plan-builder"

run_condition() {  # name
  local args=(--env-file .env --db data/benchmark/benchmark.sqlite3 --output-root "$OUT")
  case "$1" in
    D)     args+=(--mode direct --label D) ;;
    CSTAR) args+=(--mode cache --label 'C*' --cache-similarity-threshold "$THRESHOLD" --cache-intent-match true) ;;
    C0)    args+=(--mode cache --label C0 --cache-similarity-threshold "$THRESHOLD_C0" --cache-intent-match false) ;;
    *) echo "Невідома умова $1" >&2; return 2 ;;
  esac
  if [[ "$MODE" == smoke ]]; then
    # shellcheck disable=SC2086
    args+=(--repeat 1 --queries $SMOKE_QUERIES)
  else
    args+=(--repeat "$REPEATS" --shuffle --seed 1)
  fi
  echo "== Умова $1"
  if "${PY[@]}" -m experiments "${args[@]}" >"$LOGS/$1.log" 2>&1; then
    echo "  умова $1 завершена"
  else
    echo "  умова $1 завершилась з помилкою; див. $LOGS/$1.log" >&2
    return 1
  fi
}

if [[ "$PARALLEL" == --parallel ]]; then
  JOBS=()
  for c in $CONDITIONS; do run_condition "$c" & JOBS+=($!); done
  status=0; for job in "${JOBS[@]}"; do wait "$job" || status=1; done
  [[ $status == 0 ]] || { echo "Одна з умов завершилась з помилкою; див. $LOGS" >&2; exit 1; }
else
  for c in $CONDITIONS; do run_condition "$c"; done
fi

echo "== Готово. Прогони:"
grep -h "^\[\|failed\|Error" "$LOGS"/*.log | tail -3 || true
ls -1d "$OUT"/2026* | tail -n "$(echo $CONDITIONS | wc -w)"
if [[ "$MODE" == smoke ]]; then
  "${PY[@]}" -m experiments.smoke_check $(ls -1d "$OUT"/2026* | tail -n "$(echo $CONDITIONS | wc -w)")
else
  echo "Далі: uv run python -m experiments.judge <прогони>; uv run python -m experiments.analysis <прогони>"
fi
