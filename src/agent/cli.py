import argparse
import json
import re
import sqlite3
import sys
from pathlib import Path

from pydantic import ValidationError

from .config import Settings
from .db import initialize
from .importer import import_data, import_documents

def main() -> int:
    parser = argparse.ArgumentParser(description="Агент підбору комп'ютерного обладнання")
    parser.add_argument("--db", type=Path, help="Шлях SQLite (перевизначає DATABASE_PATH)")
    parser.add_argument("--env-file", type=Path, help="Файл налаштувань замість .env")

    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("init-db", help="Створити порожню схему; наявні записи зберігаються")

    data = commands.add_parser("import-data", help="Імпортувати JSON-каталог")
    data.add_argument("path", type=Path)

    docs = commands.add_parser("import-docs", help="Імпортувати Markdown-файл або каталог")
    docs.add_argument("path", type=Path)

    cache = commands.add_parser("cache", help="Пошук готового плану; на miss — пряме виконання")
    direct = commands.add_parser("direct", help="Виконання без планування та кешу")
    for command in (cache, direct):
        command.add_argument("request")
        command.add_argument("--max-steps", type=int, help="Ліміт кроків графа LangGraph")
        command.add_argument("--metrics-file", type=Path, help="Зберегти метрики та стислий журнал у JSON")
    direct.add_argument("--output-format", choices=("text", "json"), default="text",
                        help="Текст answer або повний JSON TaskResult")
    cache.add_argument("--cache-scope", help="Ізольований namespace експерименту (CACHE_SCOPE)")
    cache.add_argument("--cache-gliner-model", help="Модель GLiNER або локальний шлях (CACHE_GLINER_MODEL)")
    cache.add_argument("--cache-gliner-local-files-only", action="store_true", default=None, help="Завантажувати лише локальні ваги GLiNER без мережі")
    cache.add_argument("--cache-gliner-revision", help="Ревізія ваг GLiNER (CACHE_GLINER_REVISION)")
    cache.add_argument("--cache-gliner-threshold", type=float, help="Поріг впевненості GLiNER (CACHE_GLINER_THRESHOLD)")
    cache.add_argument("--cache-similarity-threshold", type=float, help="Мінімальна cosine similarity для повторного використання плану")

    args = parser.parse_args()
    try:
        overrides = {"database_path": args.db} if args.db else {}
        if args.env_file is not None:
            if not args.env_file.is_file():
                raise ValueError(f"Файл налаштувань не знайдено: {args.env_file}")
            overrides["_env_file"] = args.env_file
        if args.command in ("cache", "direct"):
            if args.max_steps is not None:
                overrides["workflow_max_steps"] = args.max_steps
        if args.command == "cache":
            for name in ("cache_scope", "cache_gliner_model", "cache_gliner_revision", "cache_gliner_local_files_only", "cache_gliner_threshold", "cache_similarity_threshold"):
                value = getattr(args, name)
                if value is not None:
                    overrides[name] = value

        settings = Settings(**overrides)
        if args.command == "init-db":
            initialize(settings.database_path)
            print(f"Схему ініціалізовано: {settings.database_path}")
        elif args.command == "import-data":
            print(json.dumps(import_data(args.path, settings.database_path), ensure_ascii=False))
        elif args.command == "import-docs":
            print(json.dumps(import_documents(args.path, settings.database_path), ensure_ascii=False))
        else:
            from langgraph.errors import GraphRecursionError
            from openai import BadRequestError, OpenAIError
            from .telemetry import RunTelemetry
            from .pricing import resolve_pricing

            trace = RunTelemetry(args.command, settings.llm_model,
                pricing=resolve_pricing(settings),
                secrets=[settings.openai_api_key.get_secret_value()] if settings.openai_api_key else [])
            trace.configure_models(settings)
            status = "failed"

            try:
                from .workflow import run_task

                result = run_task(args.request, mode=args.command, settings=settings, telemetry=trace)
                status = result.status
                if args.command == "direct" and args.output_format == "text":
                    print(result.answer)
                else:
                    print(json.dumps(result.model_dump(mode="json"), ensure_ascii=False, indent=2))
            except GraphRecursionError:
                raise ValueError("Досягнуто ліміту кроків агента. Уточніть запит або збільште --max-steps.") from None
            except OpenAIError as error:
                if isinstance(error, BadRequestError) and isinstance(error.body, dict):
                    body = error.body.get("error", error.body)
                    message = body.get("message") if isinstance(body, dict) else None
                    if isinstance(message, str):
                        if settings.openai_api_key:
                            message = message.replace(settings.openai_api_key.get_secret_value(), "[REDACTED]")
                        message = re.sub(r"sk-[A-Za-z0-9_-]+", "[REDACTED]", message)
                        message = " ".join(message.split())[:1000]
                        raise ValueError(f"API відхилив запит (HTTP 400, модель {settings.llm_model}): {message}") from None
                # Avoid exposing credentials or raw API request data in terminal output.
                raise ValueError(f"Помилка API ({type(error).__name__}). Перевірте модель, ключ і мережу.") from None
            finally:
                trace.finish(status, args.metrics_file)
    except (ValidationError, ValueError, OSError, sqlite3.Error) as error:
        print(f"Помилка: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
