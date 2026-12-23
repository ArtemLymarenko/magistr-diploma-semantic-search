"""Prepare fixed plans and execute requests in a persistent subprocess."""
import argparse
from contextlib import redirect_stderr, redirect_stdout
import json
from pathlib import Path
import re
import sys

from .dataset import load_dataset
from .seed import SeedTelemetry, seed_cache
from agent.config import Settings
from agent.pricing import resolve_pricing
from agent.telemetry import RunTelemetry
from agent.workflow import create_plan_cache, run_task


def prepare(message, settings):
    settings.cache_scope = message['scope']
    seeds = load_dataset(Path(message['seed_file']), seeds=True)
    order = message['seed_ids']
    if len(order) != len(seeds) or set(order) != set(seeds):
        raise ValueError('Preparation must include each fixed plan exactly once')
    existing = message.get('existing')
    if existing is None:
        return seed_cache(seeds, order, settings)
    entries = existing['entries']
    cache = create_plan_cache(settings, SeedTelemetry())
    if (len(entries) != len(seeds) or set(entries.values()) != set(seeds) or
            not cache.store.contains(list(entries))):
        raise ValueError('Fixed cache is incomplete after worker restart')
    return existing


def execute(message, settings, mode, directory):
    instance = message['instance']
    if not re.fullmatch(r'[A-Za-z0-9_-]+', instance):
        raise ValueError('Invalid trace identifier')
    trace_path = directory / instance
    status, error, exit_code = 'failed', '', 0
    result = {'status': 'failed', 'answer': ''}
    with trace_path.with_suffix('.log').open('w', encoding='utf-8') as log:
        with redirect_stdout(log), redirect_stderr(log):
            trace = RunTelemetry(mode, settings.llm_model, secrets=[settings.require_api_key()],
                                 stream=log, pricing=resolve_pricing(settings),
                                 metrics_path=trace_path.with_suffix('.metrics.json'))
            try:
                result = run_task(message['request'], mode=mode, settings=settings,
                                  telemetry=trace).model_dump(mode='json')
                status = result['status']
            except Exception as exception:
                # Provider payloads and credentials must never reach the IPC channel.
                error, exit_code = type(exception).__name__, 1
                result['answer'] = f'Execution failed: {error}'
                trace.log('EXEC ERR', error)
            finally:
                trace.finish(status, trace_path.with_suffix('.metrics.json'))
        trace_path.with_suffix('.result.json').write_text(json.dumps(result, ensure_ascii=False), encoding='utf-8')
    return {'exit_code': exit_code, 'error': error}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--env-file', required=True, type=Path)
    parser.add_argument('--db', required=True, type=Path)
    parser.add_argument('--mode', required=True, choices=('cache', 'direct'))
    parser.add_argument('--trace-directory', required=True, type=Path)
    parser.add_argument('--max-steps', required=True, type=int)
    parser.add_argument('--llm-prompt-cache-policy', choices=('disabled', 'direct_disabled', 'default'))
    parser.add_argument('--cache-gliner-threshold', type=float)
    parser.add_argument('--cache-similarity-threshold', type=float)
    parser.add_argument('--cache-intent-match', choices=('true', 'false'))
    args = parser.parse_args()
    try:
        with redirect_stdout(sys.stderr):
            overrides = dict(_env_file=args.env_file, database_path=args.db,
                             workflow_max_steps=args.max_steps)
            if args.llm_prompt_cache_policy is not None:
                overrides['llm_prompt_cache_policy'] = args.llm_prompt_cache_policy
            for name in ('cache_gliner_threshold', 'cache_similarity_threshold'):
                if getattr(args, name) is not None:
                    overrides[name] = getattr(args, name)
            if args.cache_intent_match is not None:
                overrides['cache_intent_match'] = args.cache_intent_match == 'true'
            settings = Settings(**overrides)
            settings.require_api_key()
            settings.prompt_cache_options(args.mode)
        print(json.dumps({'status': 'ready'}), flush=True)
        for line in sys.stdin:
            message = json.loads(line)
            with redirect_stdout(sys.stderr):
                if message['operation'] == 'prepare' and args.mode == 'cache':
                    response = prepare(message, settings)
                elif message['operation'] == 'execute':
                    response = execute(message, settings, args.mode, args.trace_directory)
                else:
                    raise ValueError('Unknown worker operation')
            print(json.dumps({'status': 'done', **response}), flush=True)
        return 0
    except Exception as error:
        print(f'Benchmark worker failed: {type(error).__name__}', file=sys.stderr)
        print(json.dumps({'status': 'failed'}), flush=True)
        return 1


if __name__ == '__main__':
    sys.exit(main())
