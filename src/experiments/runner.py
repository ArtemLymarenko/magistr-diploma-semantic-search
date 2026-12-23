"""Prepare fixed plans, run questions in one worker and export answers/metrics."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import shlex
import subprocess
import sys
from time import perf_counter
import uuid

from .runtime import WorkerProcess
from .results import read_json, write_results
from agent.config import Settings
from agent.plan_schema import PLAN_FORMAT, digest
from agent.workflow_nodes import COMPLETION_POLICY, PLAN_USAGE_POLICY
from .dataset import load_dataset, validate_split
from agent.tools import build_tools, tool_catalog
from agent.simulated_integrations import runtime_policy
from agent.cache.intent import INTENT_VERSION

ROOT = Path(__file__).resolve().parents[2]
PROTOCOL_VERSION = 8


def git_state():
    """Commit and dirty flag of the measured code; None outside a git checkout."""
    try:
        commit = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT, capture_output=True,
                                text=True, timeout=10, check=True).stdout.strip()
        dirty = bool(subprocess.run(['git', 'status', '--porcelain', '--untracked-files=no'], cwd=ROOT,
                                    capture_output=True, text=True, timeout=10, check=True).stdout.strip())
        return {'commit': commit, 'dirty': dirty}
    except (OSError, subprocess.SubprocessError):
        return None


def load_queries(path):
    return load_dataset(path)


def file_digest(path):
    with path.open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()


def schedule(ids, *, seed, shuffle):
    order = ids.copy()
    if shuffle:
        random.Random(f'{seed}:evaluation').shuffle(order)
    return [('evaluation', key) for key in order]


def tool_counts(metrics):
    # Executed data tools only; completion attempts are counted separately by telemetry.
    runs = metrics.get('tool_runs')
    if not isinstance(runs, list):
        return None, None
    signatures = [(run.get('name'), json.dumps(run.get('arguments'), sort_keys=True, ensure_ascii=False))
                  for run in runs if run.get('name') != 'submit_result']
    return len(signatures), len(signatures) - len(set(signatures))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--env-file', required=True, type=Path)
    parser.add_argument('--db', required=True, type=Path)
    parser.add_argument('--mode', required=True, choices=('direct', 'cache'))
    parser.add_argument('--scenario', choices=('prewarmed',), default='prewarmed',
                        help='Use fixed ready plans; cache miss executes directly without a planner')
    parser.add_argument('--cache-gliner-threshold', type=float,
                        help='Override CACHE_GLINER_THRESHOLD for this benchmark')
    parser.add_argument('--cache-similarity-threshold', type=float,
                        help='Minimum cosine similarity for reusing a plan (-1..1)')
    parser.add_argument('--cache-intent-match', choices=('true', 'false'),
                        help='Require the same request operator (Intent_Match); default from settings')
    parser.add_argument('--label', help='Experimental condition label stored in run.json, e.g. D, C*, C0')
    parser.add_argument('--query-file', type=Path, default=ROOT / 'data/benchmark/questions.json')
    parser.add_argument('--seed-file', type=Path, default=ROOT / 'data/benchmark/plans.json')
    parser.add_argument('--queries', nargs='+')
    parser.add_argument('--limit', type=int, help='Evaluate only the first N selected questions; e.g. 3 or 6')
    parser.add_argument('--repeat', type=int, default=1)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--shuffle', action='store_true')
    parser.add_argument('--max-steps', type=int)
    parser.add_argument('--timeout', type=float, default=300)
    parser.add_argument('--output-root', type=Path, default=ROOT / 'results/runs')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    if args.mode != 'cache' and (args.cache_gliner_threshold is not None or args.cache_similarity_threshold is not None
                                 or args.cache_intent_match is not None):
        parser.error('Cache thresholds apply only to cache mode')
    if args.cache_similarity_threshold is not None and not -1 <= args.cache_similarity_threshold <= 1:
        parser.error('--cache-similarity-threshold must be -1..1')
    if args.limit is not None and args.limit < 1:
        parser.error('--limit must be positive')
    if args.cache_gliner_threshold is not None and not 0 <= args.cache_gliner_threshold <= 1:
        parser.error('--cache-gliner-threshold must be 0..1')
    if not 1 <= args.repeat <= 100 or not 1 <= args.timeout <= 3600:
        parser.error('--repeat must be 1..100; --timeout must be 1..3600')
    if args.max_steps is not None and not 2 <= args.max_steps <= 1000:
        parser.error('--max-steps must be 2..1000')
    env, db, source = args.env_file.resolve(), args.db.resolve(), args.query_file.resolve()
    seed_source = args.seed_file.resolve()
    try:
        for path in (env, db):
            if not path.is_file():
                raise ValueError(f'File not found: {path}')
        queries = load_queries(source)
        seeds = load_dataset(seed_source, seeds=True)
        validate_split(queries, seeds)
        ids = args.queries or list(queries)
        if len(set(ids)) != len(ids) or any(key not in queries for key in ids):
            raise ValueError('Question IDs must be known and unique')
        if args.limit is not None:
            ids = ids[:args.limit]
        settings = Settings(_env_file=env)
        settings.prompt_cache_options(args.mode)
        schedules = [schedule(ids, seed=args.seed + repeat - 1, shuffle=args.shuffle)
                     for repeat in range(1, args.repeat + 1)]
        if args.mode == 'cache' and args.scenario == 'prewarmed':
            budget = (len(seeds) + max(map(len, schedules))) * args.timeout + 60
            if settings.cache_ttl_seconds <= budget:
                raise ValueError('CACHE_TTL_SECONDS must exceed the per-repeat timeout budget to prevent expiration of the fixed cache')
    except (ValueError, OSError) as error:
        parser.error(str(error))
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    run_id = f'{stamp}-{args.mode}-{uuid.uuid4().hex[:8]}'
    directory = args.output_root.resolve() / run_id
    gliner_threshold = settings.cache_gliner_threshold if args.cache_gliner_threshold is None else args.cache_gliner_threshold
    similarity_threshold = settings.cache_similarity_threshold if args.cache_similarity_threshold is None else args.cache_similarity_threshold
    intent_match = settings.cache_intent_match if args.cache_intent_match is None else args.cache_intent_match == 'true'
    max_steps = args.max_steps if args.max_steps is not None else settings.workflow_max_steps
    catalog = tool_catalog(build_tools(db, local_latency_ms=settings.tool_local_latency_ms,
                                      integration_latency_ms=settings.tool_integration_latency_ms))
    manifest = {'protocol_version': PROTOCOL_VERSION, 'run_id': run_id, 'git': git_state(), 'label': args.label,
                'mode': args.mode, 'scenario': args.scenario, 'db': str(db), 'query_file': str(source),
                'warmup_policy': 'fixed_plans' if args.scenario == 'prewarmed' else None,
                'seed_file': str(seed_source), 'seeds_sha256': file_digest(seed_source),
                'seed_count': len(seeds), 'seed_cache_fingerprints': {}, 'seed_entries': {},
                'tool_catalog_sha256': digest(catalog), 'tool_catalog_count': len(catalog),
                'executor_tool_count': len(catalog) + 1,
                'tool_runtime': runtime_policy(settings.tool_local_latency_ms, settings.tool_integration_latency_ms),
                'latency_metric': 'workflow_without_gliner_initialization', 'measurement_scope': 'evaluation_only',
                'db_sha256': file_digest(db), 'questions_sha256': file_digest(source),
                'repeat': args.repeat, 'seed': args.seed, 'shuffle': args.shuffle,
                'model': settings.llm_model,
                'execution_policy': 'ready_plans_or_direct', 'execution_runtime': 'persistent_worker',
                'completion_policy': COMPLETION_POLICY,
                'plan_usage_policy': PLAN_USAGE_POLICY,
                'plan_format': PLAN_FORMAT,
                'llm_prompt_cache_policy': settings.prompt_cache_policy(args.mode),
                'max_steps': max_steps, 'timeout': args.timeout,
                'pricing_overrides': {name: getattr(settings, name) for name in (
                    'cost_embedding_per_million', 'cost_input_per_million', 'cost_cached_input_per_million',
                    'cost_output_per_million', 'cost_cache_write_per_million')} |
                    {'model_rates': {name: rates.model_dump() for name, rates in settings.cost_model_rates.items()}},
                'cache_settings': {'storage': 'qdrant', 'plan_service': 'go',
                    'embedding_model': settings.cache_embedding_model,
                    'similarity_threshold': similarity_threshold,
                    'top_k': settings.cache_top_k, 'ttl_seconds': settings.cache_ttl_seconds,
                    'intent_match': intent_match, 'intent_version': INTENT_VERSION,
                    'gliner_model': settings.cache_gliner_model, 'gliner_revision': settings.cache_gliner_revision,
                    'gliner_threshold': gliner_threshold} if args.mode == 'cache' else None,
                'orders': [{'repeat': repeat, 'seed': args.seed + repeat - 1,
                    'cache_scope': f'{run_id}:repeat-{repeat}' if args.mode == 'cache' else None,
                    'questions': [{'phase': phase, 'query_id': key} for phase, key in order]}
                    for repeat, order in enumerate(schedules, 1)]}
    rows = []
    if not args.dry_run:
        (directory / 'traces').mkdir(parents=True)
        (directory / 'run.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2))

    worker_command = [sys.executable, '-m', 'experiments.worker',
                      '--env-file', str(env), '--db', str(db), '--mode', args.mode,
                      '--trace-directory', str(directory / 'traces'), '--max-steps', str(max_steps),
                      '--llm-prompt-cache-policy', settings.llm_prompt_cache_policy]
    if args.mode == 'cache':
        worker_command += ['--cache-gliner-threshold', str(gliner_threshold),
                           '--cache-similarity-threshold', str(similarity_threshold),
                           '--cache-intent-match', 'true' if intent_match else 'false']
    if args.dry_run:
        print('# One worker for all repeats; cache preparation and evaluation share GLiNER')
        print(shlex.join(worker_command))
    with WorkerProcess(worker_command, cwd=ROOT,
                       startup_timeout=len(seeds) * args.timeout) as worker:
        for repeat, order in enumerate(schedules, 1):
            scope = f'{run_id}:repeat-{repeat}'
            seed_order = list(seeds)
            if args.shuffle:
                random.Random(f'{args.seed + repeat - 1}:warmup').shuffle(seed_order)
            preparation = dict(operation='prepare', scope=scope, seed_file=str(seed_source), seed_ids=seed_order)
            prepared = None
            if args.dry_run:
                if args.mode == 'cache':
                    print(f'# repeat={repeat} fixed-cache preparation: {len(seeds)} plans (not measured or saved)')
                    print(json.dumps(preparation, ensure_ascii=False))
            else:
                try:
                    worker.start()
                    if args.mode == 'cache':
                        print(f'[cache/preparation] {len(seeds)} fixed plans', flush=True)
                        prepared = worker.call(preparation, timeout=len(seeds) * args.timeout)
                        entries, fingerprint = prepared['entries'], prepared['fingerprint']
                        if (not isinstance(entries, dict) or len(entries) != len(seeds) or
                                set(entries.values()) != set(seeds) or not isinstance(fingerprint, str) or
                                len(fingerprint) != 64):
                            raise ValueError('Incomplete fixed cache')
                        manifest['seed_cache_fingerprints'][str(repeat)] = fingerprint
                        manifest['seed_entries'].update(entries)
                        (directory / 'run.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
                except (TimeoutError, OSError, ValueError, KeyError, RuntimeError, TypeError):
                    print('Worker/cache preparation failed; evaluation cancelled.', file=sys.stderr)
                    return 1
            for order_index, (phase, key) in enumerate(order, 1):
                item = queries[key]
                instance = key if args.repeat == 1 else f'R{repeat:02}-{key}'
                trace = directory / 'traces' / instance
                metrics_path = trace.with_suffix('.metrics.json')
                result_path = trace.with_suffix('.result.json')
                # No expected answers or plans are sent to the worker.
                message = dict(operation='execute', instance=instance, request=item['request'])
                if args.dry_run:
                    print(f'# repeat={repeat} phase={phase} question={key}')
                    print(json.dumps(message, ensure_ascii=False))
                    continue
                print(f'[{args.mode}/{args.scenario}/{phase}] {instance}', flush=True)
                error, exit_code = '', 0
                # A killed worker is replaced before the next question; reuse and verify fixed entries.
                if worker.process is None:
                    try:
                        worker.start()
                        if args.mode == 'cache':
                            worker.call({**preparation, 'existing': prepared}, timeout=len(seeds) * args.timeout)
                    except (TimeoutError, OSError, ValueError, RuntimeError):
                        print('Worker restart failed; evaluation cancelled.', file=sys.stderr)
                        return 1
                started = perf_counter()
                try:
                    response = worker.call(message, timeout=args.timeout)
                    exit_code, error = response['exit_code'], response['error']
                except TimeoutError:
                    exit_code, error = 124, 'timeout'
                except (OSError, ValueError, KeyError, RuntimeError, TypeError):
                    exit_code, error = 1, 'worker failed'
                    worker.close()
                wall = perf_counter() - started
                if not result_path.is_file():
                    result_path.write_text('{}', encoding='utf-8')
                if error:
                    with trace.with_suffix('.log').open('a', encoding='utf-8') as log:
                        log.write(error + '\n')
                try:
                    metrics = read_json(metrics_path)
                    if not isinstance(metrics, dict):
                        raise ValueError('Metrics must be an object')
                except (ValueError, OSError):
                    metrics = {}
                try:
                    result = read_json(result_path)
                    if not isinstance(result, dict):
                        raise ValueError('Result must be an object')
                    answer = result.get('answer', '')
                    if not isinstance(answer, str):
                        answer = json.dumps(answer, ensure_ascii=False)
                except (ValueError, OSError):
                    result, answer = {}, result_path.read_text(encoding='utf-8')
                    error = error or 'invalid result JSON'
                    exit_code = exit_code or 1
                cache = metrics.get('cache') or {}
                status = cache.get('status', 'not_used')
                hit = bool(cache.get('accepted_plan') or cache.get('entry_id') or status in ('hit', 'execution_fallback'))
                data_calls, repeated_calls = tool_counts(metrics)
                initialization = metrics.get('gliner_initialization_s')
                duration = metrics.get('processing_duration_s')
                if error:
                    # Include the interrupted call's elapsed time, not only the last checkpoint.
                    duration = round(max(0, wall - (initialization or 0)), 4)
                    if metrics:
                        metrics.update(status=error, duration_s=round(wall, 4),
                                       processing_duration_s=duration, cost_status='incomplete')
                        metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding='utf-8')
                row = dict(protocol_version=PROTOCOL_VERSION, run_id=run_id, mode=args.mode,
                           scenario=args.scenario, phase=phase, order_index=order_index,
                           family_id=item['family_id'], variation_types=item['variation_types'],
                           related_to=item['related_to'], expected_plan=item.get('expected_plan', item.get('plan')),
                           retrieval_case=item.get('retrieval_case', 'unknown'),
                           retrieval_expectation=item.get('retrieval_expectation', {}),
                           conclusion_correct='', constraints_correct='', evidence_correct='', plan_valid='', plan_reuse_valid='', cache_reuse_expected='',
                           data_tool_calls=data_calls, repeated_tool_calls=repeated_calls,
                           usage_status='complete' if metrics and not error and exit_code == 0 and
                               not metrics.get('usage_missing_calls') and not metrics.get('embedding_usage_missing_calls') else 'incomplete',
                           llm_prompt_cache_policy=manifest['llm_prompt_cache_policy'],
                           llm_prompt_cache_compliant=metrics.get('llm_prompt_cache_compliant'),
                           completion_policy=manifest['completion_policy'],
                           plan_usage_policy=manifest['plan_usage_policy'],
                           execution_retries=metrics.get('execution_retries'),
                           reused_tool_calls=metrics.get('reused_tool_calls'),
                           cache_stored=bool(cache.get('stored')), cache_read_only=bool(cache.get('read_only')),
                           instance_id=instance,
                           query_id=key, repeat=repeat, category=item['category'], question=item['request'],
                           expected_answer=item['expected_answer'], answer=answer, correct='', notes='',
                           status=error or result.get('status', metrics.get('status', 'unknown')),
                           exit_code=exit_code, duration_s=duration, wall_duration_s=round(wall, 4) if wall is not None else None,
                           gliner_initialization_s=initialization, agent_duration_s=metrics.get('duration_s'),
                           cost_usd=metrics.get('estimated_cost_usd'),
                           cost_status=metrics.get('cost_status', 'unavailable') if not error and exit_code == 0 else 'incomplete',
                           cache_status=status, cache_hit=hit, fallback=status in ('execution_fallback', 'error_fallback'),
                           planner_calls=0 if metrics else None,
                           planner_input_tokens=0 if metrics else None,
                           planner_output_tokens=0 if metrics else None,
                           trace_file=f'traces/{instance}.log')
                for name in ('llm_calls', 'input_tokens', 'output_tokens', 'total_tokens', 'cached_input_tokens', 'cache_write_input_tokens', 'embedding_input_tokens'):
                    row[name] = metrics.get(name)
                rows.append(row)
                write_results(directory, rows)
    if not args.dry_run:
        print(f'Results: {directory}\nGrade in HTML or results.csv: answer criteria, plan_valid, cache_reuse_expected = 1 / 0; notes are optional.')
    return int(any(row['exit_code'] != 0 for row in rows))


if __name__ == '__main__':
    sys.exit(main())
