"""Small shared format for benchmark results and manual CSV grading."""
import csv
import json
import math
from pathlib import Path

# One row per question. Empty correctness means not reviewed by the user.
COLUMNS = ['protocol_version', 'run_id', 'mode', 'scenario', 'phase', 'order_index',
           'instance_id', 'query_id', 'repeat', 'category', 'family_id', 'variation_types',
           'related_to', 'retrieval_case', 'retrieval_expectation', 'question', 'expected_answer', 'expected_plan', 'rubric', 'answer',
           'conclusion_correct', 'constraints_correct', 'evidence_correct',
           'correct', 'plan_valid', 'plan_reuse_valid', 'cache_reuse_expected', 'notes',
           'status', 'exit_code', 'duration_s', 'wall_duration_s', 'gliner_initialization_s', 'agent_duration_s', 'llm_calls',
           'input_tokens', 'output_tokens', 'total_tokens', 'cached_input_tokens', 'cache_write_input_tokens',
           'llm_prompt_cache_policy', 'llm_prompt_cache_compliant',
           'completion_policy', 'plan_usage_policy', 'execution_retries', 'reused_tool_calls',
           'embedding_input_tokens', 'planner_calls', 'planner_input_tokens',
           'planner_output_tokens', 'cost_usd', 'cost_status', 'cache_status',
           'cache_hit', 'fallback', 'cache_stored', 'cache_read_only', 'usage_status',
           'data_tool_calls', 'repeated_tool_calls', 'trace_file']
NUMERIC = {'protocol_version', 'order_index', 'repeat', 'exit_code', 'duration_s', 'wall_duration_s', 'gliner_initialization_s', 'agent_duration_s', 'llm_calls',
           'input_tokens', 'output_tokens', 'total_tokens', 'cached_input_tokens', 'cache_write_input_tokens',
           'embedding_input_tokens', 'planner_calls', 'planner_input_tokens',
           'planner_output_tokens', 'cost_usd', 'data_tool_calls', 'repeated_tool_calls', 'execution_retries', 'reused_tool_calls'}
CRITERIA = ('conclusion_correct', 'constraints_correct', 'evidence_correct')
MANUAL_VERDICTS = (*CRITERIA, 'plan_valid', 'plan_reuse_valid', 'cache_reuse_expected')
JSON_FIELDS = {'variation_types': list, 'related_to': list, 'rubric': dict, 'retrieval_expectation': dict, 'expected_plan': dict}


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def number(value):
    if value in (None, '') or isinstance(value, bool):
        return None
    try:
        parsed = float(value)
        return parsed if math.isfinite(parsed) else None
    except (ValueError, TypeError):
        return None


def verdict(value):
    """Only explicit manual values count; agent status never becomes correctness."""
    if value in (None, ''):
        return None
    if str(value).strip().lower() in ('1', 'true'):
        return True
    if str(value).strip().lower() in ('0', 'false'):
        return False
    raise ValueError(f'Manual verdict must be 1, 0 or empty, got {value!r}')


def cache_confusion(rows):
    """Hit/miss decision against manually reviewed availability in the actual cache.

    Selected-plan validity is separate: a hit can choose the wrong plan even
    when another suitable plan exists. Never derive ground truth from seed IDs.
    """
    counts = dict(cache_tp=0, cache_tn=0, cache_fp=0, cache_fn=0,
                  cache_decision_eligible=0, cache_decision_reviewed=0,
                  cache_review_conflicts=0, cache_tp_invalid_plan=0)
    for row in rows:
        if (row.get('mode') != 'cache' or row.get('phase') != 'evaluation' or
                row.get('cache_status') not in ('hit', 'miss', 'execution_fallback')):
            continue
        counts['cache_decision_eligible'] += 1
        expected = row.get('cache_reuse_expected')
        if expected is None:
            continue
        hit = bool(row.get('cache_hit'))
        if hit and expected is False and row.get('plan_reuse_valid') is True:
            counts['cache_review_conflicts'] += 1
            continue
        counts['cache_decision_reviewed'] += 1
        key = 'cache_tp' if hit and expected else 'cache_fp' if hit else 'cache_fn' if expected else 'cache_tn'
        counts[key] += 1
        if key == 'cache_tp' and row.get('plan_reuse_valid') is False:
            counts['cache_tp_invalid_plan'] += 1
    tp, fp, fn = (counts[k] for k in ('cache_tp', 'cache_fp', 'cache_fn'))
    counts['cache_precision'] = tp / (tp + fp) if tp + fp else None
    counts['cache_recall'] = tp / (tp + fn) if tp + fn else None
    counts['cache_f1'] = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None
    return counts


def write_results(directory, rows):
    directory = Path(directory)
    for suffix in ('json', 'csv'):
        temporary = directory / f'results.{suffix}.tmp'
        if suffix == 'json':
            temporary.write_text(json.dumps(rows, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
        else:
            with temporary.open('w', encoding='utf-8-sig', newline='') as file:
                writer = csv.DictWriter(file, fieldnames=COLUMNS, extrasaction='ignore')
                writer.writeheader()
                writer.writerows({key: json.dumps(value, ensure_ascii=False) if isinstance(value, (list, dict)) else value
                                  for key, value in row.items()} for row in rows)
        temporary.replace(directory / f'results.{suffix}')


def load_results(directory):
    """Load manual criteria for v2/v3/v4; preserve correct for historical runs."""
    directory = Path(directory)
    csv_path = directory / 'results.csv'
    if csv_path.is_file():
        with csv_path.open(encoding='utf-8-sig', newline='') as file:
            rows = list(csv.DictReader(file))
    else:
        rows = read_json(directory / 'results.json')
    for row in rows:
        for name in NUMERIC:
            row[name] = number(row.get(name))
        for name in MANUAL_VERDICTS:
            row[name] = verdict(row.get(name))
        if row.get('protocol_version') in (2, 3, 4, 5, 6):
            for name, kind in JSON_FIELDS.items():
                value = row.get(name, kind())
                if value is None:
                    value = kind()
                if isinstance(value, str):
                    value = json.loads(value) if value else kind()
                if not isinstance(value, kind):
                    raise ValueError(f'{name} must be {kind.__name__}')
                row[name] = value
            values = [row[name] for name in CRITERIA]
            row['correct'] = (False if any(v is False for v in values) else
                              True if all(v is True for v in values) else None)
        else:
            row['correct'] = verdict(row.get('correct'))
            row['variation_types'] = []
            row['related_to'] = []
            row['rubric'] = {}
            values = [row[name] for name in CRITERIA]
            if any(v is not None for v in values):
                row['correct'] = False if any(v is False for v in values) else True if all(v is True for v in values) else None
        row['phase'] = row.get('phase') or 'evaluation'
        row.setdefault('family_id', row.get('category', 'unknown'))
        row.setdefault('retrieval_case', 'unknown')
        for name in ('cache_hit', 'fallback', 'cache_stored', 'cache_read_only'):
            row[name] = str(row.get(name, '')).lower() in ('true', '1')
        row['llm_prompt_cache_compliant'] = verdict(row.get('llm_prompt_cache_compliant'))
    return rows
