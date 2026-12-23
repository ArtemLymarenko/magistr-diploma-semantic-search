"""Minimal benchmark inputs: IDs, requests, answers and optional strategies."""
import re

from .results import read_json
from agent.plan_schema import canonical
from agent.plan_schema import PlanTemplate


def load_dataset(path, *, seeds=False):
    items = read_json(path)
    if not isinstance(items, list) or not items:
        raise ValueError('Dataset must be a nonempty JSON array')
    result, requests = {}, set()
    for item in items:
        if not isinstance(item, dict):
            raise ValueError('Each dataset entry must be an object')
        allowed = {'id', 'question', 'expected_answer', 'plan' if seeds else 'expected_plan'}
        if set(item) - allowed:
            raise ValueError(f'Unexpected dataset fields: {sorted(set(item) - allowed)}')
        key = item.get('id')
        pattern = r'E([1-9]\d*)' if seeds else r'E([1-9]\d*)-([123])'
        match = re.fullmatch(pattern, key) if isinstance(key, str) else None
        if not match or key in result:
            raise ValueError(f'Invalid or duplicate ID: {key!r}')
        for name in ('question', 'expected_answer'):
            if not isinstance(item.get(name), str) or not item[name].strip():
                raise ValueError(f'{key}: {name} must be nonempty text')
        request = canonical(item['question'])
        if request in requests:
            raise ValueError(f'{key}: duplicate question')
        requests.add(request)
        plan_field = 'plan' if seeds else 'expected_plan'
        if seeds or plan_field in item:
            PlanTemplate.model_validate(item.get(plan_field))
        group = f'E{match[1]}'
        variation = ('paraphrase', 'parameters', 'intent_change')[int(match[2]) - 1] if not seeds else 'seed'
        result[key] = {**item, 'query_id': key, 'request': item['question'],
                       'family_id': group, 'category': group,
                       'variation_types': [variation], 'related_to': [] if seeds else [group],
                       'scenario_role': 'warmup' if seeds else 'evaluation',
                       'retrieval_case': {'seed': 'warmup', 'intent_change': 'intent_boundary'}.get(variation, variation)}
    return result


def validate_split(questions, seeds):
    requests = {canonical(item['request']) for item in seeds.values()}
    for key, item in questions.items():
        if item['family_id'] not in seeds:
            raise ValueError(f'{key}: no seed for group {item["family_id"]}')
        if canonical(item['request']) in requests:
            raise ValueError(f'{key}: evaluation question repeats a seed request')
