"""Insert fixed benchmark strategies in one process, without planning or execution."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

from .dataset import load_dataset
from agent.cache.embeddings import Embedder
from agent.cache.search_text import GlinerNormalizer
from agent.config import Settings
from agent.plan_schema import PlanTemplate, digest
from agent.workflow import create_plan_cache


class SeedTelemetry:
    """Satisfy cache/embedding interfaces without collecting benchmark statistics."""
    def __init__(self):
        self.metrics = {}

    def record_embedding(self, *args, **kwargs):
        pass


def seed_cache(seeds, order, settings):
    """Keep GLiNER loaded across seeds; return only cache identity metadata."""
    settings.require_api_key()
    trace = SeedTelemetry()
    cache = create_plan_cache(settings, trace)
    normalizer = GlinerNormalizer(settings)
    normalizer.initialize()
    embedder = Embedder(settings, trace)
    fingerprints, entries = {}, {}
    for seed_id in order:
        item = seeds[seed_id]
        plan = PlanTemplate.model_validate(item['plan'])
        analysis = normalizer.analyze(item['request'])
        vector = embedder.embed(analysis.search_text)
        fingerprints[seed_id] = digest([item['request'], plan.model_dump(), analysis.search_text,
                                       cache.store.blob(vector).hex()])
        entry_id = cache.store.store(plan, vector, item['request'])
        entries[entry_id] = seed_id
    if len(entries) != len(seeds) or not cache.store.contains(list(entries)):
        raise ValueError('Fixed cache is incomplete')
    return {'fingerprint': hashlib.sha256(json.dumps(fingerprints, sort_keys=True).encode()).hexdigest(),
            'entries': entries}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--env-file', required=True, type=Path)
    parser.add_argument('--db', required=True, type=Path)
    parser.add_argument('--seed-file', required=True, type=Path)
    parser.add_argument('--seed-ids', required=True, nargs='+')
    parser.add_argument('--cache-scope', required=True)
    parser.add_argument('--cache-gliner-threshold', required=True, type=float)
    args = parser.parse_args()
    try:
        seeds = load_dataset(args.seed_file, seeds=True)
        if len(args.seed_ids) != len(seeds) or set(args.seed_ids) != set(seeds):
            raise ValueError('Preparation must include every fixed seed exactly once')
        overrides = dict(_env_file=args.env_file, database_path=args.db,
                         cache_scope=args.cache_scope, cache_gliner_threshold=args.cache_gliner_threshold)
        settings = Settings(**overrides)
        print(json.dumps(seed_cache(seeds, args.seed_ids, settings)))
        return 0
    except Exception as error:
        print(f'Cache preparation failed: {type(error).__name__}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
