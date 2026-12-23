"""Read-only lookup in the ready-plan database; failures fall back to direct execution."""
from time import perf_counter

import httpx

from .go_client import GoPlanClient
from ..plan_schema import PlanTemplate, digest
from .search_text import normalizer_namespace

CACHE_ERRORS = (httpx.HTTPError, ValueError, OSError, TypeError, KeyError)


class PlanCacheService:
    def __init__(self, settings, telemetry, namespace):
        self.settings = settings
        self.telemetry = telemetry
        self._store = None
        self.namespace = normalizer_namespace(namespace, settings)
        if settings.cache_scope is not None:
            self.namespace = digest({'namespace': self.namespace, 'scope': settings.cache_scope})
        telemetry.metrics["cache"] = {
            "status": "pending",
            "stored": False,
            "threshold": settings.cache_similarity_threshold,
            "top_k": settings.cache_top_k,
            "intent_match": settings.cache_intent_match,
            "namespace": self.namespace
        }
        self.metrics['scope'] = settings.cache_scope
        self.metrics['storage'] = 'qdrant'
        self.metrics["read_only"] = True
        self.metrics["plan_service"] = "go"
        self.metrics["normalizer"] = {"model": settings.cache_gliner_model,
            "revision": settings.cache_gliner_revision,
            "threshold": settings.cache_gliner_threshold}

    @property
    def store(self):
        # Direct execution never needs a Go API client.
        if self._store is None:
            self._store = GoPlanClient(self.settings, self.namespace)
        return self._store

    @property
    def metrics(self):
        return self.telemetry.metrics["cache"]

    def error(self, action, error):
        detail = f"{action}: {type(error).__name__}"
        self.telemetry.log("CACHE ERR", f"{detail}; операція кешу пропущена")
        self.metrics["error"] = detail

    def lookup(self, state):
        with self.telemetry.stage('cache_lookup'):
            try:
                result = self.store.lookup(state['request'])
                if result.get('status') not in ('hit', 'miss'):
                    raise ValueError('Invalid lookup status')
                usage = result.get('embedding_usage')
                if usage:
                    self.telemetry.record_embedding(usage['model'], usage['input_tokens'],
                        usage['duration_s'], rate=usage.get('rate_per_million'))
                candidate = result.get('candidate')
                self.metrics['request_intent'] = result.get('intent')
                if result['status'] == 'hit':
                    if not isinstance(candidate, dict):
                        raise ValueError('Missing plan candidate')
                    candidate['plan'] = PlanTemplate.model_validate(candidate['plan'])
                    self.metrics.update(status='hit', entry_id=candidate['id'],
                        similarity=candidate['similarity'], plan_intent=candidate.get('intent'),
                        selection_reason='план відібрано Go-сервісом',
                        accepted_plan=self.telemetry.evidence(candidate['plan']))
                    return {'cache_candidate': candidate, 'plan': candidate['plan']}
                self.metrics.update(status='miss', miss_reason='Go-сервіс не знайшов придатного плану')
                return {'cache_candidate': None, 'plan': None}
            except CACHE_ERRORS as error:
                self.error('Go lookup', error)
                self.metrics['status'] = 'error_fallback'
                return {'cache_candidate': None, 'plan': None}

    def fallback(self, state):
        with self.telemetry.stage("cache_fallback"):
            self.metrics.update(status="execution_fallback", fallback_mode="direct")
            self.telemetry.log("CACHE", "execution_unsatisfied: продовжуємо без кешованої підказки")
            return {"fallback_direct": True, "plan": None, "cache_candidate": None}
