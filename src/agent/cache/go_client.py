"""Authenticated plan operations through Go; the executor never accesses Qdrant."""
import atexit
import json
import struct
import threading
from typing import Any

import httpx

from .embeddings import normalized
from .intent import classify

_clients: dict[tuple[str, str, float], httpx.Client] = {}
_lock = threading.Lock()


@atexit.register
def close_clients():
    with _lock:
        for client in _clients.values():
            client.close()
        _clients.clear()


class GoPlanClient:
    def __init__(self, settings, namespace: str):
        token = settings.plan_builder_token
        if token is None or not token.get_secret_value():
            raise ValueError('PLAN_BUILDER_TOKEN required for plan service')
        key = (settings.cache_go_url, token.get_secret_value(), settings.cache_go_timeout_seconds)
        with _lock:
            if key not in _clients:
                if len(_clients) >= 8:
                    raise ValueError('Too many Go service configurations')
                _clients[key] = httpx.Client(base_url=key[0].rstrip('/'), timeout=key[2],
                    headers={'Authorization': 'Bearer ' + key[1]}, follow_redirects=False)
            self.client = _clients[key]
        self.namespace = namespace
        self.settings = settings

    def call(self, path: str, data: dict[str, Any]) -> dict[str, Any]:
        with self.client.stream('POST', path, json=data) as response:
            response.raise_for_status()
            chunks = []
            length = 0
            for chunk in response.iter_bytes():
                length += len(chunk)
                if length > 2 * 1024 * 1024:
                    raise ValueError('Go response limit exceeded')
                chunks.append(chunk)
        result = json.loads(b''.join(chunks))
        if not isinstance(result, dict):
            raise ValueError('Invalid Go response')
        return result

    def lookup(self, text: str) -> dict[str, Any]:
        return self.call('/v1/plans/lookup', {'text': text, 'scope': self.settings.cache_scope,
            'namespace': self.namespace, 'threshold': self.settings.cache_similarity_threshold,
            'top_k': self.settings.cache_top_k, 'intent_match': self.settings.cache_intent_match})

    @staticmethod
    def blob(vector: list[float]) -> bytes:
        vector = normalized(vector)
        return struct.pack(f'<{len(vector)}f', *vector)

    def store(self, plan, vector: list[float], request: str) -> str:
        result = self.call('/v1/plans/import', {'request': request, 'plan': plan.model_dump(),
            'vector': vector, 'namespace': self.namespace, 'scope': self.settings.cache_scope,
            'intent': classify(request)})
        return result['entry_id']

    def contains(self, entries: list[str]) -> bool:
        return self.call('/v1/plans/contains', {'entries': entries, 'namespace': self.namespace})['present']
