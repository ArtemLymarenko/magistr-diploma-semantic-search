"""Per-request trace, provider usage and token cost estimates."""

import json
import re
import sys
from contextlib import contextmanager
from pathlib import Path
from threading import RLock
from time import perf_counter

from langchain_core.callbacks import BaseCallbackHandler
from .pricing import PRICES, TokenPricing, resolve_pricing


class RunTelemetry(BaseCallbackHandler):
    def __init__(self, mode: str, model: str, *, stream=None, secrets=(), pricing: TokenPricing | None = None,
                 metrics_path: Path | None = None):
        self.pricing = pricing if pricing is not None else PRICES.get(model)
        self.model_pricing = {}
        self.stream = stream if stream is not None else sys.stderr
        self.secrets = [secret for secret in secrets if secret]
        self.started = perf_counter()
        self.phase = mode
        self.lock = RLock()
        self.pending = {}
        self.tool_inputs = {}
        self.result_tool_name = None
        self.metrics_path = metrics_path
        self.metrics = {"mode": mode, "model": model, "status": "running", "llm_calls": 0,
                        "llm_errors": 0, "tool_calls": 0, "tool_errors": 0,
                        "tool_call_requests": 0, "tool_data_errors": 0, "llm_usage": [], "tool_runs": [],
                        "result_submissions": 0, "result_retries": 0, "execution_retries": 0,
                        "evidence_version": 1, "plans": [], "tool_requests": [],
                        "input_tokens": 0, "output_tokens": 0, "total_tokens": 0,
                        "cached_input_tokens": 0, "reasoning_output_tokens": 0,
                        "cache_write_input_tokens": 0,
                        "llm_prompt_cache_compliant": None,
                        "embedding_calls": 0, "embedding_errors": 0, "embedding_input_tokens": 0,
                        "embedding_usage_missing_calls": 0, "embedding_usage": [],
                        "cache": {"status": "not_used", "stored": False},
                        "pricing": self.pricing.metadata() if self.pricing else None,
                        "estimated_cost_usd": 0.0 if self.pricing else None, "cost_unavailable_calls": 0,
                        "usage_missing_calls": 0, "stages": {}, "events": []}
        self.log("START", f"{mode} | model={model}")

    def configure_models(self, settings):
        roles = {"executor": settings.llm_model}
        self.model_pricing = {name: resolve_pricing(settings, name) for name in set(roles.values())}
        self.metrics["role_models"] = roles
        self.metrics["model_pricing"] = {name: price.metadata() if price else None
                                        for name, price in self.model_pricing.items()}

    def verify_prompt_cache(self):
        if self.metrics.get('llm_prompt_cache_policy') != 'disabled':
            return
        if self.metrics['cached_input_tokens'] or self.metrics['cache_write_input_tokens']:
            self.metrics['llm_prompt_cache_compliant'] = False
            self.log('API CACHE ERR', 'API повернув кешовані токени або запис кешу попри вимкнення кешування')
            raise ValueError('API prompt cache policy violated')
        self.metrics['llm_prompt_cache_compliant'] = (
            True if self.metrics['llm_calls'] and not self.metrics['usage_missing_calls'] else None)

    def _new_stage(self):
        return {"duration_s": 0, "llm_calls": 0, "tool_calls": 0,
                "input_tokens": 0, "output_tokens": 0,
                "embedding_calls": 0, "embedding_input_tokens": 0,
                "estimated_cost_usd": 0.0 if self.pricing else None, "cost_unavailable_calls": 0}

    def record_embedding(self, model, tokens, duration, *, rate=None, error=None):
        # Standard embedding rates; large checked against OpenAI docs 2026-10-08.
        source = "configuration" if rate is not None else None
        embedding_rates = {"text-embedding-3-small": 0.02, "text-embedding-3-large": 0.13}
        if rate is None and model in embedding_rates:
            rate = embedding_rates[model]
            source = f"https://developers.openai.com/api/docs/models/{model}"
        with self.lock:
            stage = self.metrics["stages"].setdefault(self.phase, self._new_stage())
            self.metrics["embedding_calls"] += 1
            stage["embedding_calls"] += 1
            self.metrics["embedding_errors"] += int(error is not None)
            if tokens is None:
                self.metrics["embedding_usage_missing_calls"] += 1
            else:
                self.metrics["embedding_input_tokens"] += tokens
                stage["embedding_input_tokens"] += tokens
            cost = round(tokens * rate / 1_000_000, 12) if tokens is not None and rate is not None else None
            if cost is None:
                self.metrics["cost_unavailable_calls"] += 1
                stage["cost_unavailable_calls"] += 1
            else:
                self.metrics["estimated_cost_usd"] = (self.metrics["estimated_cost_usd"] or 0) + cost
                stage["estimated_cost_usd"] = (stage["estimated_cost_usd"] or 0) + cost
            self.metrics["embedding_usage"].append({"stage": self.phase, "model": model,
                "duration_s": round(duration, 4), "input_tokens": tokens, "estimated_cost_usd": cost,
                "rate_per_million": rate, "rate_source": source,
                "status": "failed" if error else "completed", "error_type": error})
        price = f"${cost:.8f}" if cost is not None else "n/a"
        self.log("EMBED ERR" if error else "EMBED", f"{model} | {duration:.2f}s | input={tokens if tokens is not None else 'n/a'} | cost={price}" + (f" | {error}" if error else ""))

    def clean(self, value, limit=400):
        value = str(value)
        for secret in self.secrets:
            value = value.replace(secret, "[REDACTED]")
        value = re.sub(r"sk-[A-Za-z0-9_-]+", "[REDACTED]", value)
        return " ".join(value.split())[:limit]

    def evidence(self, value):
        """Redact structured evidence without truncating facts or changing whitespace."""
        if isinstance(value, dict):
            return {str(key): self.evidence(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [self.evidence(item) for item in value]
        if isinstance(value, str):
            for secret in self.secrets:
                value = value.replace(secret, "[REDACTED]")
            return re.sub(r"sk-[A-Za-z0-9_-]+", "[REDACTED]", value)
        if value is None or isinstance(value, (bool, int, float)):
            return value
        if hasattr(value, "model_dump"):
            return self.evidence(value.model_dump(mode="json"))
        return self.evidence(str(value))

    def log(self, kind, value):
        with self.lock:
            value = self.clean(value)
            event = {"elapsed_s": round(perf_counter() - self.started, 4), "stage": self.phase,
                     "kind": kind, "message": value}
            self.metrics["events"].append(event)
            print(f"[{event['elapsed_s']:7.2f}s] {kind:<8} {value}", file=self.stream, flush=True)
            if self.metrics_path is not None:
                self.snapshot(self.metrics_path)

    def snapshot(self, path: Path):
        """Persist known usage atomically so killing a worker cannot erase completed calls."""
        with self.lock:
            metrics = dict(self.metrics)
            metrics['duration_s'] = round(perf_counter() - self.started, 4)
            initialization = metrics['stages'].get('gliner_initialize', {}).get('duration_s', 0)
            metrics['gliner_initialization_s'] = round(initialization, 4)
            metrics['processing_duration_s'] = round(max(0, metrics['duration_s'] - initialization), 4)
            unfinished = sum(kind == 'LLM' for _, _, kind, _ in self.pending.values())
            metrics['usage_missing_calls'] += unfinished
            metrics['cost_status'] = ('unavailable' if metrics['estimated_cost_usd'] is None else
                'incomplete' if metrics['status'] == 'running' or unfinished else
                'partial' if metrics['cost_unavailable_calls'] else 'estimated')
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix(path.suffix + '.tmp')
            temporary.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding='utf-8')
            temporary.replace(path)

    @contextmanager
    def stage(self, name):
        previous, self.phase = self.phase, name
        started = perf_counter()
        self.log("STAGE", name)
        try:
            yield
        finally:
            entry = self.metrics["stages"].setdefault(name, self._new_stage())
            entry["duration_s"] += perf_counter() - started
            self.phase = previous

    def _start(self, kind, run_id, name):
        with self.lock:
            self.pending[run_id] = (perf_counter(), self.phase, kind, name)
            key = "llm_calls" if kind == "LLM" else "tool_calls"
            self.metrics[key] += 1
            stage = self.metrics["stages"].setdefault(self.phase, self._new_stage())
            stage[key] += 1
        self.log(kind, name)

    def on_chat_model_start(self, serialized, messages, *, run_id, **kwargs):
        metadata = kwargs.get("metadata") or {}
        model = (metadata.get("model_name") or metadata.get("ls_model_name") or
                 (kwargs.get("invocation_params") or {}).get("model") or self.metrics["model"])
        self._start("LLM", run_id, model)

    def on_llm_start(self, serialized, prompts, *, run_id, **kwargs):
        self.on_chat_model_start(serialized, prompts, run_id=run_id, **kwargs)

    def on_llm_end(self, response, *, run_id, **kwargs):
        with self.lock:
            started, phase, _, model = self.pending.pop(run_id)
            usage = None
            message = None
            if response.generations and response.generations[0]:
                message = getattr(response.generations[0][0], "message", None)
                usage = getattr(message, "usage_metadata", None)
                for call in getattr(message, "tool_calls", []):
                    is_result = call['name'] == self.result_tool_name
                    self.metrics["result_submissions" if is_result else "tool_call_requests"] += 1
                    self.metrics['tool_requests'].append(self.evidence({
                        'name': call['name'], 'arguments': call['args'],
                        'tool_call_id': call.get('id'), 'stage': phase, 'status': 'requested',
                        'kind': 'result' if is_result else 'tool'}))
            if usage is None:
                raw = (response.llm_output or {}).get("token_usage")
                if raw is not None:
                    usage = {"input_tokens": raw.get("prompt_tokens", 0),
                             "output_tokens": raw.get("completion_tokens", 0),
                             "total_tokens": raw.get("total_tokens", raw.get("prompt_tokens", 0) + raw.get("completion_tokens", 0)),
                             "input_token_details": {"cache_read": (raw.get("prompt_tokens_details") or {}).get("cached_tokens", 0),
                                "cache_creation": (raw.get("prompt_tokens_details") or {}).get("cache_write_tokens", 0)},
                             "output_token_details": {"reasoning": (raw.get("completion_tokens_details") or {}).get("reasoning_tokens", 0)}}
            if usage is None:
                self.metrics["usage_missing_calls"] += 1
                detail = "tokens=n/a (API не повернув usage)"
            else:
                for key in ("input_tokens", "output_tokens", "total_tokens"):
                    self.metrics[key] += usage.get(key, 0)
                for target, details_key, suffix in (("cached_input_tokens", "input_token_details", "cache_read"),
                        ("cache_write_input_tokens", "input_token_details", "cache_creation"),
                        ("reasoning_output_tokens", "output_token_details", "reasoning")):
                    self.metrics[target] += sum(value or 0 for key, value in (usage.get(details_key) or {}).items()
                        if key == suffix or key.endswith("_" + suffix))
                for key in ("input_tokens", "output_tokens"):
                    self.metrics["stages"][phase][key] += usage.get(key, 0)
                detail = f"in={usage.get('input_tokens', 0)} out={usage.get('output_tokens', 0)} total={usage.get('total_tokens', 0)}"
            service_tier = (getattr(message, "response_metadata", {}) or {}).get("service_tier") or (response.llm_output or {}).get("service_tier")
            if service_tier is None and usage:
                keys = (usage.get("input_token_details") or {}).keys()
                service_tier = next((tier for tier in ("flex", "priority") if any(key.startswith(tier + "_") for key in keys)), None)
            price = self.model_pricing.get(model) if model in self.model_pricing else (
                self.pricing if model == self.metrics["model"] else PRICES.get(model))
            cost = price.estimate(usage, service_tier=service_tier) if price and usage is not None else None
            stage = self.metrics["stages"][phase]
            if cost is None:
                self.metrics["cost_unavailable_calls"] += 1
                stage["cost_unavailable_calls"] += 1
            else:
                self.metrics["estimated_cost_usd"] = (self.metrics["estimated_cost_usd"] or 0) + cost["total_usd"]
                stage["estimated_cost_usd"] = (stage["estimated_cost_usd"] or 0) + cost["total_usd"]
            detail += f" | cost=${cost['total_usd']:.6f}" if cost else " | cost=n/a"
            self.metrics["llm_usage"].append({"stage": phase, "model": model,
                "duration_s": round(perf_counter() - started, 4), "usage": usage,
                "status": "completed", "service_tier": service_tier, "cost": cost})
            self.log("LLM OK", f"{perf_counter() - started:.2f}s | {detail}")

    def on_llm_error(self, error, *, run_id, **kwargs):
        with self.lock:
            pending = self.pending.pop(run_id, None)
            self.metrics["llm_errors"] += 1
            self.metrics["usage_missing_calls"] += 1
            self.metrics["cost_unavailable_calls"] += 1
            phase = pending[1] if pending else self.phase
            self.metrics["stages"].setdefault(phase, self._new_stage())["cost_unavailable_calls"] += 1
            self.metrics["llm_usage"].append({"stage": pending[1] if pending else self.phase,
                "model": pending[3] if pending else self.metrics["model"],
                "duration_s": round(perf_counter() - pending[0], 4) if pending else None,
                "usage": None, "cost": None, "status": "failed", "error_type": type(error).__name__})
        self.log("LLM ERR", type(error).__name__)

    def on_tool_start(self, serialized, input_str, *, run_id, **kwargs):
        arguments = kwargs.get("inputs")
        if arguments is None:
            try:
                arguments = json.loads(input_str)
            except (ValueError, TypeError):
                arguments = input_str
        self.tool_inputs[run_id] = {"arguments": self.evidence(arguments),
                                  "tool_call_id": kwargs.get("tool_call_id")}
        self._start("TOOL", run_id, f"{(serialized or {}).get('name', '?')} {input_str}")

    def on_tool_end(self, output, *, run_id, **kwargs):
        with self.lock:
            started, phase, _, name = self.pending.pop(run_id)
            failed = getattr(output, "status", None) == "error"
            self.metrics["tool_errors"] += int(failed)
        content = getattr(output, "content", output)
        data = content
        if isinstance(content, str):
            try:
                data = json.loads(content)
            except ValueError:
                pass
        data_error = isinstance(data, dict) and bool(data.get("error")) and not failed
        duration = perf_counter() - started
        with self.lock:
            self.metrics["tool_data_errors"] += int(data_error)
            self.metrics["tool_runs"].append({"stage": phase, "name": name.split(' ', 1)[0],
                **self.tool_inputs.pop(run_id, {}), "output": self.evidence(data),
                "duration_s": round(duration, 4), "status": "error" if failed else "data_error" if data_error else "completed"})
        self.log("TOOL ERR" if failed else "TOOL DATA" if data_error else "TOOL OK", f"{name.split(' ', 1)[0]} | {duration:.3f}s | {content}")

    def on_tool_error(self, error, *, run_id, **kwargs):
        with self.lock:
            pending = self.pending.pop(run_id, None)
            self.metrics["tool_errors"] += 1
            self.metrics["tool_runs"].append({"stage": pending[1] if pending else self.phase,
                **self.tool_inputs.pop(run_id, {}),
                "name": pending[3].split(' ', 1)[0] if pending else "?",
                "duration_s": round(perf_counter() - pending[0], 4) if pending else None,
                "status": "error", "error_type": type(error).__name__})
        self.log("TOOL ERR", type(error).__name__)

    def finish(self, status: str, path: Path | None = None):
        self.metrics["status"] = status
        self.metrics["duration_s"] = round(perf_counter() - self.started, 4)
        initialization = self.metrics["stages"].get("gliner_initialize", {}).get("duration_s", 0)
        self.metrics["gliner_initialization_s"] = round(initialization, 4)
        self.metrics["processing_duration_s"] = round(max(0, self.metrics["duration_s"] - initialization), 4)
        m = self.metrics
        m["cost_status"] = "unavailable" if m['estimated_cost_usd'] is None else "partial" if m["cost_unavailable_calls"] else "estimated"
        m["total_api_input_tokens"] = m["input_tokens"] + m["embedding_input_tokens"]
        m["total_api_tokens"] = m["total_tokens"] + m["embedding_input_tokens"]
        print("\n── Метрики запуску ───────────────────────────────────────────", file=self.stream)
        print(f"Статус: {status} | Час обробки: {m['processing_duration_s']:.2f}s | LLM: {m['llm_calls']} | Tools: {m['tool_calls']}", file=self.stream)
        if m['gliner_initialization_s']:
            print(f"Ініціалізація GLiNER (окремо): {m['gliner_initialization_s']:.2f}s", file=self.stream)
        print(f"Запитані моделлю tool calls: {m['tool_call_requests']}", file=self.stream)
        if m['result_submissions'] or m['result_retries']:
            print(f"Завершення задачі: submissions={m['result_submissions']} | виправлення={m['result_retries']} | повторні спроби={m['execution_retries']}", file=self.stream)
        print(f"Токени LLM: input={m['input_tokens']} | output={m['output_tokens']} | total={m['total_tokens']}", file=self.stream)
        print(f"Embeddings: calls={m['embedding_calls']} | input={m['embedding_input_tokens']} | errors={m['embedding_errors']} | без usage={m['embedding_usage_missing_calls']}", file=self.stream)
        print(f"Разом API-токенів (LLM + embeddings): {m['total_api_tokens']}", file=self.stream)
        print(f"Plan cache: {json.dumps(m['cache'], ensure_ascii=False)}", file=self.stream)
        print(f"Із них: cached input={m['cached_input_tokens']} | reasoning output={m['reasoning_output_tokens']}", file=self.stream)
        print(f"Cache writes: {m['cache_write_input_tokens']} input-токенів", file=self.stream)
        if m.get('llm_prompt_cache_policy'):
            print(f"API prompt cache: {m['llm_prompt_cache_policy']} | перевірка usage={m['llm_prompt_cache_compliant']}", file=self.stream)
        if m['estimated_cost_usd'] is None:
            print("Cost: n/a — тариф моделі невідомий; задайте COST_*_PER_MILLION.", file=self.stream)
        else:
            label = " (неповна сума)" if m['cost_unavailable_calls'] else ""
            print(f"Estimated cost: ${m['estimated_cost_usd']:.6f} USD{label}", file=self.stream)
            if m['cost_unavailable_calls']:
                print(f"Cost недоступний для {m['cost_unavailable_calls']} викликів: usage/тариф/режим обробки.", file=self.stream)
        print(f"Помилки: LLM={m['llm_errors']} | tools={m['tool_errors']} | без usage={m['usage_missing_calls']}", file=self.stream)
        if m['tool_data_errors']:
            print(f"Відповіді tools із предметною помилкою (наприклад ID не знайдено): {m['tool_data_errors']}", file=self.stream)
        if m['usage_missing_calls']:
            print("Сума токенів неповна: враховано лише отриманий usage, без оцінок.", file=self.stream)
        print(f"{'Етап':<24} {'Час, с':>8} {'LLM':>5} {'Tools':>6} {'Input':>8} {'Output':>8} {'Emb.in':>8} {'Cost, USD':>13}", file=self.stream)
        for name, stage in m["stages"].items():
            cost = f"${stage['estimated_cost_usd']:.6f}" if stage['estimated_cost_usd'] is not None else "n/a"
            if stage['cost_unavailable_calls'] and stage['estimated_cost_usd'] is not None:
                cost += "*"
            print(f"{name:<24} {stage['duration_s']:>8.2f} {stage['llm_calls']:>5} {stage['tool_calls']:>6} {stage['input_tokens']:>8} {stage['output_tokens']:>8} {stage['embedding_input_tokens']:>8} {cost:>13}", file=self.stream)
        if m['cost_unavailable_calls'] and self.pricing:
            print("* Неповна оцінка cost: частина викликів не врахована.", file=self.stream)
        print("─────────────────────────────────────────────────────────────", file=self.stream, flush=True)
        if path is not None:
            self.snapshot(path)
