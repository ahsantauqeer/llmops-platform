"""Exact-match response cache (Redis, or in-process memory fallback).

The key covers everything that influences the output: resolved model + its
provider options, normalised messages, all generation params, a cache schema
version, and the tenant (API key) boundary. Cache failures degrade to a miss.
"""
import hashlib
import json
import logging
import time
from collections import OrderedDict

from app.core.logging import log_event
from app.services import metrics

logger = logging.getLogger(__name__)

CACHE_KEY_VERSION = "v1"


def build_cache_key(
    *, model_id: str, provider_model: str, model_options: dict, messages: list[dict], params: dict, tenant: str
) -> str:
    material = {
        "v": CACHE_KEY_VERSION,
        "model_id": model_id,
        "provider_model": provider_model,
        "model_options": model_options,
        "messages": [{"role": m["role"], "content": m["content"]} for m in messages],
        "params": {k: v for k, v in sorted(params.items()) if v is not None},
        "tenant": tenant,
    }
    blob = json.dumps(material, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return "llmops:cache:" + hashlib.sha256(blob.encode("utf-8")).hexdigest()


def is_cacheable(*, enabled: bool, cache_flag: bool | None, temperature: float | None, seed: int | None,
                 max_temperature: float) -> bool:
    if not enabled or cache_flag is False:
        return False
    if cache_flag is True or seed is not None:
        return True
    return temperature is not None and temperature <= max_temperature


class CircuitOpenError(ConnectionError):
    """Raised instantly instead of waiting on a dependency known to be down."""


class CircuitBreaker:
    """After a failure, skip the dependency for `cooldown_s` instead of paying its timeout on every request.

    Found by a live Redis-outage test: without it, each request waited ~2 s per Redis call
    (rate limit + cache read + cache write = ~6 s) before failing open.
    """

    def __init__(self, name: str, cooldown_s: float = 10.0, clock=time.monotonic):
        self.name = name
        self.cooldown_s = cooldown_s
        self.clock = clock
        self.open_until = 0.0

    @property
    def is_open(self) -> bool:
        return self.clock() < self.open_until

    def trip(self) -> None:
        if not self.is_open:
            log_event(logger, "circuit opened; using fallback", logging.WARNING, dependency=self.name,
                      cooldown_s=self.cooldown_s)
        self.open_until = self.clock() + self.cooldown_s

    def reset(self) -> None:
        self.open_until = 0.0


class MemoryCache:
    backend = "memory"

    def __init__(self, max_entries: int = 1000, clock=time.monotonic):
        self.max_entries = max_entries
        self.clock = clock
        self._data: OrderedDict[str, tuple[float, str]] = OrderedDict()

    async def get(self, key: str) -> str | None:
        item = self._data.get(key)
        if item is None:
            return None
        expires, value = item
        if self.clock() >= expires:
            self._data.pop(key, None)
            return None
        self._data.move_to_end(key)
        return value

    async def set(self, key: str, value: str, ttl_s: int) -> None:
        self._data[key] = (self.clock() + ttl_s, value)
        self._data.move_to_end(key)
        while len(self._data) > self.max_entries:
            self._data.popitem(last=False)

    async def ping(self) -> bool:
        return True

    async def close(self) -> None:
        pass


class RedisCache:
    backend = "redis"

    def __init__(self, url: str, breaker: "CircuitBreaker | None" = None):
        import redis.asyncio as redis  # optional dependency path

        self.client = redis.from_url(url, socket_connect_timeout=1, socket_timeout=1, decode_responses=True)
        self.breaker = breaker or CircuitBreaker("redis")

    async def _guarded(self, coro_fn):
        if self.breaker.is_open:
            raise CircuitOpenError("redis circuit open")
        try:
            return await coro_fn()
        except Exception:
            self.breaker.trip()
            raise

    async def get(self, key: str) -> str | None:
        return await self._guarded(lambda: self.client.get(key))

    async def set(self, key: str, value: str, ttl_s: int) -> None:
        await self._guarded(lambda: self.client.set(key, value, ex=ttl_s))

    async def ping(self) -> bool:
        try:
            ok = bool(await self.client.ping())
        except Exception:
            return False
        if ok:
            self.breaker.reset()
        return ok

    async def close(self) -> None:
        await self.client.aclose()


class ResponseCache:
    """Wraps a backend with metrics, size limits and fail-open error handling."""

    def __init__(self, backend, ttl_s: int, max_response_bytes: int):
        self.backend = backend
        self.ttl_s = ttl_s
        self.max_response_bytes = max_response_bytes

    async def get(self, key: str) -> dict | None:
        try:
            raw = await self.backend.get(key)
        except Exception as exc:
            metrics.CACHE_REQUESTS.labels(result="error").inc()
            if not isinstance(exc, CircuitOpenError):  # don't log every request while the circuit is open
                log_event(logger, "cache read failed; treating as miss", logging.WARNING, error=type(exc).__name__)
            return None
        if raw is None:
            metrics.CACHE_REQUESTS.labels(result="miss").inc()
            return None
        metrics.CACHE_REQUESTS.labels(result="hit").inc()
        return json.loads(raw)

    async def set(self, key: str, value: dict) -> bool:
        raw = json.dumps(value)
        if len(raw.encode("utf-8")) > self.max_response_bytes:
            return False
        try:
            await self.backend.set(key, raw, self.ttl_s)
            return True
        except Exception as exc:
            if not isinstance(exc, CircuitOpenError):
                log_event(logger, "cache write failed", logging.WARNING, error=type(exc).__name__)
            return False
