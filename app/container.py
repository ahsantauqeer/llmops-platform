"""Builds and holds the long-lived service objects (one per app instance)."""
import asyncio
import contextlib
import logging

import httpx

from app.core.auth import ensure_bootstrap_admin
from app.core.config import Settings
from app.core.logging import log_event
from app.db.database import Database
from app.db.seed import seed_if_empty
from app.providers.registry import Registry
from app.services.cache import MemoryCache, RedisCache, ResponseCache
from app.services.health import HealthTracker
from app.services.inference import InferenceService
from app.services.rate_limit import RateLimiter
from app.services.request_log import RequestLog

logger = logging.getLogger(__name__)


class Container:
    def __init__(self, settings: Settings, http_client: httpx.AsyncClient | None = None):
        self.settings = settings
        self.db = Database(settings.database_url)
        self.http = http_client or httpx.AsyncClient(timeout=httpx.Timeout(120.0, connect=5.0))
        self.registry = Registry(self.http, env_file=".env")  # provider credentials (e.g. GROQ_API_KEY)
        self.health = HealthTracker(cooldown_s=settings.unhealthy_cooldown_s)
        self.request_log = RequestLog(self.db)
        self.cache_backend = None
        self.cache: ResponseCache | None = None
        self.rate_limiter: RateLimiter | None = None
        self.inference: InferenceService | None = None
        self._health_task: asyncio.Task | None = None

    async def start(self, run_health_loop: bool = True) -> None:
        s = self.settings
        await self.db.create_all()
        await seed_if_empty(self.db, s.models_config_path)
        await ensure_bootstrap_admin(self.db, s.admin_api_key)
        if s.auth_enabled and not s.admin_api_key:
            log_event(logger, "LLMOPS_ADMIN_API_KEY is not set: admin endpoints are unusable until a key exists",
                      logging.WARNING)
        await self.registry.load(self.db)

        redis_client = None
        if s.redis_url:
            backend = RedisCache(s.redis_url)
            if await backend.ping():
                self.cache_backend = backend
                redis_client = backend.client
            else:
                log_event(logger, "Redis unreachable at startup; using in-memory cache", logging.WARNING)
        if self.cache_backend is None:
            self.cache_backend = MemoryCache(max_entries=s.cache_max_entries)
        self.cache = ResponseCache(self.cache_backend, s.cache_ttl_s, s.cache_max_response_bytes) \
            if s.cache_enabled else None
        self.rate_limiter = RateLimiter(s.rate_limit_per_minute, redis_client,
                                        breaker=getattr(self.cache_backend, "breaker", None))
        self.inference = InferenceService(s, self.registry, self.health, self.cache, self.request_log)

        if run_health_loop:
            self._health_task = asyncio.create_task(
                self.health.run_forever(self.registry, s.health_check_interval_s))
        log_event(logger, "platform started", db=s.database_url.split("://")[0],
                  cache=getattr(self.cache_backend, "backend", None), models=len(self.registry.models))

    async def reload_registry(self) -> None:
        await self.registry.load(self.db)
        for pid in self.registry.changed_providers:  # new URL/key: old failures no longer apply
            self.health.reset(pid)

    async def stop(self) -> None:
        if self._health_task:
            self._health_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._health_task
        if self.cache_backend:
            await self.cache_backend.close()
        await self.http.aclose()
        await self.db.dispose()
