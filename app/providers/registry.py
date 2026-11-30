"""In-memory snapshot of the provider/model registry, rebuilt from the DB on change."""
import asyncio
import logging
import os
from dataclasses import dataclass, field

import httpx
from dotenv import dotenv_values
from sqlalchemy import select

from app.core.logging import log_event
from app.db.database import Database
from app.db.models import Model, Provider
from app.providers.base import ProviderAdapter
from app.providers.mock import MockAdapter
from app.providers.ollama import OllamaAdapter
from app.providers.openai_compat import OpenAICompatAdapter

logger = logging.getLogger(__name__)

ADAPTERS: dict[str, type[ProviderAdapter]] = {
    "ollama": OllamaAdapter,
    "openai_compatible": OpenAICompatAdapter,
    "mock": MockAdapter,
}


@dataclass(frozen=True)
class ProviderConfig:
    id: str
    name: str
    type: str
    base_url: str
    api_key_env: str | None
    max_concurrency: int
    enabled: bool


@dataclass(frozen=True)
class ModelConfig:
    id: str
    display_name: str
    alias: str
    provider_id: str
    provider_model: str
    enabled: bool
    priority: int
    timeout_s: float
    max_retries: int
    context_limit: int | None
    tags: tuple = ()
    options: dict = field(default_factory=dict, hash=False, compare=False)


class Registry:
    def __init__(self, client: httpx.AsyncClient, env_file: str | None = None):
        self.client = client
        self.env_file = env_file
        self.providers: dict[str, ProviderConfig] = {}
        self.models: dict[str, ModelConfig] = {}
        self.adapters: dict[str, ProviderAdapter] = {}
        self.semaphores: dict[str, asyncio.Semaphore] = {}
        self._sem_sizes: dict[str, int] = {}
        self.version = 0
        self.changed_providers: set[str] = set()  # adapters rebuilt by the last apply()

    async def load(self, db: Database) -> None:
        async with db.sessionmaker() as session:
            providers = (await session.scalars(select(Provider))).all()
            models = (await session.scalars(select(Model))).all()
        self.apply(
            [ProviderConfig(p.id, p.name, p.type, p.base_url, p.api_key_env, p.max_concurrency, p.enabled)
             for p in providers],
            [ModelConfig(m.id, m.display_name, m.alias, m.provider_id, m.provider_model, m.enabled, m.priority,
                         m.timeout_s, m.max_retries, m.context_limit, tuple(m.tags or ()), dict(m.options or {}))
             for m in models],
        )

    def _secret(self, name: str) -> str | None:
        """Provider credentials: process environment first, then the .env file.

        The .env file is re-read on every registry reload, so a newly saved key is picked
        up by any admin change (or a restart) without exporting it to the shell.
        """
        value = os.environ.get(name)
        if not value and self.env_file and os.path.exists(self.env_file):
            value = dotenv_values(self.env_file).get(name)
        return value.strip() if value else None

    def apply(self, providers: list[ProviderConfig], models: list[ModelConfig]) -> None:
        new_adapters: dict[str, ProviderAdapter] = {}
        changed: set[str] = set()
        for p in providers:
            cls = ADAPTERS.get(p.type)
            if cls is None:
                log_event(logger, "unknown provider type; skipping", logging.WARNING, provider=p.id, type=p.type)
                continue
            old = self.adapters.get(p.id)
            api_key = self._secret(p.api_key_env) if p.api_key_env else None
            if p.enabled and p.api_key_env and not api_key:
                log_event(logger, "provider enabled but its credential is not set", logging.WARNING,
                          provider=p.id, env_var=p.api_key_env)
            if old and type(old) is cls and old.base_url == p.base_url.rstrip("/") and old.api_key == api_key:
                new_adapters[p.id] = old  # keep state (e.g. mock call counters)
            else:
                new_adapters[p.id] = cls(p.id, p.base_url, self.client, api_key=api_key)
                changed.add(p.id)
            if self._sem_sizes.get(p.id) != p.max_concurrency:
                self.semaphores[p.id] = asyncio.Semaphore(p.max_concurrency)
                self._sem_sizes[p.id] = p.max_concurrency
        self.providers = {p.id: p for p in providers}
        self.models = {m.id: m for m in models}
        self.adapters = new_adapters
        self.changed_providers = changed
        self.version += 1

    def all_aliases(self) -> set[str]:
        return {m.alias for m in self.models.values()}

    def models_for_alias(self, alias: str) -> list[ModelConfig]:
        """Enabled models (with an enabled, known provider) for an alias, highest priority first."""
        out = [
            m for m in self.models.values()
            if m.alias == alias and m.enabled
            and m.provider_id in self.adapters
            and self.providers.get(m.provider_id) is not None
            and self.providers[m.provider_id].enabled
        ]
        return sorted(out, key=lambda m: (-m.priority, m.id))

    def adapter(self, provider_id: str) -> ProviderAdapter:
        return self.adapters[provider_id]

    def semaphore(self, provider_id: str) -> asyncio.Semaphore:
        return self.semaphores[provider_id]
