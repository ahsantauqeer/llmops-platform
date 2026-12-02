"""Application settings, loaded from environment variables / .env file."""
from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_prefix="LLMOPS_", extra="ignore")

    app_name: str = "llmops-platform"
    environment: str = "development"
    log_level: str = "INFO"

    # Persistence. SQLite by default so the platform runs without Docker.
    # PostgreSQL example: postgresql+asyncpg://llmops:llmops@localhost:5432/llmops
    database_url: str = "sqlite+aiosqlite:///./data/llmops.db"

    # Seed file used to populate providers/models on first start (empty DB).
    models_config_path: str = "config/models.yaml"
    default_model_alias: str = "fast"

    # Auth. The bootstrap admin key is hashed into the api_keys table on startup.
    auth_enabled: bool = True
    admin_api_key: str = ""

    # Cache. Empty redis_url -> in-process memory cache.
    cache_enabled: bool = True
    redis_url: str = ""
    cache_ttl_s: int = 3600
    cache_max_response_bytes: int = 100_000
    cache_max_entries: int = 1000  # memory backend only
    # Only requests with temperature <= this value are cached (full params are in the key anyway).
    cache_max_temperature: float = 0.3

    # Request limits
    rate_limit_per_minute: int = 60
    max_body_bytes: int = 256_000
    max_input_chars: int = 48_000
    max_output_tokens: int = 4096
    # One time budget per request, shared by queueing, retries and fallbacks (0 = no deadline).
    # Clients can ask for less with `deadline_s`, never more.
    request_deadline_s: float = 300.0

    # Provider health checking
    health_check_interval_s: int = 30
    unhealthy_cooldown_s: int = 30


@lru_cache
def get_settings() -> Settings:
    return Settings()
