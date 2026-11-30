"""Admin API schemas."""
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

ProviderType = Literal["ollama", "openai_compatible", "mock"]


class ProviderIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str = Field(pattern=r"^[a-zA-Z0-9_.-]{1,64}$")
    name: str
    type: ProviderType
    base_url: str = ""
    api_key_env: str | None = None
    max_concurrency: int = Field(default=1, ge=1, le=64)
    enabled: bool = True


class ProviderOut(ProviderIn):
    model_config = ConfigDict(from_attributes=True)
    healthy: bool | None = None


class ModelIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str = Field(pattern=r"^[a-zA-Z0-9_.-]{1,64}$")
    display_name: str | None = None
    alias: str = Field(pattern=r"^[a-zA-Z0-9_.-]{1,64}$")
    provider_id: str
    provider_model: str
    enabled: bool = True
    priority: int = 0
    timeout_s: float = Field(default=120.0, gt=0, le=1800)
    max_retries: int = Field(default=1, ge=0, le=5)
    context_limit: int | None = Field(default=None, gt=0)
    tags: list[str] = []
    options: dict = {}


class ModelPatch(BaseModel):
    model_config = ConfigDict(extra="forbid")
    display_name: str | None = None
    alias: str | None = Field(default=None, pattern=r"^[a-zA-Z0-9_.-]{1,64}$")
    provider_model: str | None = None
    enabled: bool | None = None
    priority: int | None = None
    timeout_s: float | None = Field(default=None, gt=0, le=1800)
    max_retries: int | None = Field(default=None, ge=0, le=5)
    context_limit: int | None = Field(default=None, gt=0)
    tags: list[str] | None = None
    options: dict | None = None


class ModelOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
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
    tags: list[str]
    options: dict


class ApiKeyCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    owner: str = Field(min_length=1, max_length=128)
    scopes: list[Literal["inference", "admin"]] = ["inference"]


class ApiKeyCreated(BaseModel):
    id: str
    owner: str
    scopes: list[str]
    api_key: str  # shown once; only the hash is stored
