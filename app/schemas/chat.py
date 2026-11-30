"""Public, provider-independent request/response schema (OpenAI-compatible shape)."""
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str = Field(max_length=48_000)


class ChatCompletionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model: str | None = Field(default=None, max_length=64, description="Model alias; default used if omitted")
    messages: list[ChatMessage] = Field(min_length=1, max_length=100)
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    top_p: float | None = Field(default=None, gt=0.0, le=1.0)
    max_tokens: int | None = Field(default=None, ge=1, le=4096)
    seed: int | None = None
    stop: list[str] | None = Field(default=None, max_length=4)
    stream: bool = False
    stream_options: dict | None = None  # accepted for OpenAI-client compatibility; usage is always sent
    # Platform extensions (not part of the OpenAI schema)
    allow_fallback: bool = True
    cache: bool | None = Field(default=None, description="false = bypass cache for this request")

    def generation_params(self) -> dict:
        return {
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_tokens": self.max_tokens,
            "seed": self.seed,
            "stop": self.stop,
        }


class Usage(BaseModel):
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    available: bool = False


class Choice(BaseModel):
    index: int = 0
    message: ChatMessage
    finish_reason: str | None = None


class PlatformMeta(BaseModel):
    request_id: str
    requested_alias: str | None
    resolved_alias: str
    model_id: str
    provider: str
    provider_model: str
    cache_hit: bool = False
    fallback_used: bool = False
    attempts: int = 1
    latency_ms: float
    route_reason: str
    streamed: bool = False
    ttft_ms: float | None = None


class ChatCompletionResponse(BaseModel):
    id: str
    object: str = "chat.completion"
    created: int
    model: str
    choices: list[Choice]
    usage: Usage
    llmops: PlatformMeta
