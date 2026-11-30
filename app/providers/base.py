"""Provider adapter interface and shared error classification."""
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from dataclasses import dataclass, field

import httpx


@dataclass
class ProviderRequest:
    provider_model: str
    messages: list[dict]
    params: dict  # temperature, top_p, max_tokens, seed, stop (None = provider default)
    options: dict = field(default_factory=dict)  # model-specific extras from the registry
    timeout_s: float = 120.0


@dataclass
class ProviderResponse:
    content: str
    finish_reason: str | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    tokens_per_second: float | None = None

    @property
    def usage_available(self) -> bool:
        return self.prompt_tokens is not None and self.completion_tokens is not None


@dataclass
class StreamChunk:
    """One streamed piece. The last chunk has done=True and carries finish reason / usage."""
    content: str = ""
    done: bool = False
    finish_reason: str | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    tokens_per_second: float | None = None


# Error categories. Retryable ones are transient; the others need a client/config fix.
RETRYABLE = {"connection", "rate_limited", "server_error"}


class ProviderError(Exception):
    def __init__(self, category: str, message: str, status_code: int | None = None):
        super().__init__(message)
        self.category = category
        self.message = message
        self.status_code = status_code

    @property
    def retryable(self) -> bool:
        return self.category in RETRYABLE

    @property
    def marks_unhealthy(self) -> bool:
        # Connection refused / timeouts suggest the backend is down or overloaded.
        return self.category in {"connection", "timeout"}


def classify_http_status(status: int) -> str:
    if status == 429:
        return "rate_limited"
    if status in (401, 403):
        return "auth"
    if status == 404:
        return "model_not_found"
    if status in (400, 413, 422):
        return "bad_request"
    if status >= 500:
        return "server_error"
    return "bad_request"


def raise_for_transport(exc: Exception) -> None:
    """Translate httpx exceptions into ProviderError."""
    if isinstance(exc, httpx.ConnectTimeout):
        # Could not even open a connection: treat as unreachable, not as a slow model.
        raise ProviderError("connection", "cannot reach provider: ConnectTimeout") from exc
    if isinstance(exc, httpx.TimeoutException):
        raise ProviderError("timeout", f"provider timed out: {type(exc).__name__}") from exc
    if isinstance(exc, (httpx.ConnectError, httpx.RemoteProtocolError, httpx.ReadError, httpx.WriteError)):
        raise ProviderError("connection", f"cannot reach provider: {type(exc).__name__}") from exc
    raise ProviderError("connection", f"transport error: {type(exc).__name__}") from exc


CONNECT_TIMEOUT_S = 3.0


def request_timeout(total_s: float) -> httpx.Timeout:
    """Long read timeout for slow generation, short connect timeout to detect dead hosts fast."""
    return httpx.Timeout(total_s, connect=min(CONNECT_TIMEOUT_S, total_s))


class ProviderAdapter(ABC):
    type_name: str = "base"

    def __init__(self, provider_id: str, base_url: str, client: httpx.AsyncClient, api_key: str | None = None):
        self.provider_id = provider_id
        self.base_url = base_url.rstrip("/")
        self.client = client
        self.api_key = api_key

    @abstractmethod
    async def chat(self, req: ProviderRequest) -> ProviderResponse: ...

    @abstractmethod
    async def health(self) -> bool: ...

    async def stream(self, req: ProviderRequest) -> AsyncIterator[StreamChunk]:
        """Default for backends without native streaming: one content chunk, then done."""
        resp = await self.chat(req)
        if resp.content:
            yield StreamChunk(content=resp.content)
        yield StreamChunk(done=True, finish_reason=resp.finish_reason, prompt_tokens=resp.prompt_tokens,
                          completion_tokens=resp.completion_tokens, tokens_per_second=resp.tokens_per_second)
