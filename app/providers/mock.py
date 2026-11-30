"""In-process mock provider for tests, gateway-overhead benchmarks and fault injection.

Model options:
  fail: "connection" | "timeout" | "server_error" | "malformed_response" | "rate_limited"
  fail_times: fail only the first N calls (then succeed) -- useful for retry tests
  delay_s: artificial latency before the (first) response
  token_delay_s: delay between streamed words
  fail_after_tokens: streaming only -- break the stream after N words (mid-stream failure)
"""
import asyncio
from collections.abc import AsyncIterator

from app.providers.base import ProviderAdapter, ProviderError, ProviderRequest, ProviderResponse, StreamChunk


class MockAdapter(ProviderAdapter):
    type_name = "mock"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.calls = 0
        self.healthy = True

    async def _prelude(self, req: ProviderRequest) -> None:
        self.calls += 1
        delay = float(req.options.get("delay_s", 0))
        if delay:
            if delay >= req.timeout_s:
                await asyncio.sleep(req.timeout_s)
                raise ProviderError("timeout", "mock provider timed out")
            await asyncio.sleep(delay)
        fail = req.options.get("fail")
        fail_times = req.options.get("fail_times")
        if fail and (fail_times is None or self.calls <= int(fail_times)):
            raise ProviderError(fail, f"mock injected failure: {fail}")

    @staticmethod
    def _answer(req: ProviderRequest) -> tuple[list[str], int]:
        last_user = next((m["content"] for m in reversed(req.messages) if m["role"] == "user"), "")
        words = f"echo: {last_user}".split()
        max_tokens = req.params.get("max_tokens")
        if max_tokens is not None:
            words = words[:max_tokens]
        prompt_tokens = sum(len(m["content"].split()) for m in req.messages)
        return words, prompt_tokens

    async def chat(self, req: ProviderRequest) -> ProviderResponse:
        await self._prelude(req)
        words, prompt_tokens = self._answer(req)
        return ProviderResponse(content=" ".join(words), finish_reason="stop",
                                prompt_tokens=prompt_tokens, completion_tokens=len(words))

    async def stream(self, req: ProviderRequest) -> AsyncIterator[StreamChunk]:
        await self._prelude(req)
        words, prompt_tokens = self._answer(req)
        token_delay = float(req.options.get("token_delay_s", 0))
        fail_after = req.options.get("fail_after_tokens")
        for i, word in enumerate(words):
            if fail_after is not None and i >= int(fail_after):
                raise ProviderError("connection", "mock stream interrupted")
            if token_delay:
                await asyncio.sleep(token_delay)
            yield StreamChunk(content=word if i == 0 else " " + word)
        yield StreamChunk(done=True, finish_reason="stop", prompt_tokens=prompt_tokens,
                          completion_tokens=len(words))

    async def health(self) -> bool:
        return self.healthy
