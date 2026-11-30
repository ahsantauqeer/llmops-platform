"""Adapter for any OpenAI-compatible /chat/completions endpoint.

Works with: Ollama's /v1 endpoint, vLLM, LM Studio, Groq, OpenRouter, Together,
OpenAI itself, etc. This replaces a vLLM-specific adapter: vLLM serves this API.
"""
import json
from collections.abc import AsyncIterator

import httpx

from app.providers.base import (
    ProviderAdapter,
    ProviderError,
    ProviderRequest,
    ProviderResponse,
    StreamChunk,
    classify_http_status,
    raise_for_transport,
    request_timeout,
)


# Registry options consumed by the adapter itself, never forwarded to the provider.
_INTERNAL_OPTIONS = {"stream_include_usage"}


class OpenAICompatAdapter(ProviderAdapter):
    type_name = "openai_compatible"

    def _headers(self) -> dict:
        h = {"Content-Type": "application/json"}
        if self.api_key:
            h["Authorization"] = f"Bearer {self.api_key}"
        return h

    def build_payload(self, req: ProviderRequest) -> dict:
        payload: dict = {"model": req.provider_model, "messages": req.messages, "stream": False}
        for k, v in req.params.items():
            if v is not None:
                payload[k] = v
        for k, v in req.options.items():  # e.g. reasoning_effort
            if k not in _INTERNAL_OPTIONS:
                payload.setdefault(k, v)
        return payload

    @staticmethod
    def parse_response(data: dict) -> ProviderResponse:
        try:
            choice = data["choices"][0]
            content = choice["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise ProviderError("malformed_response", "response missing choices[0].message.content") from exc
        if content is None:
            content = ""
        if not isinstance(content, str):
            raise ProviderError("malformed_response", "message.content is not a string")
        usage = data.get("usage") or {}
        return ProviderResponse(
            content=content,
            finish_reason=choice.get("finish_reason"),
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
        )

    async def chat(self, req: ProviderRequest) -> ProviderResponse:
        try:
            resp = await self.client.post(
                f"{self.base_url}/chat/completions",
                json=self.build_payload(req),
                headers=self._headers(),
                timeout=request_timeout(req.timeout_s),
            )
        except httpx.HTTPError as exc:
            raise_for_transport(exc)
        if resp.status_code >= 400:
            raise ProviderError(classify_http_status(resp.status_code),
                                f"provider HTTP {resp.status_code}: {resp.text[:300]}", resp.status_code)
        try:
            data = resp.json()
        except ValueError as exc:
            raise ProviderError("malformed_response", "provider returned non-JSON body") from exc
        return self.parse_response(data)

    async def stream(self, req: ProviderRequest) -> AsyncIterator[StreamChunk]:
        """Parse OpenAI-style SSE: `data: {chunk}` lines terminated by `data: [DONE]`."""
        payload = self.build_payload(req)
        payload["stream"] = True
        # Ask for a final usage chunk. Set model option stream_include_usage: false for servers that reject it.
        if req.options.get("stream_include_usage", True):
            payload["stream_options"] = {"include_usage": True}
        finish_reason = None
        usage: dict = {}
        try:
            async with self.client.stream("POST", f"{self.base_url}/chat/completions", json=payload,
                                          headers=self._headers(), timeout=request_timeout(req.timeout_s)) as resp:
                if resp.status_code >= 400:
                    body = (await resp.aread()).decode("utf-8", "replace")[:300]
                    raise ProviderError(classify_http_status(resp.status_code),
                                        f"provider HTTP {resp.status_code}: {body}", resp.status_code)
                async for line in resp.aiter_lines():
                    line = line.strip()
                    if not line.startswith("data:"):
                        continue  # blank keep-alives, comments, event names
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        yield StreamChunk(done=True, finish_reason=finish_reason,
                                          prompt_tokens=usage.get("prompt_tokens"),
                                          completion_tokens=usage.get("completion_tokens"))
                        return
                    try:
                        data = json.loads(data_str)
                    except ValueError as exc:
                        raise ProviderError("malformed_response", "invalid JSON in provider stream") from exc
                    if data.get("error"):
                        raise ProviderError("server_error", f"provider stream error: {str(data['error'])[:300]}")
                    if data.get("usage"):
                        usage = data["usage"]
                    elif (data.get("x_groq") or {}).get("usage"):
                        usage = data["x_groq"]["usage"]
                    for choice in data.get("choices") or []:
                        content = (choice.get("delta") or {}).get("content")
                        if content:
                            yield StreamChunk(content=content)
                        if choice.get("finish_reason"):
                            finish_reason = choice["finish_reason"]
        except httpx.HTTPError as exc:
            raise_for_transport(exc)
        raise ProviderError("malformed_response", "provider stream ended without [DONE]")

    async def health(self) -> bool:
        try:
            resp = await self.client.get(f"{self.base_url}/models", headers=self._headers(), timeout=5)
            return resp.status_code == 200
        except httpx.HTTPError:
            return False
