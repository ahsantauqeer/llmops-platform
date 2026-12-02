"""Adapter for Ollama's native /api/chat endpoint."""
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

# Registry options that map to top-level Ollama request fields rather than "options".
_TOP_LEVEL = {"think", "keep_alive", "format"}


def ollama_format(response_format: dict | None):
    """OpenAI response_format -> Ollama `format` ("json" or a JSON schema). None = leave unset."""
    if not response_format:
        return None
    kind = response_format.get("type")
    if kind == "json_object":
        return "json"
    if kind == "json_schema":
        return (response_format.get("json_schema") or {}).get("schema")
    return None


class OllamaAdapter(ProviderAdapter):
    type_name = "ollama"

    def build_payload(self, req: ProviderRequest) -> dict:
        options: dict = {}
        p = req.params
        if p.get("temperature") is not None:
            options["temperature"] = p["temperature"]
        if p.get("top_p") is not None:
            options["top_p"] = p["top_p"]
        if p.get("max_tokens") is not None:
            options["num_predict"] = p["max_tokens"]
        if p.get("seed") is not None:
            options["seed"] = p["seed"]
        if p.get("stop"):
            options["stop"] = p["stop"]

        payload: dict = {"model": req.provider_model, "messages": req.messages, "stream": False}
        for k, v in req.options.items():
            if k in _TOP_LEVEL:
                payload[k] = v
            else:
                options.setdefault(k, v)  # e.g. num_ctx; request params win
        if options:
            payload["options"] = options
        # Request-level structured output and reasoning override the registry defaults.
        fmt = ollama_format(p.get("response_format"))
        if fmt is not None:
            payload["format"] = fmt
        if p.get("reasoning_effort") == "none":
            payload["think"] = False
        return payload

    @staticmethod
    def parse_response(data: dict) -> ProviderResponse:
        try:
            content = data["message"]["content"]
        except (KeyError, TypeError) as exc:
            raise ProviderError("malformed_response", "Ollama response missing message.content") from exc
        if not isinstance(content, str):
            raise ProviderError("malformed_response", "Ollama message.content is not a string")
        eval_count = data.get("eval_count")
        eval_ns = data.get("eval_duration")
        tps = None
        if isinstance(eval_count, int) and isinstance(eval_ns, (int, float)) and eval_ns > 0:
            tps = eval_count / (eval_ns / 1e9)
        return ProviderResponse(
            content=content,
            finish_reason=data.get("done_reason"),
            prompt_tokens=data.get("prompt_eval_count"),
            completion_tokens=eval_count,
            tokens_per_second=tps,
        )

    async def chat(self, req: ProviderRequest) -> ProviderResponse:
        try:
            resp = await self.client.post(
                f"{self.base_url}/api/chat", json=self.build_payload(req), timeout=request_timeout(req.timeout_s)
            )
        except httpx.HTTPError as exc:
            raise_for_transport(exc)
        if resp.status_code >= 400:
            detail = resp.text[:300]
            raise ProviderError(classify_http_status(resp.status_code), f"Ollama HTTP {resp.status_code}: {detail}",
                                resp.status_code)
        try:
            data = resp.json()
        except ValueError as exc:
            raise ProviderError("malformed_response", "Ollama returned non-JSON body") from exc
        return self.parse_response(data)

    async def stream(self, req: ProviderRequest) -> AsyncIterator[StreamChunk]:
        """Ollama streams newline-delimited JSON; the final line has done=true plus timing/usage."""
        payload = self.build_payload(req)
        payload["stream"] = True
        try:
            async with self.client.stream("POST", f"{self.base_url}/api/chat", json=payload,
                                          timeout=request_timeout(req.timeout_s)) as resp:
                if resp.status_code >= 400:
                    body = (await resp.aread()).decode("utf-8", "replace")[:300]
                    raise ProviderError(classify_http_status(resp.status_code),
                                        f"Ollama HTTP {resp.status_code}: {body}", resp.status_code)
                async for line in resp.aiter_lines():
                    if not line.strip():
                        continue
                    try:
                        data = json.loads(line)
                    except ValueError as exc:
                        raise ProviderError("malformed_response", "Ollama stream line is not JSON") from exc
                    if data.get("error"):
                        raise ProviderError("server_error", f"Ollama stream error: {str(data['error'])[:300]}")
                    content = (data.get("message") or {}).get("content") or ""
                    if not isinstance(content, str):
                        raise ProviderError("malformed_response", "Ollama message.content is not a string")
                    if content:
                        yield StreamChunk(content=content)
                    if data.get("done"):
                        final = self.parse_response({**data, "message": {"content": ""}})
                        yield StreamChunk(done=True, finish_reason=final.finish_reason,
                                          prompt_tokens=final.prompt_tokens,
                                          completion_tokens=final.completion_tokens,
                                          tokens_per_second=final.tokens_per_second)
                        return
        except httpx.HTTPError as exc:
            raise_for_transport(exc)
        raise ProviderError("malformed_response", "Ollama stream ended without done=true")

    async def health(self) -> bool:
        try:
            resp = await self.client.get(f"{self.base_url}/api/version", timeout=5)
            return resp.status_code == 200
        except httpx.HTTPError:
            return False
