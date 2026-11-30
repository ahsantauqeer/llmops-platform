import httpx
import pytest

from app.providers.base import ProviderError, ProviderRequest, classify_http_status
from app.providers.ollama import OllamaAdapter
from app.providers.openai_compat import OpenAICompatAdapter
from app.services.rate_limit import RateLimiter
from app.core.errors import PlatformError


def req(**kw):
    base = dict(provider_model="qwen", messages=[{"role": "user", "content": "hi"}],
                params={"temperature": 0.2, "max_tokens": 50, "top_p": None, "seed": None, "stop": None},
                options={"think": False, "num_ctx": 4096})
    base.update(kw)
    return ProviderRequest(**base)


def test_ollama_payload_mapping():
    a = OllamaAdapter("o", "http://x", httpx.AsyncClient())
    p = a.build_payload(req())
    assert p["think"] is False  # top-level field
    assert p["stream"] is False
    assert p["options"] == {"temperature": 0.2, "num_predict": 50, "num_ctx": 4096}


def test_ollama_parse_normalises_usage_and_throughput():
    r = OllamaAdapter.parse_response({"message": {"content": "hey"}, "done_reason": "stop",
                                      "prompt_eval_count": 10, "eval_count": 20, "eval_duration": 2_000_000_000})
    assert r.content == "hey" and r.prompt_tokens == 10 and r.completion_tokens == 20
    assert r.tokens_per_second == pytest.approx(10.0)
    assert r.usage_available


def test_ollama_parse_missing_usage_marks_unavailable():
    r = OllamaAdapter.parse_response({"message": {"content": "hey"}})
    assert not r.usage_available


@pytest.mark.parametrize("bad", [{}, {"message": None}, {"message": {"content": 5}}])
def test_ollama_malformed(bad):
    with pytest.raises(ProviderError) as e:
        OllamaAdapter.parse_response(bad)
    assert e.value.category == "malformed_response" and not e.value.retryable


def test_openai_payload_and_parse():
    a = OpenAICompatAdapter("o", "http://x/v1", httpx.AsyncClient(), api_key="sk-test")
    p = a.build_payload(req(options={"reasoning_effort": "none"}))
    assert p["max_tokens"] == 50 and "top_p" not in p and p["reasoning_effort"] == "none"
    assert a._headers()["Authorization"] == "Bearer sk-test"
    r = OpenAICompatAdapter.parse_response({"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
                                            "usage": {"prompt_tokens": 3, "completion_tokens": 1}})
    assert r.content == "ok" and r.prompt_tokens == 3


def test_openai_malformed():
    with pytest.raises(ProviderError):
        OpenAICompatAdapter.parse_response({"choices": []})


@pytest.mark.parametrize("status,category,retryable", [
    (429, "rate_limited", True), (500, "server_error", True), (503, "server_error", True),
    (400, "bad_request", False), (401, "auth", False), (404, "model_not_found", False),
])
def test_http_status_classification(status, category, retryable):
    c = classify_http_status(status)
    assert c == category
    assert ProviderError(c, "x").retryable is retryable


async def test_transport_errors_become_provider_errors():
    def boom(request):
        raise httpx.ConnectError("refused")
    a = OllamaAdapter("o", "http://x", httpx.AsyncClient(transport=httpx.MockTransport(boom)))
    with pytest.raises(ProviderError) as e:
        await a.chat(req())
    assert e.value.category == "connection" and e.value.marks_unhealthy


async def test_rate_limiter_fixed_window():
    t = [120.0]
    rl = RateLimiter(2, clock=lambda: t[0])
    await rl.check("k")
    await rl.check("k")
    with pytest.raises(PlatformError) as e:
        await rl.check("k")
    assert e.value.status_code == 429
    await rl.check("other-key")  # separate budget per key
    t[0] = 181  # next window
    await rl.check("k")


# ---------- streaming parsers ----------

async def collect(agen):
    return [c async for c in agen]


def sse_transport(body: str, status: int = 200):
    def handler(request):
        payload = __import__("json").loads(request.content)
        assert payload["stream"] is True
        return httpx.Response(status, content=body.encode(), headers={"Content-Type": "text/event-stream"})
    return httpx.MockTransport(handler)


async def test_openai_stream_parses_deltas_and_usage():
    body = (
        'data: {"choices":[{"delta":{"role":"assistant"},"finish_reason":null}]}\n\n'
        ': keep-alive\n\n'
        'data: {"choices":[{"delta":{"content":"Hel"},"finish_reason":null}]}\n\n'
        'data: {"choices":[{"delta":{"content":"lo"},"finish_reason":"stop"}]}\n\n'
        'data: {"choices":[],"usage":{"prompt_tokens":5,"completion_tokens":2}}\n\n'
        'data: [DONE]\n\n'
    )
    a = OpenAICompatAdapter("o", "http://x/v1", httpx.AsyncClient(transport=sse_transport(body)))
    chunks = await collect(a.stream(req()))
    assert "".join(c.content for c in chunks) == "Hello"
    final = chunks[-1]
    assert final.done and final.finish_reason == "stop"
    assert (final.prompt_tokens, final.completion_tokens) == (5, 2)


async def test_openai_stream_groq_usage_location():
    body = ('data: {"choices":[{"delta":{"content":"x"},"finish_reason":"stop"}],'
            '"x_groq":{"usage":{"prompt_tokens":1,"completion_tokens":1}}}\n\ndata: [DONE]\n\n')
    a = OpenAICompatAdapter("o", "http://x/v1", httpx.AsyncClient(transport=sse_transport(body)))
    assert (await collect(a.stream(req())))[-1].completion_tokens == 1


async def test_openai_stream_without_done_is_malformed():
    body = 'data: {"choices":[{"delta":{"content":"x"}}]}\n\n'
    a = OpenAICompatAdapter("o", "http://x/v1", httpx.AsyncClient(transport=sse_transport(body)))
    with pytest.raises(ProviderError) as e:
        await collect(a.stream(req()))
    assert e.value.category == "malformed_response"


async def test_openai_stream_http_error_classified():
    a = OpenAICompatAdapter("o", "http://x/v1", httpx.AsyncClient(transport=sse_transport("busy", 429)))
    with pytest.raises(ProviderError) as e:
        await collect(a.stream(req()))
    assert e.value.category == "rate_limited"


def test_internal_options_not_forwarded():
    a = OpenAICompatAdapter("o", "http://x/v1", httpx.AsyncClient())
    p = a.build_payload(req(options={"stream_include_usage": False, "reasoning_effort": "none"}))
    assert "stream_include_usage" not in p and p["reasoning_effort"] == "none"


async def test_ollama_stream_parses_ndjson():
    lines = [
        '{"message":{"content":"Hi"},"done":false}',
        '{"message":{"content":" there"},"done":false}',
        '{"message":{"content":""},"done":true,"done_reason":"stop","prompt_eval_count":3,'
        '"eval_count":2,"eval_duration":1000000000}',
    ]
    a = OllamaAdapter("o", "http://x", httpx.AsyncClient(transport=sse_transport("\n".join(lines))))
    chunks = await collect(a.stream(req()))
    assert "".join(c.content for c in chunks) == "Hi there"
    assert chunks[-1].done and chunks[-1].tokens_per_second == pytest.approx(2.0)


async def test_ollama_stream_error_line():
    a = OllamaAdapter("o", "http://x", httpx.AsyncClient(transport=sse_transport('{"error":"model crashed"}')))
    with pytest.raises(ProviderError) as e:
        await collect(a.stream(req()))
    assert e.value.category == "server_error"
