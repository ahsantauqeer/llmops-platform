"""v1.1: structured-output passthrough, per-request reasoning override, request deadline.

These are what ResearchPilot and the distilled judge need from the gateway:
ResearchPilot sends `response_format` (JSON mode) on every call, and the 771 s incident showed
that per-candidate timeouts must share one overall budget.
"""
import time

import httpx

from app.providers.ollama import OllamaAdapter, ollama_format
from app.providers.openai_compat import OpenAICompatAdapter
from app.providers.base import ProviderRequest
from app.services.cache import build_cache_key
from tests.conftest import chat


def _req(params):
    base = {"temperature": 0, "max_tokens": None, "top_p": None, "seed": None, "stop": None,
            "response_format": None, "reasoning_effort": None}
    base.update(params)
    return ProviderRequest(provider_model="m", messages=[{"role": "user", "content": "hi"}], params=base,
                           options={"think": True, "num_ctx": 4096})


# ---------------------------------------------------------------- structured output
def test_ollama_format_mapping():
    assert ollama_format(None) is None
    assert ollama_format({"type": "text"}) is None
    assert ollama_format({"type": "json_object"}) == "json"
    schema = {"type": "object", "properties": {"sufficient": {"type": "boolean"}}}
    assert ollama_format({"type": "json_schema", "json_schema": {"name": "v", "schema": schema}}) == schema


def test_ollama_payload_gets_format_and_think_override():
    a = OllamaAdapter("o", "http://x", httpx.AsyncClient())
    p = a.build_payload(_req({"response_format": {"type": "json_object"}, "reasoning_effort": "none"}))
    assert p["format"] == "json"
    assert p["think"] is False  # request override beats the registry's think: true
    assert "response_format" not in p["options"] and "reasoning_effort" not in p["options"]
    assert p["options"]["num_ctx"] == 4096


def test_openai_payload_forwards_response_format():
    a = OpenAICompatAdapter("g", "http://x", httpx.AsyncClient())
    p = a.build_payload(_req({"response_format": {"type": "json_object"}, "reasoning_effort": "medium"}))
    assert p["response_format"] == {"type": "json_object"}
    assert p["reasoning_effort"] == "medium"


def test_api_accepts_response_format_and_rejects_bad_ones(client, admin_headers):
    ok = chat(client, admin_headers, model="echo", response_format={"type": "json_object"},
              reasoning_effort="none", temperature=0)
    assert ok.status_code == 200
    bad = chat(client, admin_headers, model="echo", response_format={"type": "xml"})
    assert bad.status_code in (400, 422)
    bad_schema = chat(client, admin_headers, model="echo", response_format={"type": "json_schema"})
    assert bad_schema.status_code in (400, 422)


def test_response_format_is_part_of_cache_key():
    common = dict(model_id="m", provider_model="p", model_options={}, messages=[{"role": "user", "content": "x"}],
                  tenant="t")
    k1 = build_cache_key(params={"temperature": 0}, **common)
    k2 = build_cache_key(params={"temperature": 0, "response_format": {"type": "json_object"}}, **common)
    assert k1 != k2


# ---------------------------------------------------------------- request deadline
def _add_slow_chain(client, admin_headers):
    """Alias with two slow candidates, each with a 2 s timeout: without a deadline ~4 s."""
    for mid, prio in (("slow-a", 10), ("slow-b", 5)):
        r = client.post("/admin/models", json={
            "id": mid, "alias": "slow-chain", "provider_id": "mock", "provider_model": "echo",
            "priority": prio, "timeout_s": 2, "max_retries": 0, "options": {"delay_s": 30}},
            headers=admin_headers)
        assert r.status_code == 201, r.text


def test_client_deadline_caps_the_whole_fallback_chain(client, admin_headers):
    _add_slow_chain(client, admin_headers)
    t0 = time.perf_counter()
    r = chat(client, admin_headers, model="slow-chain", deadline_s=0.6, cache=False)
    elapsed = time.perf_counter() - t0
    assert r.status_code == 504
    assert r.json()["error"]["code"] == "request_deadline_exceeded"
    assert elapsed < 2.0  # one model timeout alone would be 2 s


def test_server_deadline_applies_without_client_value(make_client, admin_headers):
    c = make_client(request_deadline_s=0.6)
    _add_slow_chain(c, admin_headers)
    t0 = time.perf_counter()
    r = chat(c, admin_headers, model="slow-chain", cache=False)
    assert r.status_code == 504 and r.json()["error"]["code"] == "request_deadline_exceeded"
    assert time.perf_counter() - t0 < 2.0


def test_client_cannot_extend_server_deadline(make_client, admin_headers):
    c = make_client(request_deadline_s=0.6)
    _add_slow_chain(c, admin_headers)
    t0 = time.perf_counter()
    r = chat(c, admin_headers, model="slow-chain", deadline_s=100, cache=False)
    assert r.status_code == 504 and time.perf_counter() - t0 < 2.0


def test_deadline_does_not_affect_fast_requests(client, admin_headers):
    r = chat(client, admin_headers, model="resilient", deadline_s=5)
    assert r.status_code == 200 and r.json()["llmops"]["fallback_used"] is True


def test_streaming_respects_deadline(client, admin_headers):
    _add_slow_chain(client, admin_headers)
    t0 = time.perf_counter()
    r = chat(client, admin_headers, model="slow-chain", deadline_s=0.6, stream=True, cache=False)
    assert r.status_code == 504
    assert r.json()["error"]["code"] == "request_deadline_exceeded"
    assert time.perf_counter() - t0 < 2.0
