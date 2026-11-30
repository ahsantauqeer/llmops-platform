"""End-to-end API tests through FastAPI with a fake Ollama and mock providers."""
from tests.conftest import chat


# ---------- health / readiness ----------

def test_health_and_ready(client):
    assert client.get("/health").json() == {"status": "ok"}
    r = client.get("/ready")
    assert r.status_code == 200 and r.json()["database"] == "ok"


def test_metrics_endpoint_exposes_platform_metrics(client, admin_headers):
    chat(client, admin_headers, model="echo")
    text = client.get("/metrics").text
    for name in ["llmops_requests_total", "llmops_request_duration_seconds", "llmops_in_flight_requests",
                 "llmops_cache_requests_total", "llmops_tokens_total"]:
        assert name in text


# ---------- security ----------

def test_missing_and_invalid_keys_rejected(client):
    assert client.get("/v1/models").status_code == 401
    assert client.get("/v1/models", headers={"Authorization": "Bearer wrong"}).status_code == 401
    assert chat(client, {}).status_code == 401


def test_inference_key_cannot_use_admin(client, admin_headers):
    r = client.post("/admin/api-keys", json={"owner": "app1", "scopes": ["inference"]}, headers=admin_headers)
    assert r.status_code == 201
    raw = r.json()["api_key"]
    user = {"Authorization": f"Bearer {raw}"}
    assert chat(client, user, model="echo").status_code == 200
    assert client.get("/admin/providers", headers=user).status_code == 403
    assert client.get("/admin/stats", headers=user).status_code == 403


def test_disabled_key_rejected(client, admin_headers):
    r = client.post("/admin/api-keys", json={"owner": "app2"}, headers=admin_headers).json()
    client.patch(f"/admin/api-keys/{r['id']}?enabled=false", headers=admin_headers)
    assert chat(client, {"Authorization": f"Bearer {r['api_key']}"}, model="echo").status_code == 401


def test_keys_stored_hashed(client, admin_headers):
    r = client.post("/admin/api-keys", json={"owner": "app3"}, headers=admin_headers).json()
    listing = client.get("/admin/api-keys", headers=admin_headers).text
    assert r["api_key"] not in listing


# ---------- request path ----------

def test_chat_via_default_alias_normalised_response(client, admin_headers):
    r = chat(client, admin_headers, content="ping")
    assert r.status_code == 200
    d = r.json()
    assert d["choices"][0]["message"]["content"] == "ollama says: ping"
    assert d["model"] == "fast"
    assert d["usage"] == {"prompt_tokens": 7, "completion_tokens": 4, "total_tokens": 11, "available": True}
    meta = d["llmops"]
    assert meta["provider"] == "fake-ollama" and meta["model_id"] == "ollama-fast"
    assert meta["requested_alias"] is None and "(default)" in meta["route_reason"]
    assert r.headers["X-Request-ID"] == meta["request_id"]


def test_request_is_recorded_and_retrievable(client, admin_headers):
    rid = chat(client, admin_headers, model="echo").json()["id"]
    rec = client.get(f"/v1/requests/{rid}", headers=admin_headers).json()
    assert rec["status"] == "success" and rec["model_id"] == "echo" and rec["latency_ms"] >= 0
    assert "content" not in rec  # prompts/responses are not stored


def test_other_tenant_cannot_read_request(client, admin_headers):
    rid = chat(client, admin_headers, model="echo").json()["id"]
    other = client.post("/admin/api-keys", json={"owner": "x"}, headers=admin_headers).json()["api_key"]
    assert client.get(f"/v1/requests/{rid}", headers={"Authorization": f"Bearer {other}"}).status_code == 404


def test_client_request_id_propagated(client, admin_headers):
    r = client.post("/v1/chat/completions", json={"model": "echo", "messages": [{"role": "user", "content": "x"}]},
                    headers={**admin_headers, "X-Request-ID": "my-trace-123"})
    assert r.json()["id"] == "my-trace-123" and r.headers["X-Request-ID"] == "my-trace-123"


def test_models_listing_hides_disabled(client, admin_headers):
    ids = [m["id"] for m in client.get("/v1/models", headers=admin_headers).json()["data"]]
    assert "fast" in ids and "echo" in ids and "off" not in ids


# ---------- validation ----------

def test_invalid_requests_return_actionable_4xx(client, admin_headers):
    h = admin_headers
    assert client.post("/v1/chat/completions", json={"messages": []}, headers=h).status_code == 422
    r = client.post("/v1/chat/completions", json={"messages": [{"role": "robot", "content": "x"}]}, headers=h)
    assert r.status_code == 422 and r.json()["error"]["code"] == "invalid_request"
    assert chat(client, h, temperature=5).status_code == 422
    assert chat(client, h, unknown_field=1).status_code == 422
    r = chat(client, h, model="does-not-exist")
    assert r.status_code == 404 and "available" in r.json()["error"]["details"]
    assert chat(client, h, model="off").status_code == 503


def test_context_limit_enforced(client, admin_headers):
    r = chat(client, admin_headers, content="word " * 200, model="tiny-context")
    assert r.status_code == 400 and r.json()["error"]["code"] == "context_length_exceeded"


def test_oversized_body_rejected(make_client, admin_headers):
    c = make_client(max_body_bytes=1000)
    assert chat(c, admin_headers, content="x" * 5000).status_code == 413


# ---------- failure handling ----------

def test_fallback_when_primary_fails(client, admin_headers):
    r = chat(client, admin_headers, model="resilient")
    assert r.status_code == 200
    meta = r.json()["llmops"]
    assert meta["model_id"] == "resilient-backup" and meta["fallback_used"] is True
    assert meta["attempts"] == 3  # primary tried twice (1 retry), then backup


def test_unhealthy_primary_is_skipped_next_time(client, admin_headers):
    chat(client, admin_headers, model="resilient")  # marks mock-broken unhealthy
    meta = chat(client, admin_headers, model="resilient").json()["llmops"]
    assert meta["attempts"] == 1 and meta["fallback_used"] is True
    assert "unhealthy" in meta["route_reason"]


def test_no_fallback_returns_controlled_error(client, admin_headers):
    r = chat(client, admin_headers, model="resilient", allow_fallback=False)
    assert r.status_code == 503
    err = r.json()["error"]
    assert err["code"] == "provider_unavailable" and err["details"]["attempts"] == 2
    # gateway still alive and the failure was recorded
    assert client.get("/health").status_code == 200
    rec = client.get(f"/v1/requests/{err['request_id']}", headers=admin_headers).json()
    assert rec["status"] == "error" and rec["error_code"] == "provider_unavailable"


def test_timeout_returns_504(client, admin_headers):
    r = chat(client, admin_headers, model="slow")
    assert r.status_code == 504 and r.json()["error"]["code"] == "provider_timeout"


def test_malformed_and_5xx_provider_responses(client, admin_headers):
    r = chat(client, admin_headers, content="MALFORMED")
    assert r.status_code == 502 and r.json()["error"]["code"] == "provider_malformed_response"
    r = chat(client, admin_headers, content="SERVER_ERROR")
    assert r.status_code == 502 and r.json()["error"]["code"] == "provider_error"


# ---------- caching ----------

def test_cache_hit_on_repeat_deterministic_request(client, admin_headers):
    a = chat(client, admin_headers, content="cache me", temperature=0).json()
    b = chat(client, admin_headers, content="cache me", temperature=0).json()
    assert a["llmops"]["cache_hit"] is False and b["llmops"]["cache_hit"] is True
    assert a["choices"] == b["choices"] and b["llmops"]["attempts"] == 0


def test_no_cache_for_high_temperature_or_opt_out(client, admin_headers):
    for kwargs in ({"temperature": 1.0}, {"temperature": 0, "cache": False}):
        chat(client, admin_headers, content="nc", **kwargs)
        assert chat(client, admin_headers, content="nc", **kwargs).json()["llmops"]["cache_hit"] is False


def test_cache_not_shared_across_tenants(client, admin_headers):
    other = client.post("/admin/api-keys", json={"owner": "t2"}, headers=admin_headers).json()["api_key"]
    chat(client, admin_headers, content="tenant", temperature=0)
    r = chat(client, {"Authorization": f"Bearer {other}"}, content="tenant", temperature=0)
    assert r.json()["llmops"]["cache_hit"] is False


def test_fallback_answers_not_cached(client, admin_headers):
    chat(client, admin_headers, model="resilient", temperature=0)
    r = chat(client, admin_headers, model="resilient", temperature=0)
    assert r.json()["llmops"]["cache_hit"] is False


def test_cache_disabled_setting(make_client, admin_headers):
    c = make_client(cache_enabled=False)
    chat(c, admin_headers, content="x", temperature=0)
    assert chat(c, admin_headers, content="x", temperature=0).json()["llmops"]["cache_hit"] is False


# ---------- rate limiting ----------

def test_rate_limit(make_client, admin_headers):
    c = make_client(rate_limit_per_minute=2)
    assert chat(c, admin_headers, model="echo").status_code == 200
    assert chat(c, admin_headers, model="echo").status_code == 200
    r = chat(c, admin_headers, model="echo")
    assert r.status_code == 429 and "Retry-After" in r.headers


# ---------- admin / registry ----------

def test_disable_model_takes_effect_immediately(client, admin_headers):
    assert chat(client, admin_headers, model="echo").status_code == 200
    r = client.patch("/admin/models/echo", json={"enabled": False}, headers=admin_headers)
    assert r.status_code == 200 and r.json()["enabled"] is False
    assert chat(client, admin_headers, model="echo").status_code == 503
    client.patch("/admin/models/echo", json={"enabled": True}, headers=admin_headers)
    assert chat(client, admin_headers, model="echo").status_code == 200


def test_remap_alias_without_client_change(client, admin_headers):
    """Point alias 'fast' at the mock by adding a higher-priority model."""
    r = client.post("/admin/models", json={"id": "fast-mock", "alias": "fast", "provider_id": "mock",
                                           "provider_model": "echo", "priority": 100}, headers=admin_headers)
    assert r.status_code == 201
    meta = chat(client, admin_headers, content="remapped").json()["llmops"]
    assert meta["model_id"] == "fast-mock"


def test_register_provider_and_validation(client, admin_headers):
    r = client.post("/admin/providers", json={"id": "vllm-gpu", "name": "vLLM", "type": "openai_compatible",
                                              "base_url": "http://gpu-host:8000/v1"}, headers=admin_headers)
    assert r.status_code == 200
    ids = [p["id"] for p in client.get("/admin/providers", headers=admin_headers).json()]
    assert "vllm-gpu" in ids
    bad = client.post("/admin/models", json={"id": "x", "alias": "x", "provider_id": "nope",
                                             "provider_model": "m"}, headers=admin_headers)
    assert bad.status_code == 400


def test_stats_endpoint(client, admin_headers):
    chat(client, admin_headers, model="echo", temperature=0)
    chat(client, admin_headers, model="echo", temperature=0)
    chat(client, admin_headers, model="does-not-exist")
    s = client.get("/admin/stats", headers=admin_headers).json()
    assert s["total_requests"] == 3
    assert s["cache_hit_ratio"] > 0 and s["error_rate"] > 0
    assert "fake-ollama" in s["providers"]
    assert client.get("/dashboard").status_code == 200


# ---------- database outage ----------

class _BrokenSessionmaker:
    def __call__(self):
        raise ConnectionError("database down")


def test_request_log_failure_does_not_block_inference(client, admin_headers):
    c = client.app.state.container
    real_db = c.request_log.db

    class BrokenDB:
        sessionmaker = _BrokenSessionmaker()

    c.request_log.db = BrokenDB()
    try:
        r = chat(client, admin_headers, model="echo")
        assert r.status_code == 200  # served even though the record could not be written
        assert c.request_log.write_failures == 1
    finally:
        c.request_log.db = real_db


def test_db_outage_fails_readiness_and_auth_closed(client, admin_headers, monkeypatch):
    c = client.app.state.container

    async def down():
        return False

    monkeypatch.setattr(c.db, "ping", down)
    assert client.get("/ready").status_code == 503
    monkeypatch.setattr(c.db, "sessionmaker", _BrokenSessionmaker())
    r = chat(client, admin_headers, model="echo")
    assert r.status_code == 503 and r.json()["error"]["code"] == "auth_unavailable"
    assert client.get("/health").status_code == 200  # process itself is still alive


def test_provider_config_change_resets_health(client, admin_headers):
    c = client.app.state.container
    c.health.mark_failure("fake-ollama", "connection")
    assert not c.health.is_healthy("fake-ollama")
    # Changing the provider's URL (or key) creates a new adapter -> past failures are forgotten.
    r = client.post("/admin/providers", headers=admin_headers, json={
        "id": "fake-ollama", "name": "Fake Ollama", "type": "ollama", "base_url": "http://fake-ollama:11434",
        "max_concurrency": 2})
    assert r.status_code == 200
    assert c.health.is_healthy("fake-ollama")
    # An unrelated change (e.g. a model patch) does not reset other providers' health.
    c.health.mark_failure("mock-broken", "connection")
    client.patch("/admin/models/echo", json={"priority": 2}, headers=admin_headers)
    assert not c.health.is_healthy("mock-broken")
