"""Test fixtures: an app wired to a temp SQLite DB, mock providers and a fake Ollama.

No real model, Docker, Redis or network is needed for the default test run.
Set LLMOPS_LIVE=1 to also run tests/integration/test_live_ollama.py.
"""
import json
import os
import sys
from pathlib import Path

import httpx
import pytest
import yaml
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.core.config import Settings  # noqa: E402
from app.main import create_app  # noqa: E402

ADMIN_KEY = "test-admin-key-0123456789"


def fake_ollama_handler(request: httpx.Request) -> httpx.Response:
    """Pretend to be Ollama at http://fake-ollama."""
    if request.url.path == "/api/version":
        return httpx.Response(200, json={"version": "test"})
    if request.url.path == "/api/chat":
        body = json.loads(request.content)
        last = body["messages"][-1]["content"]
        if last == "MALFORMED":
            return httpx.Response(200, json={"unexpected": True})
        if last == "SERVER_ERROR":
            return httpx.Response(500, text="boom")
        if body.get("stream"):
            # Real Ollama format: one JSON object per line, final line has done=true + counts.
            words = f"ollama says: {last}".split(" ")
            lines = [json.dumps({"message": {"role": "assistant", "content": (w if i == 0 else " " + w)},
                                 "done": False}) for i, w in enumerate(words)]
            if last == "STREAM_BREAK":
                lines.append("this is not json")
            else:
                lines.append(json.dumps({"message": {"role": "assistant", "content": ""}, "done": True,
                                         "done_reason": "stop", "prompt_eval_count": 7,
                                         "eval_count": len(words), "eval_duration": 500_000_000}))
            return httpx.Response(200, content=("\n".join(lines) + "\n").encode(),
                                  headers={"Content-Type": "application/x-ndjson"})
        return httpx.Response(200, json={
            "model": body["model"], "message": {"role": "assistant", "content": f"ollama says: {last}"},
            "done": True, "done_reason": "stop", "prompt_eval_count": 7, "eval_count": 4,
            "eval_duration": 400_000_000,
        })
    return httpx.Response(404)


SEED = {
    "providers": [
        {"id": "fake-ollama", "name": "Fake Ollama", "type": "ollama", "base_url": "http://fake-ollama",
         "max_concurrency": 2},
        {"id": "mock", "name": "Mock", "type": "mock", "max_concurrency": 8},
        {"id": "mock-broken", "name": "Mock broken", "type": "mock", "max_concurrency": 8},
        {"id": "mock-flaky", "name": "Mock flaky", "type": "mock", "max_concurrency": 8},
    ],
    "models": [
        {"id": "ollama-fast", "alias": "fast", "provider_id": "fake-ollama", "provider_model": "tiny",
         "priority": 10, "timeout_s": 5, "max_retries": 0, "context_limit": 4096, "options": {"think": False}},
        {"id": "echo", "alias": "echo", "provider_id": "mock", "provider_model": "echo", "priority": 1,
         "timeout_s": 5, "max_retries": 0},
        {"id": "broken-primary", "alias": "resilient", "provider_id": "mock-broken", "provider_model": "x",
         "priority": 10, "timeout_s": 5, "max_retries": 1, "options": {"fail": "connection"}},
        {"id": "resilient-backup", "alias": "resilient", "provider_id": "mock", "provider_model": "echo",
         "priority": 1, "timeout_s": 5, "max_retries": 0},
        {"id": "slow", "alias": "slow", "provider_id": "mock", "provider_model": "echo", "priority": 1,
         "timeout_s": 0.3, "max_retries": 0, "options": {"delay_s": 5}},
        {"id": "small-ctx", "alias": "tiny-context", "provider_id": "mock", "provider_model": "echo",
         "priority": 1, "timeout_s": 5, "context_limit": 50},
        {"id": "mid-fail", "alias": "mid-fail", "provider_id": "mock-flaky", "provider_model": "echo",
         "priority": 1, "timeout_s": 5, "max_retries": 0, "options": {"fail_after_tokens": 1}},
        {"id": "disabled-one", "alias": "off", "provider_id": "mock", "provider_model": "echo",
         "enabled": False},
    ],
}


@pytest.fixture
def make_client(tmp_path, monkeypatch):
    clients = []

    def _make(**overrides):
        seed_path = tmp_path / "models.yaml"
        seed_path.write_text(yaml.safe_dump(SEED))
        db_path = tmp_path / f"test{len(clients)}.db"
        settings = Settings(
            _env_file=None,
            database_url=f"sqlite+aiosqlite:///{db_path.as_posix()}",
            models_config_path=str(seed_path),
            admin_api_key=ADMIN_KEY,
            default_model_alias="fast",
            rate_limit_per_minute=overrides.pop("rate_limit_per_minute", 1000),
            **overrides,
        )
        http = httpx.AsyncClient(transport=httpx.MockTransport(fake_ollama_handler))
        app = create_app(settings, http_client=http, run_health_loop=False)
        client = TestClient(app)
        client.__enter__()
        clients.append(client)
        return client

    yield _make
    for c in clients:
        c.__exit__(None, None, None)


@pytest.fixture
def client(make_client):
    return make_client()


@pytest.fixture
def admin_headers():
    return {"Authorization": f"Bearer {ADMIN_KEY}"}


def chat(client, headers, content="hello", **extra):
    body = {"messages": [{"role": "user", "content": content}], **extra}
    return client.post("/v1/chat/completions", json=body, headers=headers)


@pytest.fixture
def live_enabled():
    if os.environ.get("LLMOPS_LIVE") != "1":
        pytest.skip("set LLMOPS_LIVE=1 to run live tests against a running gateway + Ollama")
