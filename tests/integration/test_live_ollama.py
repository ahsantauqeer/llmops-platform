"""Live tests against a RUNNING gateway (default http://127.0.0.1:8100) backed by real Ollama.

Run:  $env:LLMOPS_LIVE="1"; pytest tests/integration/test_live_ollama.py -v
Requires LLMOPS_ADMIN_API_KEY in the environment or .env.
"""
import os
from pathlib import Path

import httpx
import pytest

BASE = os.environ.get("LLMOPS_BASE_URL", "http://127.0.0.1:8100")


def admin_key() -> str:
    key = os.environ.get("LLMOPS_ADMIN_API_KEY")
    env = Path(__file__).resolve().parents[2] / ".env"
    if not key and env.exists():
        for line in env.read_text().splitlines():
            if line.startswith("LLMOPS_ADMIN_API_KEY="):
                key = line.split("=", 1)[1].strip()
    return key or ""


@pytest.fixture
def h(live_enabled):
    return {"Authorization": f"Bearer {admin_key()}"}


def test_live_fast_alias_answers(h):
    r = httpx.post(f"{BASE}/v1/chat/completions", headers=h, timeout=300, json={
        "model": "fast", "messages": [{"role": "user", "content": "What is the capital of France? One word."}],
        "temperature": 0, "max_tokens": 20, "cache": False})
    assert r.status_code == 200, r.text
    d = r.json()
    assert "paris" in d["choices"][0]["message"]["content"].lower()
    assert d["llmops"]["provider"] == "ollama-local"


def test_live_openai_compatible_adapter(h):
    r = httpx.post(f"{BASE}/v1/chat/completions", headers=h, timeout=300, json={
        "model": "general", "messages": [{"role": "user", "content": "Reply with the number 4 only."}],
        "temperature": 0, "max_tokens": 10, "cache": False})
    assert r.status_code == 200, r.text
    assert r.json()["llmops"]["provider"] in {"ollama-openai", "ollama-local"}
