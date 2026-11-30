"""Guided end-to-end demo against a running gateway. Prints what each step proves.

Usage (gateway running):  python scripts/demo.py
"""
import json
import os
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.benchmark import read_admin_key  # noqa: E402

BASE = os.environ.get("LLMOPS_BASE_URL", "http://127.0.0.1:8100")


def step(title: str) -> None:
    print(f"\n=== {title} ===")


def show(r: httpx.Response) -> dict:
    d = r.json()
    if r.status_code == 200 and "choices" in d:
        m = d["llmops"]
        print(f"HTTP 200 | model={m['model_id']} provider={m['provider']} cache_hit={m['cache_hit']} "
              f"fallback={m['fallback_used']} attempts={m['attempts']} latency={m['latency_ms']} ms")
        print(f"route: {m['route_reason']}")
        print(f"answer: {d['choices'][0]['message']['content'][:300]}")
    else:
        print(f"HTTP {r.status_code} | {d}")
    return d


def main() -> None:
    key = read_admin_key()
    if not key:
        sys.exit("No admin key: set LLMOPS_ADMIN_API_KEY in .env")
    admin = {"Authorization": f"Bearer {key}"}
    c = httpx.Client(base_url=BASE, timeout=600)

    step("1. Health and readiness")
    print(c.get("/health").json())
    print(c.get("/ready").json())

    step("2. Create a client API key (stored hashed; shown once)")
    k = c.post("/admin/api-keys", json={"owner": "demo-app", "scopes": ["inference"]}, headers=admin).json()
    user = {"Authorization": f"Bearer {k['api_key']}"}
    print(f"created {k['id']} for {k['owner']}")

    step("3. Auth is enforced")
    print("no key ->", c.get("/v1/models").status_code, "| client key on admin ->",
          c.get("/admin/stats", headers=user).status_code)

    step("4. Available aliases")
    print([m["id"] for m in c.get("/v1/models", headers=user).json()["data"]])

    step("5. Real inference through alias 'fast' (first call may take ~40 s to load the model)")
    prompt = {"model": "fast", "messages": [{"role": "user", "content": "Explain DNS in two sentences."}],
              "temperature": 0, "max_tokens": 120}
    d = show(c.post("/v1/chat/completions", json=prompt, headers=user))

    step("6. Same request again -> served from cache")
    show(c.post("/v1/chat/completions", json=prompt, headers=user))

    step("6b. Streaming: tokens printed as they arrive (Server-Sent Events)")
    t0 = time.perf_counter()
    first = None
    with c.stream("POST", "/v1/chat/completions", headers=user, json={
            "model": "fast", "stream": True, "cache": False, "max_tokens": 80,
            "messages": [{"role": "user", "content": "Give three tips for writing clean code."}]}) as r:
        for line in r.iter_lines():
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            event = json.loads(line[6:])
            for ch in event.get("choices", []):
                piece = ch["delta"].get("content")
                if piece:
                    first = first or time.perf_counter() - t0
                    print(piece, end="", flush=True)
            if event.get("llmops"):
                m = event["llmops"]
                print(f"\n-> first token after {first * 1000:.0f} ms, full answer after {m['latency_ms']:.0f} ms "
                      f"(server-side ttft {m['ttft_ms']} ms)")
            if "error" in event:
                print("\nstream error:", event["error"])

    step("7. Failover: primary backend is down, platform uses the configured fallback")
    show(c.post("/v1/chat/completions", headers=user, json={
        "model": "failover-demo", "messages": [{"role": "user", "content": "are you there?"}]}))

    step("8. Fallback disabled by the request -> controlled error, gateway stays up")
    show(c.post("/v1/chat/completions", headers=user, json={
        "model": "failover-demo", "allow_fallback": False, "messages": [{"role": "user", "content": "x"}]}))
    print("gateway health after failure:", c.get("/health").json())

    step("9. Validation errors are actionable")
    show(c.post("/v1/chat/completions", headers=user, json={"model": "nope", "messages": [
        {"role": "user", "content": "x"}]}))

    step("10. Request metadata is traceable")
    rid = d.get("id")
    if rid:
        print(c.get(f"/v1/requests/{rid}", headers=user).json())

    step("11. Operational stats (also at /dashboard)")
    s = c.get("/admin/stats", headers=admin).json()
    print({k: s[k] for k in ("total_requests", "error_rate", "cache_hit_ratio", "fallbacks")})
    for m in s["models"]:
        print(f"  {m['model_id']:<28} n={m['requests']:<4} p50={m['p50_ms']} ms p95={m['p95_ms']} ms "
              f"errors={m['error_rate']}")

    print(f"\nOpen {BASE}/dashboard (paste your admin key) and {BASE}/docs for the interactive API.")


if __name__ == "__main__":
    t = time.time()
    main()
    print(f"\nDemo finished in {time.time() - t:.1f}s")
