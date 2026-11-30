"""Reproducible benchmark against a running gateway (see README "Benchmarking").

Follows the protocol in the design doc: fixed prompt set, environment capture,
warm-up, repeated trials, median/percentile latency, cache on vs off.

Examples (PowerShell, venv active, gateway running):
  python scripts/benchmark.py --models echo fast --runs 3
  python scripts/benchmark.py --models fast --runs 3 --cache off
  python scripts/benchmark.py --models fast --runs 3 --cache on
  python scripts/benchmark.py --models echo --runs 50 --concurrency 8   # gateway overhead/load
  python scripts/benchmark.py --models fast --runs 3 --stream            # + time to first token
"""
import argparse
import asyncio
import ctypes
import json
import math
import os
import platform
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]

PROMPTS = {
    "short_factual": "What is the capital of Japan? Answer in one sentence.",
    "summarisation": (
        "Summarise in two sentences: The Domain Name System (DNS) translates human-readable domain names "
        "into IP addresses. When you type a web address, a resolver queries root servers, then top-level "
        "domain servers, then authoritative name servers to find the address. Results are cached at "
        "several layers to reduce latency and load. DNS security extensions add signatures to responses."
    ),
    "code_explanation": (
        "Explain briefly what this Python code does:\n"
        "def f(xs):\n    seen = set()\n    return [x for x in xs if not (x in seen or seen.add(x))]"
    ),
    "longer_analysis": (
        "Compare running an LLM locally on a laptop CPU versus calling a hosted API, considering latency, "
        "cost, privacy and reliability. Use at most five bullet points."
    ),
}


def read_admin_key() -> str:
    key = os.environ.get("LLMOPS_ADMIN_API_KEY", "")
    env = ROOT / ".env"
    if not key and env.exists():
        for line in env.read_text().splitlines():
            if line.startswith("LLMOPS_ADMIN_API_KEY="):
                key = line.split("=", 1)[1].strip()
    return key


def total_ram_gb() -> float | None:
    try:
        if sys.platform == "win32":
            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("sullAvailExtendedVirtual", ctypes.c_ulonglong)]
            m = MEMORYSTATUSEX()
            m.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
            return round(m.ullTotalPhys / 1024**3, 1)
        return round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1024**3, 1)
    except Exception:
        return None


def percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    s = sorted(values)
    return s[max(0, math.ceil(p / 100 * len(s)) - 1)]


async def environment(client: httpx.AsyncClient, base: str, headers: dict, aliases: list[str]) -> dict:
    env = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "os": platform.platform(),
        "cpu": platform.processor() or platform.machine(),
        "cpu_count": os.cpu_count(),
        "ram_gb": total_ram_gb(),
        "python": platform.python_version(),
        "models": {},
    }
    try:
        models = (await client.get(f"{base}/admin/models", headers=headers)).json()
        providers = {p["id"]: p for p in (await client.get(f"{base}/admin/providers", headers=headers)).json()}
    except Exception:
        return env
    for alias in aliases:
        cands = [m for m in models if m["alias"] == alias and m["enabled"]]
        if not cands:
            continue
        m = cands[0]
        prov = providers.get(m["provider_id"], {})
        info = {"model_id": m["id"], "provider": m["provider_id"], "provider_type": prov.get("type"),
                "provider_model": m["provider_model"], "options": m["options"]}
        if prov.get("type") == "ollama":
            try:
                show = (await client.post(f"{prov['base_url']}/api/show", json={"model": m["provider_model"]},
                                          timeout=10)).json()
                d = show.get("details", {})
                info.update(quantization=d.get("quantization_level"), parameter_size=d.get("parameter_size"),
                            family=d.get("family"))
                ver = (await client.get(f"{prov['base_url']}/api/version", timeout=5)).json()
                info["ollama_version"] = ver.get("version")
            except Exception:
                pass
        env["models"][alias] = info
    return env


async def one_stream_call(client, base, headers, body) -> dict:
    """Streaming request; TTFT measured client-side at the first content delta."""
    body = {**body, "stream": True}
    start = time.perf_counter()
    ttft = None
    try:
        async with client.stream("POST", f"{base}/v1/chat/completions", json=body, headers=headers) as r:
            if r.status_code != 200:
                err = json.loads(await r.aread()).get("error", {}).get("code", r.status_code)
                return {"ok": False, "latency_s": time.perf_counter() - start, "error": err}
            usage, meta, error = {}, {}, None
            async for line in r.aiter_lines():
                if not line.startswith("data: ") or line == "data: [DONE]":
                    continue
                event = json.loads(line[6:])
                if "error" in event:
                    error = event["error"]["code"]
                for c in event.get("choices", []):
                    if c["delta"].get("content") and ttft is None:
                        ttft = time.perf_counter() - start
                if event.get("llmops"):
                    usage, meta = event["usage"], event["llmops"]
        elapsed = time.perf_counter() - start
        if error:
            return {"ok": False, "latency_s": elapsed, "error": error}
        return {"ok": True, "latency_s": elapsed, "ttft_s": ttft, "completion_tokens": usage.get("completion_tokens"),
                "cache_hit": meta.get("cache_hit"), "model_id": meta.get("model_id")}
    except httpx.HTTPError as exc:
        return {"ok": False, "latency_s": time.perf_counter() - start, "error": type(exc).__name__}


async def one_call(client, base, headers, alias, prompt, max_tokens, cache_on, stream=False) -> dict:
    body = {"model": alias, "messages": [{"role": "user", "content": prompt}], "temperature": 0,
            "max_tokens": max_tokens, "cache": cache_on}
    if stream:
        return await one_stream_call(client, base, headers, body)
    start = time.perf_counter()
    try:
        r = await client.post(f"{base}/v1/chat/completions", json=body, headers=headers)
        elapsed = time.perf_counter() - start
        if r.status_code != 200:
            return {"ok": False, "latency_s": elapsed, "error": r.json().get("error", {}).get("code", r.status_code)}
        d = r.json()
        return {"ok": True, "latency_s": elapsed, "completion_tokens": d["usage"]["completion_tokens"],
                "cache_hit": d["llmops"]["cache_hit"], "model_id": d["llmops"]["model_id"]}
    except httpx.HTTPError as exc:
        return {"ok": False, "latency_s": time.perf_counter() - start, "error": type(exc).__name__}


async def bench_alias(client, base, headers, alias, args) -> dict:
    cache_on = args.cache == "on"
    print(f"\n[{alias}] warm-up ({args.warmup} call(s))...", flush=True)
    for _ in range(args.warmup):
        await one_call(client, base, headers, alias, "Say OK.", 5, False)

    jobs = [(cat, prompt) for cat, prompt in PROMPTS.items() for _ in range(args.runs)]
    sem = asyncio.Semaphore(args.concurrency)
    results: list[dict] = []

    async def run(cat, prompt):
        async with sem:
            res = await one_call(client, base, headers, alias, prompt, args.max_tokens, cache_on, args.stream)
            res["category"] = cat
            results.append(res)
            mark = "ok " if res["ok"] else "ERR"
            ttft = f"  ttft {res['ttft_s']*1000:8.1f} ms" if res.get("ttft_s") is not None else ""
            print(f"  {mark} {cat:<17} {res['latency_s']*1000:9.1f} ms{ttft}"
                  + (" (cache)" if res.get("cache_hit") else ""), flush=True)

    wall = time.perf_counter()
    await asyncio.gather(*(run(c, p) for c, p in jobs))
    wall = time.perf_counter() - wall

    ok = [r for r in results if r["ok"]]
    lat = [r["latency_s"] * 1000 for r in ok]
    misses = [r for r in ok if not r.get("cache_hit")]
    tps = [r["completion_tokens"] / r["latency_s"] for r in misses
           if r.get("completion_tokens") and r["latency_s"] > 0]
    ttfts = [r["ttft_s"] * 1000 for r in misses if r.get("ttft_s") is not None]
    per_cat = {}
    for cat in PROMPTS:
        cl = [r["latency_s"] * 1000 for r in ok if r["category"] == cat]
        per_cat[cat] = {"n": len(cl), "median_ms": round(statistics.median(cl), 1) if cl else None}
    return {
        "alias": alias,
        "requests": len(results),
        "errors": len(results) - len(ok),
        "error_codes": sorted({str(r["error"]) for r in results if not r["ok"]}),
        "cache_hits": sum(1 for r in ok if r.get("cache_hit")),
        "p50_ms": round(percentile(lat, 50), 1) if lat else None,
        "p95_ms": round(percentile(lat, 95), 1) if lat else None,
        "p99_ms": round(percentile(lat, 99), 1) if lat else None,
        "mean_ms": round(statistics.mean(lat), 1) if lat else None,
        "e2e_tokens_per_s_median": round(statistics.median(tps), 2) if tps else None,
        "ttft_p50_ms": round(percentile(ttfts, 50), 1) if ttfts else None,
        "ttft_p95_ms": round(percentile(ttfts, 95), 1) if ttfts else None,
        "throughput_rps": round(len(results) / wall, 3) if wall else None,
        "per_category": per_cat,
    }


def to_markdown(env: dict, args, rows: list[dict]) -> str:
    lines = [
        f"# Benchmark {env['timestamp']}",
        "",
        "## Conditions",
        f"- OS: {env['os']}",
        f"- CPU: {env['cpu']} ({env['cpu_count']} logical cores), RAM: {env['ram_gb']} GB",
        f"- Runs per prompt: {args.runs}, prompts: {len(PROMPTS)}, warm-up: {args.warmup}, "
        f"concurrency: {args.concurrency}, max_tokens: {args.max_tokens}, temperature: 0, cache: {args.cache}, "
        f"streaming: {'on' if args.stream else 'off'}",
    ]
    for alias, info in env["models"].items():
        lines.append(f"- `{alias}` -> {info.get('model_id')} on {info.get('provider')} "
                     f"({info.get('provider_model')}, quant={info.get('quantization', 'n/a')}, "
                     f"params={info.get('parameter_size', 'n/a')}, options={info.get('options')})")
    lines += [
        "",
        "## Results (end-to-end latency, successful requests)",
        "",
        "| alias | requests | errors | cache hits | p50 ms | p95 ms | p99 ms | TTFT p50 ms | TTFT p95 ms "
        "| e2e tok/s (median) | req/s |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(f"| {r['alias']} | {r['requests']} | {r['errors']} | {r['cache_hits']} | {r['p50_ms']} | "
                     f"{r['p95_ms']} | {r['p99_ms']} | {r['ttft_p50_ms'] or 'n/a'} | {r['ttft_p95_ms'] or 'n/a'} | "
                     f"{r['e2e_tokens_per_s_median']} | {r['throughput_rps']} |")
    lines += ["", "Per-category median latency (ms):", ""]
    for r in rows:
        cats = ", ".join(f"{k}={v['median_ms']}" for k, v in r["per_category"].items())
        lines.append(f"- {r['alias']}: {cats}")
    lines += ["", "Note: output quality is not measured here; assess it separately (see README)."]
    return "\n".join(lines) + "\n"


async def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-url", default=os.environ.get("LLMOPS_BASE_URL", "http://127.0.0.1:8100"))
    ap.add_argument("--models", nargs="+", default=["echo", "fast"])
    ap.add_argument("--runs", type=int, default=3, help="repetitions per prompt")
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--cache", choices=["on", "off"], default="off")
    ap.add_argument("--stream", action="store_true", help="stream responses and measure time to first token")
    ap.add_argument("--timeout", type=float, default=600)
    args = ap.parse_args()

    headers = {"Authorization": f"Bearer {read_admin_key()}"}
    async with httpx.AsyncClient(timeout=args.timeout) as client:
        if (await client.get(f"{args.base_url}/health")).status_code != 200:
            sys.exit(f"Gateway not reachable at {args.base_url}")
        env = await environment(client, args.base_url, headers, args.models)
        rows = [await bench_alias(client, args.base_url, headers, a, args) for a in args.models]

    out_dir = ROOT / "benchmarks" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    (out_dir / f"{stamp}.json").write_text(json.dumps({"environment": env, "args": vars(args), "results": rows},
                                                      indent=2))
    md = to_markdown(env, args, rows)
    (out_dir / f"{stamp}.md").write_text(md)
    print("\n" + md)
    print(f"Saved: benchmarks/results/{stamp}.md and .json")


if __name__ == "__main__":
    asyncio.run(main())
