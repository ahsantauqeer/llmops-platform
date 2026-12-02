# LLMOps Platform

[![tests](https://github.com/ahsantauqeer/llmops-platform/actions/workflows/tests.yml/badge.svg)](https://github.com/ahsantauqeer/llmops-platform/actions/workflows/tests.yml)

A small gateway that puts several LLM backends behind one API. It handles authentication, alias-based routing, failover, caching, request records and metrics. Clients call one OpenAI-style endpoint and ask for an alias such as `fast`. The platform decides which backend serves the request and records what happened.

> Status: working development build, tested locally on Windows 11 with an 8 GB laptop CPU and Ollama (`qwen2.5:1.5b`, `qwen3.5:4b`), plus Groq (`gpt-oss-120b`).
> It is not a hardened public service (see [Limitations](#limitations)).

📘 **[Technical documentation](docs/TECHNICAL_DOCUMENTATION.md):** architecture, request lifecycle, the 17 design decisions and their trade-offs, problems found during testing, and measured results.

## Screenshots

These are from the built-in operations dashboard (`/dashboard`), showing real traffic from one day of development, benchmarks, load tests and fault injection.

**Overview and provider health**

![Dashboard overview](docs/images/dashboard-overview.jpg)

- 1,490 requests at a 0.5% error rate. All 7 errors were deliberate tests: 5 hit the intentionally dead demo backend, and 2 asked for an unknown alias.
- 8 fallbacks, and 109 streamed requests.
- `dead-backend` is correctly detected as unhealthy by the active health checker.
- The cache hit ratio is low because the benchmarks deliberately bypass the cache to measure real inference. Measured separately, caching cut median latency from 4.8 s to 30 ms.

**Latency, time to first token and tokens by model**

![Latency by model](docs/images/dashboard-latency-by-model.jpg)

- **Gateway overhead** (mock backend): p50 0.1 ms.
- **Groq:** 0.46 s to first token.
- **Local 1.5B:** 0.69 s to first token. Its tail latency comes from deliberate queueing in the load test.
- **Local 4B:** 9–12 s per answer on CPU.
- **The single 771 s request** is a real RAM-exhaustion incident: two timeouts in a row on a model paged to disk. It's documented as the motivation for a request-deadline budget ([details](docs/TECHNICAL_DOCUMENTATION.md#92-latency-and-usage-by-model)).

**Recent requests with routing decisions**

![Recent requests](docs/images/dashboard-recent-requests.jpg)

- Every request shows the model that served it, its time to first token, and whether it was streamed, cached or used a fallback.
- The `route_reason` explains each decision. For example, `primary dead-primary unhealthy -> mock-secondary` shows the failover skipping a dead backend before even trying it.

## Feature status

| Feature (spec milestone) | Status |
|---|---|
| M1: Single-model gateway (FastAPI + Ollama adapter + health) | ✅ complete, tested live |
| M2: Model registry (providers/models in DB, aliases, enable/disable via API) | ✅ complete |
| M3: Deterministic routing, timeouts, bounded retries, fallback | ✅ complete, failure tests |
| M4: Request records (ID, status, latency, tokens, route reason) | ✅ complete |
| M5: Metrics: Prometheus `/metrics`, built-in `/dashboard`, Grafana dashboard | ✅ built-in dashboard and Grafana (via Docker) both verified with live data |
| M6: Caching: exact-match, tenant-scoped, TTL, size cap, hit/miss metrics | ✅ memory and Redis backends verified; Redis outage handled with a circuit breaker |
| PostgreSQL persistence | ✅ verified via Docker (SQLite remains the lightweight default) |
| M7: Auth (hashed keys, scopes), rate limits, integration tests, benchmarks | ✅ complete |
| M8: Second provider type (OpenAI-compatible: vLLM / Groq / OpenRouter …) | ✅ verified against Ollama's `/v1` endpoint **and hosted Groq** (GPT-OSS 120B); hosted → local failover tested live |
| Load test at controlled concurrency | ✅ gateway (1/8/32 clients) and real models (1 vs 4 clients); found and fixed a SQLite bottleneck |
| Answer-quality evaluation (deterministic, 12 items) | ✅ `scripts/quality_eval.py` across all three model tiers |
| Streaming (SSE, OpenAI chunk format) with time-to-first-token metrics | ✅ complete, tested live on both adapters |
| Semantic cache, quotas, Kubernetes | ⏳ future work |

## Changes from the original design document

| Spec said | What was built | Why |
|---|---|---|
| PostgreSQL + Redis + Prometheus + Grafana via Docker Compose from the start | **SQLite + in-memory cache by default**, with PostgreSQL and Redis as one-line config switches. Compose file is optional. | The platform must run with zero infrastructure on an 8 GB machine. The Docker stack was added and verified later as an option. |
| Grafana as the only dashboard | Added a **built-in `/dashboard`** (no Docker needed) that reads the request records. Grafana stays optional. | You can see live metrics immediately. |
| vLLM adapter | **Generic OpenAI-compatible adapter** | vLLM needs an NVIDIA GPU. The same adapter talks to vLLM, Groq, OpenRouter, LM Studio and OpenAI, so it covers vLLM later with no code change. |
| A second provider | Ollama's **OpenAI-compatible `/v1` endpoint** used as provider #2 | Shows two adapter types on one machine without loading a second model. |
| `migrations/` (Alembic) | Tables created from ORM models at startup | Simpler for a single-developer build. Add Alembic before schemas change in a shared deployment. |
| Fault-injection tests | Added a **mock provider** and a deliberately **dead backend** (`failover-demo` alias) | Failover can be demonstrated and tested on demand. |
| — | Per-provider **concurrency limit** (1 for Ollama) | On 8 GB, parallel generations cause swapping. Extra requests queue instead. |
| — | Thinking disabled per model (`think: false` / `reasoning_effort: none`) | `qwen3.5` thinks by default, which multiplies latency on CPU. |
| Port 8000 | **Port 8100** | Another app on this machine already uses 8000. |

## Architecture

```
Client apps ──HTTP──► FastAPI gateway  (auth, validation, request IDs, rate limit, size limits)
                          │
                          ▼
                   Router (alias → ordered candidates: priority, health, context limit, allow_fallback)
                          │
               ┌── cache lookup (exact match, tenant-scoped) ──► hit → respond
               ▼
        Executor (per-provider concurrency slot, timeout, bounded retries, fallback to next candidate)
                          │
          ┌───────────────┼──────────────────┬───────────────┐
          ▼               ▼                  ▼               ▼
     OllamaAdapter  OpenAICompatAdapter  OpenAICompat     MockAdapter
     (/api/chat)    (Ollama /v1, vLLM)   (Groq, hosted)   (tests/demos)

Request metadata ─► SQLite / PostgreSQL     (no prompt/response content stored)
Responses        ─► memory / Redis cache
Metrics          ─► /metrics ─► Prometheus ─► Grafana    and   /dashboard (built-in)
Health checker   ─► probes providers every 30 s; failures mark a provider unhealthy for a cooldown
```

Code layout:

```
app/
  api/          health.py (/health /ready /metrics), v1.py (chat, models, requests), admin.py
  core/         config.py, auth.py, errors.py, logging.py
  routing/      router.py: deterministic routing policy (the logic is documented in the file)
  providers/    base.py, ollama.py, openai_compat.py, mock.py, registry.py
  services/     inference.py (request path), cache.py, health.py, metrics.py, rate_limit.py, request_log.py
  db/           models.py (tables), database.py, seed.py
  schemas/      chat.py (public API schema), admin.py
  static/       dashboard.html
config/models.yaml       seed registry (used on first start only)
scripts/demo.py          guided end-to-end demo
scripts/benchmark.py     benchmark following the spec's protocol
tests/unit, tests/integration
deploy/                  Prometheus + Grafana provisioning
docker-compose.yml       optional Postgres/Redis/Prometheus/Grafana
```

---

## Setup (Windows, step by step)

### Prerequisites

| Requirement | Check | Notes |
|---|---|---|
| Python 3.11+ | `python --version` | Built and tested with 3.14 |
| Ollama | `ollama --version` | https://ollama.com/download |
| A small model | `ollama list` | This project's config uses `qwen3.5:4b` |
| Docker Desktop | optional | Only for Postgres, Redis, Prometheus or Grafana |

### 1. Get the models (one-time, manual)

```powershell
ollama pull qwen2.5:1.5b                     # ~1 GB: primary for alias "fast"
ollama pull qwen3.5:4b                       # ~3.3 GB: "general"/"analysis", and fallback for "fast"
ollama run qwen3.5:4b "hi" --think=false     # first run loads it into RAM (~35 s on this machine)
```

Alias mapping:

| Alias | Primary | Fallback |
|---|---|---|
| `fast` | `qwen2.5:1.5b` (native Ollama API) | `qwen3.5:4b` |
| `general` | `qwen3.5:4b` (OpenAI-compatible API) | `qwen3.5:4b` (native API) |
| `analysis` | Groq (if enabled) | `qwen3.5:4b` |

Both local models fit in 8 GB together (about 4.3 GB), leaving roughly 1 GB free. If memory runs short, Ollama unloads one, and the next request to it pays a ~35–40 s reload.

If you use different models, change `provider_model` in `config/models.yaml` **before the first start**, or use the admin API afterwards (see [Managing models](#managing-models-and-providers)).

### 2. Create the virtual environment (one-time)

```powershell
cd C:\Users\ahsan\Downloads\AIauto\llmops-platform
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
```

### 3. Create your `.env` (one-time, manual)

```powershell
copy .env.example .env
.\.venv\Scripts\python -c "import secrets; print('llmops_' + secrets.token_urlsafe(32))"
```

Open `.env` in an editor and paste the generated value into `LLMOPS_ADMIN_API_KEY=`. This is your **admin key**. Keep it private and never commit `.env`; `.gitignore` already excludes it.

### 4. Start the gateway

Make sure Ollama is running (its tray icon, or `ollama serve`). Then:

```powershell
.\run.bat
```

Expected output: `Uvicorn running on http://127.0.0.1:8100`. Leave this window open, and press **Ctrl+C** to stop.

### 5. Try it

In a **second** PowerShell window:

```powershell
cd C:\Users\ahsan\Downloads\AIauto\llmops-platform
.\.venv\Scripts\python scripts\demo.py
```

The demo walks through health checks, key creation, auth enforcement, real inference, a cache hit, failover, controlled errors, request lookup and stats, and prints what each step proves.

Then open in your browser:

- **http://127.0.0.1:8100/dashboard**: paste your admin key, then click Load.
- **http://127.0.0.1:8100/docs**: auto-generated API reference with all request/response schemas. For calls that need a key, use the PowerShell examples below.
- **http://127.0.0.1:8100/metrics**: raw Prometheus metrics.

### 6. Call the API yourself (PowerShell)

```powershell
$KEY = (Select-String -Path .env -Pattern '^LLMOPS_ADMIN_API_KEY=(.*)').Matches[0].Groups[1].Value
$H = @{ Authorization = "Bearer $KEY" }

# list aliases
Invoke-RestMethod http://127.0.0.1:8100/v1/models -Headers $H | ConvertTo-Json -Depth 5

# chat
$body = @{
  model = "fast"
  messages = @(@{ role = "user"; content = "Explain DNS in two sentences." })
  temperature = 0.2
  max_tokens = 180
} | ConvertTo-Json -Depth 5
$r = Invoke-RestMethod http://127.0.0.1:8100/v1/chat/completions -Method Post -Headers $H -ContentType "application/json" -Body $body
$r.choices[0].message.content
$r.llmops          # which model/provider served it, cache hit, fallback, latency, route reason
```

Or with `curl.exe`:

```powershell
curl.exe -s http://127.0.0.1:8100/v1/chat/completions -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" -d '{\"model\":\"fast\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}'
```

Because the API is OpenAI-shaped, the official `openai` Python SDK also works: `OpenAI(base_url="http://127.0.0.1:8100/v1", api_key=KEY)`.

> Use `127.0.0.1` rather than `localhost` on Windows. `localhost` tries IPv6 first and adds about 200 ms per call.

---

## API

| Method & path | Auth | Purpose |
|---|---|---|
| `GET /health` | none | Liveness |
| `GET /ready` | none | DB and cache status, provider health. 503 if the DB is down |
| `GET /metrics` | none | Prometheus metrics |
| `GET /dashboard` | admin key (in page) | Built-in operations dashboard |
| `GET /v1/models` | inference | Enabled aliases (no endpoints or credentials exposed) |
| `POST /v1/chat/completions` | inference | Chat request using an alias |
| `GET /v1/requests/{id}` | inference | Request metadata (own requests only, unless admin) |
| `GET/POST /admin/providers` | admin | List, or register/update, a provider |
| `GET/POST /admin/models`, `PATCH /admin/models/{id}` | admin | Registry management (takes effect immediately) |
| `POST/GET /admin/api-keys`, `PATCH /admin/api-keys/{id}?enabled=false` | admin | Issue, list and disable client keys |
| `GET /admin/stats?window_minutes=60` | admin | Aggregates: P50/P95/P99 per model, error rate, cache ratio |
| `GET /admin/requests?limit=50` | admin | Recent request records |

### Request extensions (v1.1)

| Field | Meaning |
|---|---|
| `response_format` | OpenAI shape: `{"type": "json_object"}` or `{"type": "json_schema", "json_schema": {"schema": {...}}}`. Forwarded to OpenAI-compatible providers; sent to Ollama as `format`. |
| `reasoning_effort` | `none`, `low`, `medium` or `high`. Overrides the model's option for this request; `none` disables Ollama thinking. |
| `deadline_s` | Total time budget for this request across queueing, retries and fallbacks. Capped by `LLMOPS_REQUEST_DEADLINE_S` (default 300 s). Exceeded: `504 request_deadline_exceeded`. |
| `allow_fallback`, `cache` | As in v1.0. |

**Used by:** ResearchPilot (every model call, with `EVALUATE_MODEL=judge` for the evidence judge) and
rp-judge (teacher labelling through `teacher`, and evaluation of every judge). Register the judge aliases
on an existing database with `python scripts/register_judge.py`.

### Streaming

Send `"stream": true` to receive Server-Sent Events in OpenAI's `chat.completion.chunk` format. The official OpenAI SDKs work with `stream=True`.

- The first event carries `delta.role`. Then come `delta.content` pieces, then a chunk with `finish_reason`.
- The last data chunk has empty `choices`, plus `usage` and `llmops`. Its `llmops` block includes `streamed: true` and `ttft_ms`, the server-side time to first token.
- The stream ends with `data: [DONE]`.

**Failure handling while streaming:**
- **Before the first token**, retries and fallback work exactly as for normal requests. If every candidate fails, you get a normal JSON error with the right HTTP status (503, 504, …) rather than a broken stream.
- **After the first token**, text already sent can't be taken back, so there is no fallback. The stream ends with `data: {"error": {"code": "provider_stream_interrupted", ...}}` and then `[DONE]`.
- **If the client disconnects**, generation is cancelled, the backend slot is freed, and the request is recorded as `cancelled` (499).

Timeouts while streaming:
- `timeout_s` limits the wait for the **first** token.
- It also limits each **gap between tokens**.
- It does not cap total generation time; `max_tokens` bounds that.

Streamed answers are cached the same way as normal ones, and both modes share cache entries.

```powershell
curl.exe -N http://127.0.0.1:8100/v1/chat/completions -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" -d '{\"model\":\"fast\",\"stream\":true,\"messages\":[{\"role\":\"user\",\"content\":\"Name three planets\"}]}'
```

**Request extensions** beyond the OpenAI schema:
- `allow_fallback` (default `true`)
- `cache` (`false` bypasses the cache; `true` forces caching)

**Response:** the OpenAI shape plus an `llmops` block containing `request_id`, `resolved_alias`, `model_id`, `provider`, `cache_hit`, `fallback_used`, `attempts`, `latency_ms`, `route_reason`, `streamed` and `ttft_ms`. When a backend doesn't report token counts, `usage.available` is `false`.

**Errors** always look like `{"error": {"code", "message", "request_id", "details"}}`.

| Situation | HTTP | code |
|---|---|---|
| No/invalid key | 401 | `unauthorized` |
| Key lacks scope | 403 | `forbidden` |
| Bad body | 422 | `invalid_request` (lists each issue) |
| Unknown alias | 404 | `model_not_found` (lists available aliases) |
| Alias has no enabled backend | 503 | `model_unavailable` |
| Too long for every model's context | 400 | `context_length_exceeded` |
| Rate limit | 429 | `rate_limited` (+ `Retry-After`) |
| Backend unreachable | 503 | `provider_unavailable` |
| Backend too slow | 504 | `provider_timeout` |
| Backend 5xx / garbage | 502 | `provider_error` / `provider_malformed_response` |
| DB down during auth | 503 | `auth_unavailable` (fails closed) |

## Routing policy

Defined in `app/routing/router.py`:

1. Use the requested alias, or `LLMOPS_DEFAULT_MODEL_ALIAS` if none is given.
2. Several models can share an alias. The enabled ones, whose provider is also enabled, are ordered by `priority`.
3. Models whose `context_limit` cannot fit the estimated prompt plus `max_tokens` are dropped.
4. With `allow_fallback`, healthy candidates come first and unhealthy ones are tried last.
5. Each candidate gets a bounded timeout and `max_retries`. Only transient errors (connection, 429, 5xx) are retried, with exponential backoff. Timeouts are not retried, so a slow CPU model isn't hit twice. Bad requests are never retried or failed over.
6. A provider that refuses connections or times out is marked unhealthy for 30 s. The background prober also checks every provider every 30 s.
7. Every decision is written to `route_reason` in the response and in the database.

**Caching rules:**
- Exact-match only.
- The cache key covers the resolved model and its options, the messages, every generation parameter, the API key (tenant), and a schema version.
- A request is cached only if `temperature <= 0.3`, a `seed` is set, or `cache: true` is sent.
- Answers produced by a fallback model are never cached under the primary's key.
- If the cache fails, the request is treated as a miss. After a Redis failure, a circuit breaker skips Redis for 10 s, so an outage costs one ~1 s timeout instead of one per request.

## Managing models and providers

`config/models.yaml` is read **only when the database is empty**. After that, use the admin API.

```powershell
# disable a model instantly
Invoke-RestMethod http://127.0.0.1:8100/admin/models/qwen-local-fast -Method Patch -Headers $H -ContentType "application/json" -Body '{"enabled": false}'
# re-enable
Invoke-RestMethod http://127.0.0.1:8100/admin/models/qwen-local-fast -Method Patch -Headers $H -ContentType "application/json" -Body '{"enabled": true}'
# create a client key for an application (shown ONCE: copy it)
Invoke-RestMethod http://127.0.0.1:8100/admin/api-keys -Method Post -Headers $H -ContentType "application/json" -Body '{"owner":"my-app","scopes":["inference"]}'
```

To reset everything to the YAML seed, stop the gateway, delete `data\llmops.db`, and start it again.

### Optional: add a free hosted provider (Groq) (manual)

1. Create a key at https://console.groq.com (API Keys → Create). It starts with `gsk_`.
2. In `.env`, put it on its own line **with no `#` in front**, and **save the file**:
   ```
   GROQ_API_KEY=gsk_your_key_here
   ```
   The gateway reads provider keys from `.env` itself, so you don't need to export them in your shell. The file is git-ignored.
3. List the model names your key can use, and check that `openai/gpt-oss-120b` (the seed default; `llama-3.3-70b-versatile` was retired) is among them:
   ```powershell
   $GK = (Select-String -Path .env -Pattern '^GROQ_API_KEY=(.*)').Matches[0].Groups[1].Value
   (Invoke-RestMethod https://api.groq.com/openai/v1/models -Headers @{Authorization="Bearer $GK"}).data.id
   ```
   If it isn't listed, choose another name from that list and set it:
   ```powershell
   Invoke-RestMethod http://127.0.0.1:8100/admin/models/groq-llama-analysis -Method Patch -Headers $H -ContentType "application/json" -Body '{"provider_model":"<name-from-the-list>"}'
   ```
4. Enable the provider. This also re-reads `.env`, so no restart is needed:
   ```powershell
   Invoke-RestMethod http://127.0.0.1:8100/admin/providers -Method Post -Headers $H -ContentType "application/json" -Body '{"id":"groq","name":"Groq","type":"openai_compatible","base_url":"https://api.groq.com/openai/v1","api_key_env":"GROQ_API_KEY","max_concurrency":4,"enabled":true}'
   ```
5. The `analysis` alias now goes to Groq first and falls back to the local model if Groq fails. To test the fallback, temporarily break the key and watch `fallback_used: true` appear.

Prompts sent to a hosted provider leave your machine. Only do this with data you're comfortable sharing.

A GPU server running **vLLM** is added the same way, with `"type":"openai_compatible"` and `"base_url":"http://<gpu-host>:8000/v1"`.

---

## Testing

```powershell
.\.venv\Scripts\python -m pytest -q
```

99 tests: 97 run by default, plus 2 live tests. GitHub Actions runs the default set on Python 3.12 and 3.13 for every push (`.github/workflows/tests.yml`). The default run needs no model, Docker or network, because it uses a fake Ollama and mock providers. Coverage:

| Area | Tests |
|---|---|
| Unit | Alias resolution, priority, health cooldown, context limits, cache-key construction, cache eligibility, LRU/TTL, adapter payloads, response normalisation, HTTP error classification, rate limiter |
| Integration | Full request path, request records, request-ID propagation, admin registry changes applied live, alias remapping |
| Streaming | SSE chunk format, NDJSON/SSE parsers for both adapters, cache sharing, fallback before first token, plain HTTP errors when nothing streamed, first-token timeout, mid-stream failure event, malformed stream lines, concurrency slots released |
| Failure | Unreachable backend (retry then fallback), unhealthy primary skipped, fallback disabled → 503, timeout → 504, malformed/5xx responses, cache outage, Redis circuit breaker (cache + rate limiter), DB outage (readiness 503; inference continues if only record writes fail; auth fails closed) |
| Security | Missing/invalid/disabled keys, scope separation, hashed key storage, cross-tenant request lookup and cache isolation |

Live tests against the real gateway and Ollama (gateway must be running):

```powershell
$env:LLMOPS_LIVE="1"; .\.venv\Scripts\python -m pytest tests\integration\test_live_ollama.py -v; Remove-Item Env:LLMOPS_LIVE
```

## Benchmarking

```powershell
.\.venv\Scripts\python scripts\benchmark.py --models echo fast --runs 3            # latency, cache off
.\.venv\Scripts\python scripts\benchmark.py --models fast --runs 3 --cache on      # cache on (compare)
.\.venv\Scripts\python scripts\benchmark.py --models echo --runs 50 --concurrency 8 # gateway overhead under load
.\.venv\Scripts\python scripts\benchmark.py --models fast --runs 3 --stream         # + time to first token
```

The script follows the spec's protocol:
- a fixed set of 4 prompt categories;
- warm-up calls before measuring;
- repeated trials;
- P50/P95/P99 latency, end-to-end tokens/s, and time to first token with `--stream` (measured client-side);
- environment capture (OS, CPU, RAM, model, quantisation, Ollama version).

Results are saved to `benchmarks/results/<timestamp>.md` and `.json`.

**Measured on the development machine** (30 Nov 2026, `benchmarks/results/20261130-192027.md`):
- Hardware: Windows 11, Intel CPU with 4 logical cores, 7.7 GB RAM, no GPU.
- Runtime: Ollama 0.40.18, both models Q4_K_M, thinking off.
- Settings: 3 runs × 4 prompt categories (12 requests per alias), warm-up 1, concurrency 1, `max_tokens` 96, temperature 0, streaming on, cache off.

| alias → model | p50 ms | p95 ms | TTFT p50 ms | TTFT p95 ms | e2e tokens/s |
|---|---|---|---|---|---|
| echo → mock (gateway overhead) | 23.5 | 27.7 | 8.4 | 15.1 | n/a |
| fast → qwen2.5:1.5b | 4,805 | 6,988 | **352** | 1,116 | **13.8** |
| general → qwen3.5:4b (OpenAI-compatible adapter) | 14,555 | 30,061 | **785** | 12,224 | 4.8 |

What the numbers show:
- **The small model is about 3x faster** than the 4B (13.8 vs 4.8 tokens/s), and the first word appears after about 0.35 s. That's the reason `fast` routes to it.
- **Streaming hides most of the wait.** With `general`, the first words arrive after 0.8 s (median), while the whole answer takes about 15 s.
- The high `general` p95 values come from model reloads when Ollama swapped the two models in RAM. That's expected on 8 GB.

**Cache on vs off** (`fast`, same 12 requests, `--cache on`): 8 of 12 were cache hits (the first time each prompt was asked was always a miss). Median latency fell from **4,805 ms to 30 ms**, and throughput rose from 0.23 to 0.57 requests/s. Server-side, a cache hit takes under 1 ms; the rest is HTTP overhead on Windows.

These are small samples (12 requests per alias). Re-run with more `--runs` before quoting them. `benchmark.py` measures speed only; quality is measured separately (below).

### Load testing

Load is generated with the same script, at fixed concurrency:

```powershell
# start the gateway with the per-key rate limit off, or it will cap the test at 60 req/min:
$env:LLMOPS_RATE_LIMIT_PER_MINUTE="0"; .\run.bat
.\.venv\Scripts\python scripts\benchmark.py --models echo --runs 50 --concurrency 8 --warmup 3
```

**Gateway capacity** (mock backend, 200 requests per run, load generator on the same 4-core laptop):

| concurrent clients | throughput before → after fix | p50 latency after | p99 latency before → after fix |
|---|---|---|---|
| 1 | 43 → **126 req/s** | 7 ms | 59 → 21 ms |
| 8 | 24 → **99 req/s** | 58 ms | 5,605 → 552 ms |
| 32 | 54 → **120 req/s** | 196 ms | 3,546 → 650 ms |

**Bottleneck found by the load test.** With 8 concurrent clients, throughput fell *below* the single-client rate, and p99 latency hit ~5.6 s, which is SQLite's busy timeout. Every request writes a record, so concurrent requests were waiting on SQLite's write lock. Switching SQLite to **WAL mode** with `synchronous=NORMAL` (`app/db/database.py`) let readers proceed during writes, roughly **tripled throughput** at every level, and cut p99 at 8 clients by about 10x. Throughput now levels off around 100–125 req/s, the limit of one Python worker. For more, run several uvicorn workers with PostgreSQL and Redis.

**Real models under concurrency** (streaming, 12 requests, `max_tokens` 96):

| alias → backend | clients | throughput | TTFT p50 | errors |
|---|---|---|---|---|
| `fast` → local qwen2.5:1.5b (provider concurrency 1) | 1 | 0.24 req/s | 0.37 s | 0 |
| | 4 | 0.26 req/s | 6.7 s | 0 |
| `analysis` → Groq GPT-OSS 120B (provider concurrency 4) | 1 | 1.5 req/s | 0.46 s | 0 |
| | 4 | **4.3 req/s** | 0.43 s | 0 |

The local backend is limited to one generation at a time, so extra clients **queue** (TTFT grows from waiting) instead of overloading the 8 GB machine, and nothing fails. The hosted backend scales almost linearly. This is the trade-off the routing aliases expose.

### Answer-quality evaluation

```powershell
.\.venv\Scripts\python scripts\quality_eval.py --models fast general analysis
```

There are 12 fixed questions across 6 categories: factual, arithmetic, reasoning, code output, instruction following, and extraction. Each has a **deterministic check** (exact value, regex, JSON structure, sentence count) rather than an LLM judge, so scores are reproducible and don't favour any model.
- **Correct** means the right answer.
- **Strict** means right *and* following the format instruction (for example "reply with just the number").

Raw answers are saved in `benchmarks/quality/` for manual review. Each local model was run with the other unloaded (see Limitations). Settings: temperature 0, seed 42.

| alias → model | correct | strict | factual | arithmetic | reasoning | code | instruction | extraction | median latency |
|---|---|---|---|---|---|---|---|---|---|
| `fast` → qwen2.5:1.5b (local) | 8/12 | 7/12 | 3/3 | 1/2 | 1/2 | 0/2 | 1/2 | 1/1 | **0.44 s** |
| `general` → qwen3.5:4b (local) | 10/12 | 10/12 | 3/3 | 1/2 | 2/2 | 1/2 | 2/2 | 1/1 | 2.6 s |
| `analysis` → GPT-OSS 120B (Groq) | **12/12** | **12/12** | 3/3 | 2/2 | 2/2 | 2/2 | 2/2 | 1/1 | **0.42 s** |

What this shows:
- The 1.5B model handles simple facts and extraction well but fails multi-step arithmetic and code tracing. Those requests belong on `general` or `analysis`, which supports the alias design.
- The hosted model was both the most accurate and, over the network, as fast as the small local model.
- 12 items is a sanity check, not a leaderboard: one item is about 8 points. Extend `ITEMS` in the script for stronger conclusions.

---

## Optional: Docker stack (PostgreSQL, Redis, Prometheus, Grafana) (manual)

**Tested on the dev machine** (Docker Desktop 29.9.3, WSL 2 backend, 30 Nov 2026). All four containers together used about 115 MB of RAM.

1. Install **Docker Desktop**: `winget install -e --id Docker.DockerDesktop`. Accept the admin (UAC) prompt, then open Docker Desktop once and accept its terms.
2. On 8 GB RAM, cap the WSL 2 VM so Ollama keeps enough memory. Create `%USERPROFILE%\.wslconfig` with:
   ```ini
   [wsl2]
   memory=2GB
   processors=2
   swap=2GB
   ```
   Then run `wsl --shutdown` (this also applies to any other WSL distros).
3. Start the containers. Docker Desktop's CLI is at `C:\Program Files\Docker\Docker\resources\bin`; open a new terminal after installing so it's on your PATH.
   ```powershell
   docker compose up -d prometheus grafana    # dashboards only (works with the default SQLite + memory cache)
   docker compose up -d                       # all four
   ```
4. To use **PostgreSQL**, set this in `.env`:
   `LLMOPS_DATABASE_URL=postgresql+asyncpg://llmops:llmops@127.0.0.1:5432/llmops`
5. To use **Redis** (shared cache and rate-limit counters), set `LLMOPS_REDIS_URL=redis://127.0.0.1:6379/0` in `.env`.
6. Start the gateway normally with `.\run.bat`. Docker Desktop forwards `host.docker.internal` to services bound to `127.0.0.1`, so Prometheus can scrape the gateway without exposing it on your network. `run.bat --public` is only needed with other Docker setups.
7. Open Grafana at http://127.0.0.1:3000 (login `admin` / `admin`, then change the password) → Dashboards → LLMOps → **LLMOps Platform**. Prometheus is at http://127.0.0.1:9090. Under Status → Targets, the `llmops-gateway` target should show **UP**.

What was verified:
- Prometheus scraped the gateway, and Grafana's provisioned dashboard queried live data (request counts, TTFT per model, provider health).
- A gateway on PostgreSQL + Redis: schema created and seeded; Redis cache hits; rate-limit counters in Redis (the 6th request returned 429); streaming; request records in PostgreSQL.
- **Live Redis outage:** stopping the Redis container mid-run left requests succeeding.
  - At first each request took about 6 s, waiting on three Redis timeouts.
  - A circuit breaker (`app/services/cache.py`) fixed that. After the first failure, Redis is skipped for 10 s and the in-memory fallback is used, so only one request pays a 1 s timeout and the rest take about 20 ms. Recovery is automatic.

Switching to Postgres starts from an empty database, so it is re-seeded from `config/models.yaml`. Re-enable Groq and re-create client keys afterwards.

---

## Configuration reference (`.env`)

| Variable | Default | Meaning |
|---|---|---|
| `LLMOPS_ADMIN_API_KEY` | — | Bootstrap admin key (its hash is stored) |
| `LLMOPS_DATABASE_URL` | `sqlite+aiosqlite:///./data/llmops.db` | SQLite or PostgreSQL |
| `LLMOPS_DEFAULT_MODEL_ALIAS` | `fast` | Alias used when the request omits `model` |
| `LLMOPS_CACHE_ENABLED` / `LLMOPS_REDIS_URL` | `true` / empty | Empty Redis URL → in-memory cache |
| `LLMOPS_CACHE_TTL_S` / `LLMOPS_CACHE_MAX_TEMPERATURE` | `3600` / `0.3` | Cache lifetime / eligibility |
| `LLMOPS_RATE_LIMIT_PER_MINUTE` | `60` | Per API key, fixed window (0 = off) |
| `LLMOPS_MAX_BODY_BYTES` / `LLMOPS_MAX_INPUT_CHARS` | `256000` / `48000` | Request size limits |
| `LLMOPS_HEALTH_CHECK_INTERVAL_S` / `LLMOPS_UNHEALTHY_COOLDOWN_S` | `30` / `30` | Provider health probing |
| `LLMOPS_AUTH_ENABLED` | `true` | Only disable for local experiments |

## Limitations

- **Development environment, not a hardened public service.** There's no TLS, no key rotation workflow, and no audit log of admin actions.
- Token estimates for context-limit checks are heuristic (~4 characters per token).
- The rate limiter and health state live in process memory, except the rate limiter when Redis is on. Running several gateway processes would need Redis for consistent limits.
- Schema is created from ORM models with no Alembic migrations. A small additive column upgrade runs at startup, which is enough for adding nullable columns.
- On 8 GB RAM with CPU inference:
  - expect about 14 tokens/s (1.5B) or about 5 tokens/s (4B);
  - the first request after about 5 idle minutes, or after Ollama swaps models, reloads the model (~35–40 s for the 4B);
  - concurrent requests to the same Ollama provider queue, one generation at a time;
  - **both local models loaded at once, plus other apps, can exhaust RAM.** During testing, free memory dropped to 0.3 GB, Windows paged the 4B model to disk, and generation slowed past the 180 s timeout. The gateway handled it as designed: it stayed up, marked the provider unhealthy, and fell back. To avoid this, close heavy apps, or set the Windows environment variable `OLLAMA_MAX_LOADED_MODELS=1`. That trades memory safety for a ~35 s reload whenever you alternate between aliases.
- SQLite is fine for one gateway process (WAL mode, ~100+ req/s). Use PostgreSQL for several processes.
- The Docker stack was verified with one gateway process. Running several gateway processes against shared PostgreSQL and Redis is supported by the design, but it hasn't been load-tested.

## Resume wording (only what's implemented and measured)

> **LLMOps Platform: Multi-Provider LLM Gateway & Observability** (Python, FastAPI, SQLAlchemy, PostgreSQL, Redis, Prometheus, Grafana, Docker, Ollama, Groq)
> Built a centralised LLM gateway routing between local (Ollama) and hosted (Groq) models through one OpenAI-compatible API. It provides alias-based routing with health-aware failover, bounded retries and timeouts, SSE streaming with time-to-first-token telemetry, tenant-scoped response caching, hashed API-key auth, rate limiting, request telemetry, Prometheus metrics and an operations dashboard. Covered by 97 automated tests running in GitHub Actions CI. Verified on SQLite and on PostgreSQL + Redis (Docker), with Grafana dashboards.
> - Load testing exposed a SQLite write-lock bottleneck (p99 5.6 s at 8 clients); enabling WAL mode tripled throughput to ~100–125 req/s and cut p99 latency about 10x.
> - Fault injection (stopping Redis mid-run) showed each request waiting ~6 s on timeouts; adding a shared circuit breaker reduced outage-time latency to ~20 ms with automatic recovery.
> - Built a deterministic 12-item quality evaluation across three model tiers (1.5B local: 8/12, 4B local: 10/12, 120B hosted: 12/12) to justify routing aliases.
> - Measured 0.35 s median time-to-first-token on the 1.5B model, and caching cut repeated-request latency from 4.8 s to 30 ms.

Re-measure with more runs before using numbers.
