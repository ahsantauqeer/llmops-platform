# LLMOps Platform

A small gateway that puts several LLM backends behind one API. It handles authentication, alias-based routing, failover, caching, request records and metrics. Clients call one OpenAI-style endpoint and ask for an alias such as `fast`. The platform decides which backend serves the request and records what happened.

> Status: working development build, tested locally on Windows 11 with an 8 GB laptop CPU and Ollama `qwen3.5:4b`.
> It is not a hardened public service (see [Limitations](#limitations)).

## Feature status

| Feature (spec milestone) | Status |
|---|---|
| M1: Single-model gateway (FastAPI + Ollama adapter + health) | ✅ complete, tested live |
| M2: Model registry (providers/models in DB, aliases, enable/disable via API) | ✅ complete |
| M3: Deterministic routing, timeouts, bounded retries, fallback | ✅ complete, failure tests |
| M4: Request records (ID, status, latency, tokens, route reason) | ✅ complete |
| M5: Metrics: Prometheus `/metrics`, built-in `/dashboard`, Grafana dashboard | ✅ built-in dashboard verified; Grafana config provided, **not run here (no Docker on the dev machine)** |
| M6: Caching: exact-match, tenant-scoped, TTL, size cap, hit/miss metrics | ✅ memory backend verified; Redis backend implemented, **not run here** |
| M7: Auth (hashed keys, scopes), rate limits, integration tests, benchmarks | ✅ complete |
| M8: Second provider type (OpenAI-compatible: vLLM / Groq / OpenRouter …) | ✅ verified against Ollama's `/v1` endpoint; hosted Groq entry included but disabled |
| Streaming (SSE, OpenAI chunk format) with time-to-first-token metrics | ✅ complete, tested live on both adapters |
| Semantic cache, quotas, Kubernetes | ⏳ future work |

## Changes from the original design document

| Spec said | What was built | Why |
|---|---|---|
| PostgreSQL + Redis + Prometheus + Grafana via Docker Compose from the start | **SQLite + in-memory cache by default**, with PostgreSQL and Redis as one-line config switches. Compose file is optional. | Docker isn't installed on the dev machine, and the stack is heavy for 8 GB RAM. The platform must run with zero infrastructure. |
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

### 1. Get the model (one-time, manual)

```powershell
ollama pull qwen3.5:4b
ollama run qwen3.5:4b "hi" --think=false     # first run loads it into RAM (~35 s on this machine)
```

If you use a different model, change `provider_model` in `config/models.yaml` **before the first start**, or use `PATCH /admin/models/{id}` afterwards.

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
- If the cache fails, the request is treated as a miss.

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

1. Create a key at https://console.groq.com, then **add `GROQ_API_KEY=...` to `.env`**. This file is local only.
2. Check that the model name in `config/models.yaml` (`llama-3.3-70b-versatile`) is still listed in Groq's docs. Fix it with `PATCH /admin/models/groq-llama-analysis` if it isn't.
3. Restart the gateway, then enable the provider:
   ```powershell
   Invoke-RestMethod http://127.0.0.1:8100/admin/providers -Method Post -Headers $H -ContentType "application/json" -Body '{"id":"groq","name":"Groq","type":"openai_compatible","base_url":"https://api.groq.com/openai/v1","api_key_env":"GROQ_API_KEY","max_concurrency":4,"enabled":true}'
   ```
4. The `analysis` alias now goes to Groq first and falls back to the local model if Groq fails.

Prompts sent to a hosted provider leave your machine. Only do this with data you're comfortable sharing.

A GPU server running **vLLM** is added the same way, with `"type":"openai_compatible"` and `"base_url":"http://<gpu-host>:8000/v1"`.

---

## Testing

```powershell
.\.venv\Scripts\python -m pytest -q
```

94 tests: 92 run by default, plus 2 live tests. The default run needs no model, Docker or network, because it uses a fake Ollama and mock providers. Coverage:

| Area | Tests |
|---|---|
| Unit | Alias resolution, priority, health cooldown, context limits, cache-key construction, cache eligibility, LRU/TTL, adapter payloads, response normalisation, HTTP error classification, rate limiter |
| Integration | Full request path, request records, request-ID propagation, admin registry changes applied live, alias remapping |
| Streaming | SSE chunk format, NDJSON/SSE parsers for both adapters, cache sharing, fallback before first token, plain HTTP errors when nothing streamed, first-token timeout, mid-stream failure event, malformed stream lines, concurrency slots released |
| Failure | Unreachable backend (retry then fallback), unhealthy primary skipped, fallback disabled → 503, timeout → 504, malformed/5xx responses, cache outage, DB outage (readiness 503; inference continues if only record writes fail; auth fails closed) |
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

**Measured on the development machine** (30 Nov 2026):
- Hardware: Windows 11, Intel CPU with 4 logical cores, 7.7 GB RAM, no GPU.
- Model: `qwen3.5:4b` (Q4_K_M, 4.2B parameters) on Ollama 0.40.18, thinking off.
- Settings: 2 runs × 4 prompts, concurrency 1, `max_tokens` 64, temperature 0, cache off.

| alias | mode | requests | errors | p50 ms | p95 ms | TTFT p50 ms | TTFT p95 ms | e2e tokens/s |
|---|---|---|---|---|---|---|---|---|
| echo (mock: gateway overhead) | non-streaming | 8 | 0 | 18.1 | 20.1 | n/a | n/a | n/a |
| fast (qwen3.5:4b, CPU) | non-streaming | 8 | 0 | 10,990 | 13,485 | n/a | n/a | 5.0 |
| echo (mock) | streaming | 8 | 0 | 21.5 | 43.0 | 9.3 | 11.6 | n/a |
| fast (qwen3.5:4b, CPU) | streaming | 8 | 0 | 14,699 | 18,398 | 2,137 | 4,647 | 3.95 |

With streaming, the first words of a real answer arrive after about **2 s instead of about 15 s**. The streaming run was done while a model download was competing for the machine, which explains its lower tokens/s.

In the demo run, a cache hit for the same request took **0.5 ms instead of 10.9 s**.

These figures are small samples from a single run. Re-run with more `--runs` before quoting them. Output quality is **not** measured by this script; judge it separately with a small rubric.

---

## Optional: Docker stack (PostgreSQL, Redis, Prometheus, Grafana) (manual)

This is **not tested on the dev machine** because Docker isn't installed there. The configuration is standard and the images are pinned.

1. Install **Docker Desktop for Windows** (it uses WSL 2), then start it. On 8 GB RAM, open Docker Desktop → Settings → Resources and cap memory at about 2 GB, so Ollama keeps enough RAM.
2. Start the containers:
   ```powershell
   docker compose up -d                       # all four
   # or only dashboards:  docker compose up -d prometheus grafana
   ```
3. To use **PostgreSQL**, set this in `.env`:
   `LLMOPS_DATABASE_URL=postgresql+asyncpg://llmops:llmops@127.0.0.1:5432/llmops`
4. To use **Redis**, set `LLMOPS_REDIS_URL=redis://127.0.0.1:6379/0` in `.env`.
5. Start the gateway with `.\run.bat --public` so the Prometheus container can reach it.
   - If Windows Firewall asks, allow **Private networks only**.
   - All endpoints still need API keys, but `/metrics` and `/health` become reachable from your LAN.
6. Open Grafana at http://127.0.0.1:3000 (login `admin` / `admin`, then change the password) → Dashboards → LLMOps → **LLMOps Platform**. Prometheus is at http://127.0.0.1:9090. Under Status → Targets, the `llmops-gateway` target should show UP.

Switching to Postgres starts from an empty database, so it is re-seeded from `config/models.yaml`.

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
  - expect about 5 tokens/s;
  - the first request after about 5 idle minutes reloads the model, which takes ~35 s;
  - concurrent requests queue, one generation at a time.
- The Docker/Grafana/Postgres/Redis path is provided but was not executed on the development machine.

## Resume wording (only what's implemented and measured)

> **LLMOps Platform: Multi-Provider LLM Gateway & Observability** (Python, FastAPI, SQLAlchemy, Prometheus, Ollama)
> Built a centralised LLM gateway with provider abstraction (native Ollama and OpenAI-compatible adapters), alias-based deterministic routing with health-aware failover, bounded retries and timeouts, tenant-scoped response caching, OpenAI-compatible SSE streaming with time-to-first-token telemetry, hashed API-key auth with scopes, per-key rate limiting, persistent request telemetry, Prometheus metrics and an operations dashboard. Covered by 92 automated unit, integration, failure and security tests. Measured ~18 ms median gateway overhead, and cache hits reduce repeat-request latency from ~11 s to <1 ms on CPU-only hardware (4.2B Q4 model); streaming cuts time-to-first-token to ~2 s versus ~15 s for a full answer.

Re-measure with more runs before using numbers.
