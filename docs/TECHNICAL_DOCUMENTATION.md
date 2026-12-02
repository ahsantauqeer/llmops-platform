# LLMOps Platform: Technical Documentation

**Scope:** architecture, design decisions and their trade-offs, measured behaviour, and known limitations.
**Audience:** engineers reviewing or extending the project.
**Status:** working development build, verified on Windows 11 with an 8 GB laptop CPU (30 Nov 2026).

For setup and day-to-day usage, see the [README](../README.md).

---

## Contents

1. [What the platform does](#1-what-the-platform-does)
2. [Architecture](#2-architecture)
3. [Request lifecycle](#3-request-lifecycle)
4. [Components](#4-components)
5. [Data model](#5-data-model)
6. [Design decisions](#6-design-decisions)
7. [Problems found during development](#7-problems-found-during-development)
8. [Measured results](#8-measured-results)
9. [Operational dashboards (screenshots explained)](#9-operational-dashboards)
10. [Testing strategy](#10-testing-strategy)
11. [Limitations and future work](#11-limitations-and-future-work)

---

## 1. What the platform does

Applications send chat requests to **one OpenAI-compatible endpoint** and name a **model alias** (`fast`, `general`, `analysis`) rather than a specific model or provider. The gateway then:

1. authenticates the caller and applies rate and size limits;
2. resolves the alias to an ordered list of candidate backends (priority, health, context limit);
3. serves the request from cache when that is safe;
4. calls the backend, with timeouts, bounded retries and fallback to the next candidate;
5. returns a normalised response (streamed or not) with routing metadata;
6. records metadata (never prompt content) and exports metrics.

Backends verified in this build:

| Alias | Primary | Fallback | Where it runs |
|---|---|---|---|
| `fast` | qwen2.5:1.5b (Q4_K_M) | qwen3.5:4b | Local, Ollama, CPU |
| `general` | qwen3.5:4b via Ollama's OpenAI-compatible API | qwen3.5:4b via the native API | Local |
| `analysis` | openai/gpt-oss-120b | qwen3.5:4b | Groq (hosted) → local |
| `echo`, `failover-demo` | mock / deliberately dead backend | mock | In process (testing and demos) |

Non-goals, following the original specification: model training, an agent framework, and claims of production-grade availability or security.

---

## 2. Architecture

```mermaid
flowchart TB
    C[Client apps<br/>OpenAI SDK, curl, scripts] -->|HTTP / SSE| GW

    subgraph GW[FastAPI gateway process]
        MW[Middleware<br/>request ID, body-size limit]
        AUTH[Auth<br/>hashed API keys, scopes]
        RL[Rate limiter<br/>per key, per minute]
        RT[Router<br/>alias → ordered candidates]
        CA[Response cache<br/>exact match, tenant scoped]
        EX[Executor<br/>slots, timeouts, retries, fallback]
        ST[Stream producer task<br/>+ queue]
        HT[Health tracker<br/>passive + active probes]
        MW --> AUTH --> RL --> RT --> CA --> EX
        EX --> ST
        HT -.health.-> RT
    end

    EX --> OA[Ollama adapter<br/>/api/chat NDJSON]
    EX --> OC[OpenAI-compatible adapter<br/>/chat/completions SSE]
    EX --> MK[Mock adapter]
    OA --> OL[(Ollama<br/>qwen2.5:1.5b, qwen3.5:4b)]
    OC --> OL
    OC --> GQ[(Groq API<br/>gpt-oss-120b)]

    GW -->|request records| DB[(SQLite WAL<br/>or PostgreSQL)]
    CA <-->|optional| RD[(Redis<br/>+ circuit breaker)]
    RL <-->|optional| RD
    GW -->|/metrics| PR[Prometheus] --> GF[Grafana]
    GW -->|/dashboard| UI[Built-in dashboard]
```

Source layout:

| Path | Responsibility |
|---|---|
| `app/main.py`, `app/container.py` | App factory, middleware, wiring of long-lived services |
| `app/api/` | HTTP routes: `health.py`, `v1.py` (inference), `admin.py` |
| `app/core/` | Settings, auth, error envelope, JSON logging |
| `app/routing/router.py` | The routing policy (pure function, unit-tested) |
| `app/providers/` | Adapter interface, Ollama / OpenAI-compatible / mock adapters, in-memory registry |
| `app/services/inference.py` | Request path for normal and streaming requests |
| `app/services/` | Cache and circuit breaker, health tracking, rate limiting, metrics, request log |
| `app/db/` | ORM tables, engine setup (SQLite pragmas, additive column upgrade), YAML seeding |
| `scripts/` | `demo.py`, `benchmark.py` (latency, TTFT, load), `quality_eval.py` |
| `deploy/`, `docker-compose.yml` | Prometheus scrape config, Grafana provisioning, optional containers |

---

## 3. Request lifecycle

### 3.1 Non-streaming

```mermaid
sequenceDiagram
    autonumber
    participant C as Client
    participant G as Gateway
    participant R as Router
    participant K as Cache
    participant P as Provider
    participant D as DB
    C->>G: POST /v1/chat/completions {model:"fast", ...}
    G->>G: request ID, size limit, auth, rate limit, validation
    G->>R: plan_route(alias, health, estimated tokens, allow_fallback)
    R-->>G: candidates [primary, fallback...] + route_reason
    G->>K: lookup (if cacheable)
    alt cache hit
        K-->>G: stored result
    else miss
        loop each candidate (until success or non-fallback error)
            G->>P: chat() within provider slot + timeout (retry transient errors)
            P-->>G: normalised response or ProviderError
        end
        G->>K: store (only if served by the primary)
    end
    G->>D: write request record (metadata only)
    G-->>C: OpenAI-shaped JSON + llmops{model, provider, cache_hit, fallback_used, attempts, latency_ms, route_reason}
```

### 3.2 Streaming (Server-Sent Events)

The streaming path has to answer two questions that the normal path does not:

- **What happens if a backend fails before any text is sent?** The gateway can still fall back, and the client should receive a normal HTTP error.
- **What happens if it fails after text has been sent?** The HTTP status (200) is already committed and the text can't be taken back.

The design is a **producer task** that owns the provider connection and concurrency slot, and talks to the HTTP response through an `asyncio.Queue`:

```mermaid
sequenceDiagram
    autonumber
    participant C as Client
    participant H as HTTP handler
    participant Q as Queue
    participant T as Producer task
    participant P as Provider
    C->>H: POST {stream:true}
    H->>T: start producer(plan)
    loop candidates, before the first token
        T->>P: stream()  (retry / fallback allowed)
    end
    alt no candidate produced a token
        T->>Q: ("fail", PlatformError)
        H-->>C: normal JSON error (503 / 504 / ...)
    else first token arrived
        T->>Q: ("start", model)
        H-->>C: 200 + SSE headers, role chunk
        loop tokens
            P-->>T: chunk
            T->>Q: ("chunk", text)
            H-->>C: data: {"choices":[{"delta":{"content":...}}]}
        end
        alt provider fails mid-stream
            T->>Q: ("error", ...)
            H-->>C: data: {"error":{"code":"provider_stream_interrupted"}} + [DONE]
        else completed
            H-->>C: finish chunk, usage + llmops (incl. ttft_ms), [DONE]
        end
    end
```

Why a separate task, rather than iterating the provider stream directly in the response generator:

- The HTTP handler must **wait for the first token before choosing the status code**. The rest of the body is then streamed by Starlette, potentially in a different task. Keeping the `httpx` streaming context inside one task avoids crossing task boundaries with an open connection.
- On **client disconnect**, the response generator is closed. Its `finally` block cancels the producer, which closes the upstream connection and releases the provider slot. The request is recorded as `cancelled` (499).

---

## 4. Components

### 4.1 Gateway, authentication, limits

- **Request IDs:** taken from a valid `X-Request-ID` header, otherwise generated. Echoed in the response header, the body and the database record.
- **API keys:** 256-bit random tokens (`llmops_` prefix). Only their SHA-256 hash is stored. Keys have scopes (`inference`, `admin`).
  - A bootstrap admin key is read from `.env` and hashed into the table at startup.
  - Non-admin keys can read only their own request records. Other IDs return 404, so they don't reveal which IDs exist.
- **Limits:**
  - body size (413);
  - total input characters (413);
  - `max_tokens` cap;
  - context-window estimate (~4 characters per token) checked against each model's `context_limit`;
  - per-key fixed-window rate limit (429 with `Retry-After`).
- **Errors** always use one envelope: `{"error": {"code", "message", "request_id", "details"}}`.

### 4.2 Routing (`app/routing/router.py`)

The router is a pure function: `plan_route(registry, health, alias, default, estimated_tokens, allow_fallback) → RoutePlan`.

1. Use the requested alias, or the default. Unknown alias → 404, listing the valid aliases.
2. Take enabled models whose provider is also enabled. If there are none → 503.
3. Drop models whose context window is too small. If none remain → 400 `context_length_exceeded`.
4. The **primary** is the highest-priority model that remains.
5. With `allow_fallback` (the default), healthy candidates come first and unhealthy ones last. Without it, only the primary is attempted.
6. Every decision goes into `route_reason`, for example `alias=failover-demo; primary dead-primary unhealthy -> mock-secondary; fallbacks=['dead-primary']`.

### 4.3 Provider adapters (`app/providers/`)

All adapters implement `chat()` and `stream()`, and normalise responses into `ProviderResponse` / `StreamChunk`. They translate transport and HTTP failures into a `ProviderError` with one of these categories:

| Category | Retried on the same backend? | Next candidate tried? | Marks the provider unhealthy? |
|---|---|---|---|
| `connection` (refused, DNS, connect timeout) | yes | yes | yes |
| `timeout` (slow generation) | **no** | yes | yes |
| `rate_limited` (429) | yes, with a longer backoff | yes | no |
| `server_error` (5xx) | yes | yes | no |
| `malformed_response`, `model_not_found`, `auth` | no | yes | no |
| `bad_request` (4xx) | no | **no** (the client's input is the problem) | no |

- **Ollama adapter:** native `/api/chat`, streaming NDJSON. It reads token counts and generation timing (`eval_count` / `eval_duration`), so it can report true tokens per second. Model `options` such as `think: false` are passed through.
- **OpenAI-compatible adapter:** `/chat/completions` with SSE parsing and `stream_options.include_usage`. It also reads Groq's `x_groq.usage` field. It covers Ollama `/v1`, vLLM, Groq, OpenRouter and OpenAI.
- **Mock adapter:** injects failures (`fail`, `fail_times`, `delay_s`, `fail_after_tokens`) for tests and demos.

### 4.4 Executor (`app/services/inference.py`)

- **Concurrency slots:** each provider has a semaphore (`max_concurrency`). Local Ollama uses 1, Groq uses 4. Waiting for a slot is bounded by the model's timeout (`queue_timeout` → 503 `provider_busy`).
- **Timeouts:**
  - Non-streaming: the model's `timeout_s` covers queue wait plus generation.
  - Streaming: `timeout_s` bounds the wait for the first token, and separately each gap between tokens.
  - The connect timeout is fixed at 3 s, so a dead host is detected quickly even when generation timeouts are long.
- **Retries:** exponential backoff for transient categories, capped at 8 s, `max_retries` per model.
- **Fallback:** the next candidate is tried after a failure in a fallback-eligible category. `fallback_used` is true whenever the answer came from a model other than the configured primary, including when an unhealthy primary was skipped up front.

### 4.5 Caching (`app/services/cache.py`)

- **Exact-match only.** The key is the SHA-256 of:
  - the primary model ID, provider model and model options;
  - the normalised messages;
  - all non-null generation parameters;
  - the tenant (API key ID);
  - a cache schema version.
- **Eligibility:** `temperature ≤ 0.3`, or a `seed` is set, or the client sends `cache: true`. A client can opt out with `cache: false`.
- **Fallback answers are never cached** under the primary's key, because that would silently serve a different model's output later.
- Streaming and non-streaming requests share cache entries. A cache hit on a streaming request is replayed as SSE.
- **Backends:** in-memory LRU with TTL (default), or Redis.
- **Failures fail open:** they count as a miss.
- **Circuit breaker:** one Redis failure opens a breaker shared by the cache and the rate limiter. Redis is skipped for 10 s, and the rate limiter counts in process memory meanwhile. A successful `/ready` ping closes it.

### 4.6 Health tracking (`app/services/health.py`)

- **Passive:** connection failures and timeouts mark a provider unhealthy.
- **Active:** a background probe checks every enabled provider every 30 s (`/api/version` or `/models`).
- **Half-open:** after a 30 s cooldown, an unhealthy provider becomes eligible again.
- **Reset on configuration change:** when an admin changes a provider's URL or key, its adapter is rebuilt and its old health state is discarded.

### 4.7 Persistence (`app/db/`)

- **SQLite by default**, with WAL mode and `synchronous=NORMAL` (see §7), or PostgreSQL via `asyncpg`.
- Tables are created from the ORM models. A small **additive column upgrade** runs at startup, so older databases gain new nullable columns (`streamed`, `ttft_ms`) without being wiped.
- The registry is seeded from `config/models.yaml` **only when the database is empty**. After that, the database is the source of truth and is edited through the admin API, which reloads the in-memory registry immediately.

### 4.8 Observability

- **Prometheus metrics** (`/metrics`):
  - `llmops_requests_total{alias,provider,model,status}`
  - `llmops_request_duration_seconds{alias,model,cache}`
  - `llmops_time_to_first_token_seconds{model,cache}`
  - `llmops_tokens_total{model,direction}`
  - `llmops_tokens_per_second{model}`
  - `llmops_provider_errors_total{provider,category}`
  - `llmops_provider_health{provider}`
  - `llmops_in_flight_requests`
  - `llmops_cache_requests_total{result}`
  - `llmops_fallbacks_total{alias}`
  - `llmops_rate_limited_total`
- **Grafana:** a 13-panel dashboard, provisioned automatically from `deploy/grafana/`.
- **Built-in dashboard** (`/dashboard`): computed from request records, so it works without Docker. See §9.
- **Logs:** JSON lines, with no prompts, responses or secrets.

---

## 5. Data model

| Table | Key fields | Notes |
|---|---|---|
| `providers` | id, type, base_url, api_key_env, max_concurrency, enabled | Stores the **name of the environment variable** holding a credential, never the credential |
| `models` | id, alias, provider_id, provider_model, priority, timeout_s, max_retries, context_limit, options (JSON), enabled | Several rows per alias = priority-ordered fallbacks |
| `requests` | id, created_at, api_key_id, requested_alias, resolved_alias, model_id, provider_id, status, http_status, latency_ms, ttft_ms, prompt/completion tokens, cache_hit, streamed, fallback_used, attempts, route_reason, error_code | **No prompt or response content.** `status` ∈ success, error, cancelled |
| `api_keys` | id, owner, key_hash, key_prefix, scopes, enabled | SHA-256 hash only |

Provider credentials are looked up in the process environment first, then in `.env`. The file is re-read on every registry reload, so a newly saved key is picked up without a restart.

---

## 6. Design decisions

Each decision lists the alternatives considered and the trade-off accepted.

| # | Decision | Alternatives | Why | Trade-off |
|---|---|---|---|---|
| D1 | **SQLite + in-memory cache by default**; PostgreSQL and Redis optional | Docker Compose stack from day one, as the spec suggested | The dev machine had no Docker and 8 GB RAM. The platform must run with zero infrastructure. | One gateway process only. Multi-process needs Postgres + Redis (both supported and verified). |
| D2 | **Own provider adapters** | LiteLLM as the abstraction | The goal was to understand and measure the internals: streaming formats, error classification, usage fields. The spec warns against having both layers. | More code to maintain. LiteLLM could still be added later as a provider. |
| D3 | **Deterministic, rule-based routing** | Let an LLM or classifier choose the model | Predictable, explainable (`route_reason`), testable, and adds no latency or failure modes. The spec advises against an LLM router. | No automatic routing by query difficulty. The quality evaluation (§8.4) shows which alias suits which task. |
| D4 | **Aliases mapping to priority lists** | One model per alias plus a separate fallback setting | Fallback order, provider changes and model swaps are all just registry edits. Clients never change. | Priorities must be kept consistent by the operator. |
| D5 | **Generic OpenAI-compatible adapter instead of vLLM-specific** | A dedicated vLLM adapter | vLLM needs an NVIDIA GPU, which wasn't available. The same adapter works with vLLM, Groq, OpenRouter and OpenAI. | vLLM itself is untested; it serves the same API. |
| D6 | **Per-provider concurrency slot** (Ollama = 1) | Unlimited parallel calls | Parallel generations on an 8 GB CPU machine cause swapping and are slower overall. Queueing keeps the machine stable (§8.3: 0 errors at 4 concurrent clients). | Queue wait shows up as higher time to first token under load. |
| D7 | **Retry only transient errors; never retry timeouts** | Retry everything | Retrying a timed-out CPU generation doubles the wait for the same likely result. Invalid requests and auth errors need a fix, not a retry. | A one-off slow response isn't retried on the same backend (it still falls back). |
| D8 | **Fallback only before the first streamed token** | Restart on another model mid-stream | Text already sent can't be retracted, and splicing two models' output would be wrong. | A mid-stream failure ends with an error event; the client must retry. |
| D9 | **Wait for the first token before sending HTTP headers** | Send 200 immediately and report all errors inside the stream | Clients get correct status codes (503/504) when nothing could be generated, and normal error handling works. | Headers arrive at first-token time, not instantly. |
| D10 | **Exact-match, tenant-scoped cache; low-temperature or seeded requests only** | Semantic cache; a cache shared across tenants | No risk of false matches or of leaking one tenant's answers to another. The full parameter set in the key prevents collisions. | Lower hit ratio than semantic caching. |
| D11 | **Don't store prompts or responses** | Full request/response logging | Privacy by default. Metadata is enough for observability. | Debugging content-specific problems needs to be reproduced. |
| D12 | **SHA-256 for API key hashes** | bcrypt / argon2 | Keys are 256-bit random tokens, not human passwords, so slow hashing adds nothing against brute force and costs latency on every request. | None, for random keys. Human-chosen secrets would need slow hashing. |
| D13 | **Auth fails closed; request records fail open** | Both fail open, or both fail closed | Without the key store, callers can't be verified, so reject them (503). Losing a metadata record is acceptable; losing a user's answer is not. | During a database outage the gateway serves nobody (by design). |
| D14 | **Thinking disabled** for local qwen3.5 (`think:false` / `reasoning_effort:none`); **`reasoning_effort: low`** for gpt-oss-120b | Model defaults | On CPU, hidden reasoning tokens multiplied latency. The hosted reasoning model stays fast at low effort and still scored 12/12. | Possibly lower quality on hard reasoning tasks. |
| D15 | **OpenAI-compatible public API** with an `llmops` metadata block | A custom API | Existing SDKs work unchanged (`base_url=…/v1`), and the metadata makes routing visible. | Custom fields (`allow_fallback`, `cache`) are extensions that strict schemas may reject. |
| D16 | **Deterministic quality checks**, not an LLM judge | GPT-as-judge | Reproducible and unbiased between the models being compared. | Only measures items with verifiable answers. |
| D17 | **Gateway bound to 127.0.0.1**, port 8100 | 0.0.0.0, port 8000 | Not exposed to the LAN. Docker Desktop still reaches it via `host.docker.internal`. Port 8000 was taken on the dev machine. | Remote clients would need a reverse proxy with TLS. |

---

## 7. Problems found during development

Each of these was found by running, testing or load-testing the system, then fixed and re-measured.

| Problem | How it showed up | Fix |
|---|---|---|
| `fallback_used` was false when an unhealthy primary was skipped up front | Live failover demo | The route plan now records the configured primary separately from the reordered candidate list |
| A dead backend took 10 s to fail on Windows (connect timeout inherited the 10 s request timeout) | Live "no fallback" test | Separate 3 s connect timeout. A connect timeout is classified as `connection` (unreachable), not `timeout` |
| Dashboard times were 5.5 h off | SQLite returns timestamps without a timezone | Serialise as UTC explicitly |
| `GROQ_API_KEY` in `.env` was ignored | Enabling Groq | Provider credentials are resolved from the process environment, then `.env`, re-read on reload |
| A fixed credential didn't take effect for up to 30 s | Live failover test: the provider stayed "unhealthy" | Provider health is reset when its URL or key changes |
| **Throughput fell with concurrency; p99 = 5.6 s at 8 clients** | Load test | **SQLite WAL + `synchronous=NORMAL`:** ~3x throughput, p99 at 8 clients down to 0.55 s (§8.3) |
| **Every request took ~6 s while Redis was down** (three 2 s socket timeouts) | Live fault injection (stopping the Redis container) | **Circuit breaker** shared by cache and rate limiter: ~20 ms per request during the outage |
| A model's answer changed between identical temperature-0 runs | Quality evaluation | The evaluation sends a fixed `seed` |
| **RAM exhaustion:** with both local models loaded plus other apps, free RAM fell to 0.3 GB, the 4B model was paged to disk, and one request took **771 s** | Quality run; visible in the screenshots (§9.2) | Operational guidance (run models in isolation for evaluation; `OLLAMA_MAX_LOADED_MODELS=1`). The underlying gap, **no overall request deadline**, is open (§11) |

---

## 8. Measured results

**Environment:** Windows 11, Intel CPU (4 logical cores), 7.7 GB RAM, no GPU; Ollama 0.40.18, Q4_K_M models; Docker Desktop 29.9.3 (WSL 2 capped at 2 GB / 2 CPUs).
**Sample sizes are small (12–200 requests per configuration).** Treat these numbers as indicative, not definitive. Raw outputs are in `benchmarks/results/` and `benchmarks/quality/`.

### 8.1 Latency and time to first token

Streaming, 12 requests per alias, `max_tokens` 96, temperature 0:

| alias → model | p50 total | TTFT p50 | tokens/s |
|---|---|---|---|
| echo → mock (gateway overhead) | 23.5 ms | 8.4 ms | n/a |
| fast → qwen2.5:1.5b | 4.8 s | **0.35 s** | 13.8 |
| general → qwen3.5:4b | 14.6 s | 0.79 s | 4.8 |
| analysis → gpt-oss-120b (Groq) | 0.60 s | 0.46 s | ~140 (end to end) |

### 8.2 Caching

`fast`, 12 requests with caching on: 8 of 12 were hits. Median latency fell from **4,805 ms to 30 ms**, and throughput rose from 0.23 to 0.57 req/s. Server-side, a hit takes under 1 ms.

### 8.3 Load

Gateway alone (mock backend, 200 requests per run):

| clients | throughput (before → after WAL) | p99 (before → after WAL) |
|---|---|---|
| 1 | 43 → 126 req/s | 59 → 21 ms |
| 8 | 24 → 99 req/s | 5,605 → 552 ms |
| 32 | 54 → 120 req/s | 3,546 → 650 ms |

Real backends:
- **Local 1.5B (one slot):** 4 concurrent clients gave the same throughput as one (0.26 vs 0.24 req/s). TTFT p50 rose to 6.7 s, all of it queueing, with 0 errors.
- **Groq (4 slots):** 4 concurrent clients gave 4.3 req/s versus 1.5 req/s, with TTFT unchanged.

### 8.4 Answer quality

12 deterministic items (factual, arithmetic, reasoning, code output, instruction following, extraction), temperature 0, seed 42:

| alias → model | correct | strict (correct + format) | median latency |
|---|---|---|---|
| fast → qwen2.5:1.5b | 8/12 | 7/12 | 0.44 s |
| general → qwen3.5:4b | 10/12 | 10/12 | 2.6 s |
| analysis → gpt-oss-120b | 12/12 | 12/12 | 0.42 s |

The 1.5B model fails multi-step arithmetic and code tracing. This supports routing those tasks to `general` or `analysis`.

---

## 9. Operational dashboards

The three screenshots below are of the built-in dashboard (`/dashboard`), taken after a full day of development, demos, load tests and fault injection (window: last 24 h). They show real traffic from this project, not synthetic figures.

### 9.1 Overview and provider health

![Overview: request totals and provider health](images/dashboard-overview.jpg)

- **1,490 requests.** Most are the 1,270 `mock-echo` load-test requests used to measure gateway capacity (§8.3).
- **Error rate 0.5%** (7 errors). All 7 were deliberate:
  - 5 hit the intentionally unreachable `dead-backend` (the failover demo);
  - 2 asked for a non-existent alias (`nope`), to show the 404 that lists the valid aliases.
- **Cache hit ratio 1.7%** is expected. Almost all traffic was load and benchmark runs, which send `cache: false` or unique prompts on purpose to measure real inference. The cache's effect is measured separately (§8.2).
- **8 fallbacks:** failover demos, plus the live test where Groq was given a bad key and `analysis` fell back to the local model.
- **109 streamed requests:** streaming benchmarks, demos and tests.
- **Providers:** both Ollama connections, Groq and the mock are healthy. `dead-backend` is unhealthy with `health probe failed`. That's correct: it exists to show the active health checker detecting a dead host, so routing skips it.

### 9.2 Latency and usage by model

![Latency, TTFT and token usage per model](images/dashboard-latency-by-model.jpg)

Latency columns exclude cache hits and errors.

- **mock-echo** (1,270 requests): p50 0.1 ms, which is the gateway's own processing time. Client-measured overhead, including HTTP on Windows, was about 7–24 ms.
- **qwen25-1.5b-fast** (102 requests): p50 0.84 s, TTFT p50 0.69 s.
  - Its p95/p99 of 17–22 s come from the concurrency-4 load test, where requests deliberately queued behind the single local slot (§8.3), and from cold model loads.
- **groq-llama-analysis** (42 requests): p50 0.50 s, TTFT p50 0.46 s, p99 1.5 s. It's the most consistent backend. The model ID kept its original name, but it now serves `openai/gpt-oss-120b`, after Groq retired the Llama 3.3 model.
- **qwen-local-fast** (31) and **qwen-openai-general** (29): the 4B model.
  - p50 is 9–12 s, because it generates about 5 tokens/s on CPU.
  - p99 values of 40–64 s include the ~35 s cold model loads, during the period when the 4B was the primary for `fast`.
- **mock-secondary** (6) and **dead-primary** (5, 100% errors): the failover demo. `dead-primary`'s errors are the intended failures, and `mock-secondary` served the fallback answers.
- **(unrouted)** (2): the two unknown-alias requests, rejected before routing.
- **qwen-native-general-fallback** (1 request, **771,787 ms**): the real incident from §7.
  - During the quality run, RAM was exhausted and the 4B model was paged to disk.
  - The primary (`qwen-openai-general`) timed out after 180 s. The fallback then waited for the busy local slot and timed out again.
  - The gateway stayed up and returned an answer, but per-candidate timeouts add up, which is why the request took almost 13 minutes. This motivates the request-deadline improvement in §11.

### 9.3 Recent requests

![Recent requests with route reasons](images/dashboard-recent-requests.jpg)

The last requests of the Grafana verification traffic, newest first:

- **failover-demo → mock-secondary**, fallback **yes**. The route reason shows the decision: `primary dead-primary unhealthy -> mock-secondary; fallbacks=['dead-primary']`. The unhealthy primary was skipped before any attempt, so the response came back in under 1 ms.
- **analysis → groq-llama-analysis**, streamed, **TTFT 476 ms**, total 498 ms. The local fallback is listed in the route reason but wasn't needed.
- **fast → qwen25-1.5b-fast**, streamed, TTFT 6,857 ms. The model had been unloaded from RAM just before (for the isolated quality evaluation), so this includes a cold load. When warm, TTFT is about 0.35 s.
- **echo → mock-echo**, 10 rows marked **hit**, latency 0 ms. These were repeated identical prompts at temperature 0, served from cache.

---

## 10. Testing strategy

97 automated tests, plus 2 opt-in live tests. The default suite needs no model, Docker or network: it uses `httpx.MockTransport` as a fake Ollama (NDJSON streaming included) and the mock adapter for fault injection.

| Layer | Examples |
|---|---|
| Unit | Routing policy (priority, health ordering, context limits, cooldown); cache-key properties (every output-relevant field changes the key, parameter order doesn't); adapter payloads and parsers for NDJSON and SSE (including Groq's usage location and malformed streams); HTTP error classification; rate-limit windows; circuit breaker; `.env` credential lookup |
| Integration | Full HTTP stack with a temporary SQLite database: normalised responses, request-ID propagation, admin changes applied live, alias remapping, the shipped `models.yaml` seeding a working registry |
| Failure | Retry then fallback; unhealthy primary skipped; no-fallback → 503; timeout → 504; malformed/5xx → 502; mid-stream failure event; first-token timeout; Redis outage; DB outage (readiness 503, auth fails closed, record writes fail open); concurrency slots released after streams |
| Security | Missing, invalid or disabled keys; scope separation; hashes only in storage; cross-tenant isolation of request records and cache |
| Live, opt-in | Real gateway + Ollama, both adapters (`LLMOPS_LIVE=1`) |
| Evaluation scripts | `benchmark.py` (latency, TTFT, load, cache), `quality_eval.py` (accuracy), `demo.py` (guided end-to-end) |

CI (`.github/workflows/tests.yml`) runs the default suite on Python 3.12 and 3.13.

---

## 11. Limitations and future work

**Known limitations**

- **No overall request deadline.** Timeouts apply per candidate (queue wait + generation), so a request with fallbacks can take several times `timeout_s` (the 771 s incident in §9.2). **This is the top next improvement:** a per-request deadline budget, shared across candidates and retries, that caps each attempt at the time remaining.
- **One gateway process.** Health state and the in-memory cache are per process. Several processes need Redis and PostgreSQL (verified with one process, not yet load-tested with several).
- **Development-grade security:** no TLS, no key rotation workflow, no audit log of admin actions.
- **Approximate context checks:** token estimates are heuristic (~4 characters per token), not real tokenizers.
- **Schema changes:** handled by the additive upgrade only; renames or type changes would need Alembic migrations.
- **Hardware:** CPU-only local inference (about 5–14 tokens/s), with model reloads after idle periods or memory pressure.
- **Small evaluation set:** 12 items is a sanity check.

**Future work, in priority order**

1. Request-level deadline budget (above).
2. Routing by request properties, for example sending long prompts or code to `analysis` automatically, evaluated against a labelled set.
3. Larger quality suite (50+ items) with per-category results feeding routing rules.
4. Several gateway processes behind a reverse proxy, with a load test on PostgreSQL + Redis.
5. Per-key quotas and usage budgets; cost-aware routing for hosted providers.
6. A GPU backend (vLLM) through the existing OpenAI-compatible adapter.
7. Alembic migrations; TLS termination; admin audit log.

---

## 12. Changes since v1.0

Sections 1–11 describe v1.0 as measured on 30 Nov 2026 and are left unchanged. v1.1 adds what the
distilled evidence judge (Project 3, rp-judge) and ResearchPilot need. Details: `CHANGELOG.md`.

| Change | Why | Where |
|---|---|---|
| **Per-request deadline budget** (default 300 s, `deadline_s` to lower it) shared across queueing, attempts, backoff and fallbacks; each step is capped at the time remaining; `504 request_deadline_exceeded` | Closes limitation 1 in §11: per-candidate timeouts added up to 771 s | `Deadline` in `app/services/inference.py` |
| **`response_format` passthrough** (OpenAI-compatible as-is; Ollama as `format`) | ResearchPilot sends JSON mode on every call; v1.0 rejected the unknown field with 422 | `app/schemas/chat.py`, `app/providers/ollama.py` |
| **Per-request `reasoning_effort`** | Teacher labelling runs gpt-oss-120b at `medium` without changing the `analysis` alias | same |
| **`judge` alias** (`rp-judge:q8`, 4B fallback) and evaluation aliases `judge-q4`, `judge-base`, `judge-4b`, all with explicit `num_ctx` | Serve the distilled judge; evaluate every judge through the same path | `config/models.yaml`, `scripts/register_judge.py` |
| **`teacher` alias** on OpenRouter (gpt-oss-120b pinned to DeepInfra bf16), `helper` and `grader` on Groq | Consistent teacher labels; question writing and answer grading | same |

Design notes:

- A deadline-capped attempt that times out is reported as `deadline`, not `timeout`, so it does **not**
  mark the provider unhealthy: the provider wasn't slow, the request ran out of budget.
- Retry backoff is skipped when it would not leave time for another attempt, and the real error is returned.
- The deadline is not a fallback-eligible category: once the budget is gone, no further candidate is tried.

Tests: 107 (97 from v1.0 plus 10 in `tests/integration/test_v11_judge_support.py`).
