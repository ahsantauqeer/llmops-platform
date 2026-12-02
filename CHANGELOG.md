# Changelog

## v1.1.0 (2026-12-02)

Support for ResearchPilot and the distilled evidence judge (Project 3, rp-judge).

### Added
- **Per-request deadline budget.** One time budget per request (`LLMOPS_REQUEST_DEADLINE_S`, default 300 s;
  clients can ask for less with `deadline_s`) shared by queue waits, attempts, retry backoff and fallbacks.
  Each attempt is capped at the time remaining, so fallbacks can no longer add up to several times a
  model's timeout. Exhaustion returns `504 request_deadline_exceeded`. Closes the top future-work item
  (the 771 s incident). Applies to streaming too (first token and gaps between tokens).
- **Structured-output passthrough.** `response_format` (`json_object` or `json_schema`) is accepted and
  forwarded: as-is to OpenAI-compatible providers, as Ollama's `format` (`"json"` or the schema) to Ollama.
  Before this, OpenAI SDK clients that send JSON mode (ResearchPilot does on every call) got a 422.
- **Per-request `reasoning_effort`** (`none|low|medium|high`): forwarded to OpenAI-compatible providers;
  `none` sets `think: false` on Ollama. Used to label with gpt-oss-120b at higher effort than the alias default.
- Both new fields are part of the cache key.
- **`judge` alias**: the distilled 1.5B judge `rp-judge:q8` (90 s timeout for cold CPU starts) with `qwen3.5:4b`
  as fallback, plus evaluation aliases `judge-q4`, `judge-base` and `judge-4b`. All pin `num_ctx` so long
  evidence is never truncated. `scripts/register_judge.py` adds them to an existing database through the admin
  API (idempotent). Q8 is served because it matches the trained model on 92% of verdicts and scores 79.6% on
  rp-judge's test set, against 70.9% for the 4B.
- **`teacher` alias on OpenRouter** (`openai/gpt-oss-120b`), pinned to one upstream (DeepInfra bf16, provider
  fallback off) through request options, so every rp-judge label comes from the same weights and precision.
  The `openrouter` provider ships disabled in the seed file; set `OPENROUTER_API_KEY` to use it.
- `helper` and `grader` aliases on Groq (gpt-oss-20b / qwen3.8-27b) for rp-judge question writing and
  ResearchPilot's evaluation grader.
- 10 tests (`tests/integration/test_v11_judge_support.py`).

### Unchanged
- All v1.0 behaviour and its 97 tests.

## v1.0.0

First complete version: OpenAI-compatible gateway with aliases, priority fallback, retries, health tracking,
exact-match cache, rate limits, streaming, request records, Prometheus/Grafana and the built-in dashboard.
See `docs/TECHNICAL_DOCUMENTATION.md`.
