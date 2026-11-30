"""Prometheus metrics (exposed at GET /metrics)."""
from prometheus_client import Counter, Gauge, Histogram

LATENCY_BUCKETS = (0.05, 0.1, 0.25, 0.5, 1, 2, 3, 5, 8, 13, 20, 30, 45, 60, 90, 120, 180, 300)

REQUESTS_TOTAL = Counter(
    "llmops_requests_total", "Chat requests by outcome",
    ["alias", "provider", "model", "status"],
)
REQUEST_DURATION = Histogram(
    "llmops_request_duration_seconds", "End-to-end chat request latency",
    ["alias", "model", "cache"], buckets=LATENCY_BUCKETS,
)
PROVIDER_ERRORS = Counter(
    "llmops_provider_errors_total", "Provider call failures by category",
    ["provider", "category"],
)
IN_FLIGHT = Gauge("llmops_in_flight_requests", "Chat requests currently being processed")
CACHE_REQUESTS = Counter("llmops_cache_requests_total", "Cache lookups", ["result"])  # hit|miss|error|bypass
TOKENS_TOTAL = Counter("llmops_tokens_total", "Tokens reported by providers", ["model", "direction"])
PROVIDER_HEALTH = Gauge("llmops_provider_health", "1 = healthy, 0 = unhealthy", ["provider"])
TOKENS_PER_SECOND = Histogram(
    "llmops_tokens_per_second", "Generation throughput where the backend reports timing",
    ["model"], buckets=(1, 2, 3, 5, 8, 12, 20, 30, 50, 80, 120, 200),
)
FALLBACKS_TOTAL = Counter("llmops_fallbacks_total", "Requests served by a non-primary candidate", ["alias"])
RATE_LIMITED_TOTAL = Counter("llmops_rate_limited_total", "Requests rejected by the rate limiter")
TIME_TO_FIRST_TOKEN = Histogram(
    "llmops_time_to_first_token_seconds", "Streaming: request start to first content token",
    ["model", "cache"], buckets=(0.01, 0.05, 0.1, 0.25, 0.5, 1, 2, 3, 5, 8, 13, 20, 30, 45, 60, 90, 120),
)
