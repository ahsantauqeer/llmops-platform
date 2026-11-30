"""Deterministic, explainable routing.

Policy:
  1. Use the requested alias, or the configured default if none is given.
  2. Unknown alias -> 404. Alias with no enabled models -> 503.
  3. Drop candidates whose context_limit cannot fit the request; none left -> 400.
  4. Primary = highest-priority remaining model.
  5. allow_fallback=True: healthy candidates first (priority order), unhealthy ones last.
     allow_fallback=False: only the primary is attempted, even if it is unhealthy.
Every decision is recorded in `reason` and stored with the request.
"""
from dataclasses import dataclass

from app.core.errors import PlatformError
from app.providers.registry import ModelConfig, Registry
from app.services.health import HealthTracker


@dataclass
class RoutePlan:
    requested_alias: str | None
    resolved_alias: str
    candidates: list[ModelConfig]  # in the order they will be attempted
    reason: str
    primary: ModelConfig  # the configured (highest-priority) model; serving from any other = fallback


def estimate_tokens(messages: list[dict], max_tokens: int | None) -> int:
    """Rough estimate (~4 chars/token) of prompt + requested output tokens."""
    chars = sum(len(m["content"]) for m in messages)
    return chars // 4 + len(messages) * 4 + (max_tokens or 0)


def plan_route(
    registry: Registry,
    health: HealthTracker,
    requested_alias: str | None,
    default_alias: str,
    estimated_tokens: int,
    allow_fallback: bool = True,
) -> RoutePlan:
    alias = requested_alias or default_alias
    reasons = [f"alias={alias}" + (" (default)" if not requested_alias else "")]

    if alias not in registry.all_aliases():
        raise PlatformError("model_not_found", f"Unknown model alias '{alias}'", 404,
                            {"available": sorted(registry.all_aliases())})

    models = registry.models_for_alias(alias)
    if not models:
        raise PlatformError("model_unavailable", f"Model alias '{alias}' has no enabled backends", 503)

    fits = [m for m in models if m.context_limit is None or estimated_tokens <= m.context_limit]
    if not fits:
        limit = max(m.context_limit or 0 for m in models)
        raise PlatformError(
            "context_length_exceeded",
            f"Request needs ~{estimated_tokens} tokens; largest context for '{alias}' is {limit}. "
            "Shorten the input or lower max_tokens.",
            400, {"estimated_tokens": estimated_tokens, "context_limit": limit},
        )
    if len(fits) < len(models):
        dropped = [m.id for m in models if m not in fits]
        reasons.append(f"context-excluded={dropped}")

    primary = fits[0]
    if not allow_fallback:
        reasons.append(f"primary={primary.id}; fallback disabled by request")
        return RoutePlan(requested_alias, alias, [primary], "; ".join(reasons), primary)

    healthy = [m for m in fits if health.is_healthy(m.provider_id)]
    unhealthy = [m for m in fits if m not in healthy]
    ordered = healthy + unhealthy
    if not health.is_healthy(primary.provider_id) and healthy:
        reasons.append(f"primary {primary.id} unhealthy -> {healthy[0].id}")
    else:
        reasons.append(f"primary={primary.id}")
    if len(ordered) > 1:
        reasons.append(f"fallbacks={[m.id for m in ordered[1:]]}")
    return RoutePlan(requested_alias, alias, ordered, "; ".join(reasons), primary)
