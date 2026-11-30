"""Provider health tracking: passive (request failures) + active (periodic probes)."""
import asyncio
import logging
import time
from dataclasses import dataclass

from app.core.logging import log_event
from app.services import metrics

logger = logging.getLogger(__name__)


@dataclass
class ProviderState:
    healthy: bool = True
    last_failure: float = 0.0
    last_checked: float = 0.0
    last_error: str | None = None


class HealthTracker:
    def __init__(self, cooldown_s: float = 30.0, clock=time.monotonic):
        self.cooldown_s = cooldown_s
        self.clock = clock
        self.states: dict[str, ProviderState] = {}

    def _state(self, pid: str) -> ProviderState:
        return self.states.setdefault(pid, ProviderState())

    def is_healthy(self, pid: str) -> bool:
        """Unhealthy providers become eligible again after the cooldown (half-open)."""
        s = self._state(pid)
        if s.healthy:
            return True
        return (self.clock() - s.last_failure) >= self.cooldown_s

    def mark_failure(self, pid: str, error: str) -> None:
        s = self._state(pid)
        if s.healthy:
            log_event(logger, "provider marked unhealthy", logging.WARNING, provider=pid, error=error)
        s.healthy = False
        s.last_failure = self.clock()
        s.last_error = error
        metrics.PROVIDER_HEALTH.labels(provider=pid).set(0)

    def mark_success(self, pid: str) -> None:
        s = self._state(pid)
        if not s.healthy:
            log_event(logger, "provider recovered", provider=pid)
        s.healthy = True
        s.last_error = None
        metrics.PROVIDER_HEALTH.labels(provider=pid).set(1)

    def reset(self, pid: str) -> None:
        """Forget past failures, e.g. after the provider's URL or credential was changed."""
        if pid in self.states:
            self.states.pop(pid)
            metrics.PROVIDER_HEALTH.labels(provider=pid).set(1)
            log_event(logger, "provider health reset after config change", provider=pid)

    def snapshot(self) -> dict[str, dict]:
        return {
            pid: {"healthy": s.healthy, "last_error": s.last_error}
            for pid, s in self.states.items()
        }

    async def check_all(self, registry) -> None:
        for pid, adapter in list(registry.adapters.items()):
            provider = registry.providers.get(pid)
            if not provider or not provider.enabled:
                continue
            try:
                ok = await adapter.health()
            except Exception as exc:  # health probes must never crash the loop
                ok = False
                log_event(logger, "health probe error", logging.WARNING, provider=pid, error=str(exc))
            self._state(pid).last_checked = self.clock()
            if ok:
                self.mark_success(pid)
            else:
                self.mark_failure(pid, "health probe failed")

    async def run_forever(self, registry, interval_s: float) -> None:
        while True:
            await self.check_all(registry)
            await asyncio.sleep(interval_s)
