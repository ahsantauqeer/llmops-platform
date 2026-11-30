"""Per-API-key fixed-window rate limiting (per minute)."""
import time

from app.core.errors import PlatformError
from app.services import metrics


class RateLimiter:
    def __init__(self, limit_per_minute: int, redis_client=None, clock=time.time, breaker=None):
        self.limit = limit_per_minute
        self.redis = redis_client
        self.clock = clock
        self.breaker = breaker  # shared with the Redis cache: one outage detection for both
        self._counts: dict[tuple[str, int], int] = {}

    async def check(self, key_id: str) -> None:
        if self.limit <= 0:
            return
        now = self.clock()
        window = int(now // 60)
        count = None
        if self.redis is not None and not (self.breaker and self.breaker.is_open):
            try:
                rkey = f"llmops:rl:{key_id}:{window}"
                count = await self.redis.incr(rkey)
                if count == 1:
                    await self.redis.expire(rkey, 120)
            except Exception:
                count = None  # Redis down -> fall back to in-process counting
                if self.breaker:
                    self.breaker.trip()
        if count is None:
            k = (key_id, window)
            count = self._counts.get(k, 0) + 1
            self._counts[k] = count
            if len(self._counts) > 10_000:  # drop stale windows
                self._counts = {kk: v for kk, v in self._counts.items() if kk[1] >= window}
        if count > self.limit:
            metrics.RATE_LIMITED_TOTAL.inc()
            retry_after = int(60 - (now % 60)) + 1
            raise PlatformError("rate_limited", f"Rate limit of {self.limit} requests/minute exceeded", 429,
                                {"retry_after_s": retry_after})
