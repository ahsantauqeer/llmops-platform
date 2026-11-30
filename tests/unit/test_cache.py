import pytest

from app.services.cache import MemoryCache, ResponseCache, build_cache_key, is_cacheable

BASE = dict(model_id="m1", provider_model="qwen", model_options={"think": False},
            messages=[{"role": "user", "content": "hi"}],
            params={"temperature": 0.0, "max_tokens": 10}, tenant="key-a")


def key(**changes):
    return build_cache_key(**{**BASE, **changes})


def test_same_input_same_key():
    assert key() == key()


def test_param_order_does_not_matter():
    assert key(params={"max_tokens": 10, "temperature": 0.0}) == key()


def test_none_params_ignored():
    assert key(params={"temperature": 0.0, "max_tokens": 10, "seed": None}) == key()


@pytest.mark.parametrize("change", [
    {"model_id": "m2"},
    {"provider_model": "other"},
    {"model_options": {"think": True}},
    {"messages": [{"role": "user", "content": "hi!"}]},
    {"messages": [{"role": "system", "content": "hi"}]},
    {"params": {"temperature": 0.1, "max_tokens": 10}},
    {"tenant": "key-b"},
])
def test_anything_that_changes_output_changes_key(change):
    assert key(**change) != key()


def test_cacheable_rules():
    common = dict(enabled=True, max_temperature=0.3)
    assert is_cacheable(cache_flag=None, temperature=0.0, seed=None, **common)
    assert not is_cacheable(cache_flag=None, temperature=0.9, seed=None, **common)
    assert not is_cacheable(cache_flag=None, temperature=None, seed=None, **common)  # provider default
    assert is_cacheable(cache_flag=None, temperature=0.9, seed=42, **common)
    assert is_cacheable(cache_flag=True, temperature=1.5, seed=None, **common)
    assert not is_cacheable(cache_flag=False, temperature=0.0, seed=None, **common)
    assert not is_cacheable(enabled=False, cache_flag=True, temperature=0.0, seed=None, max_temperature=0.3)


async def test_memory_cache_ttl_and_lru():
    t = [0.0]
    c = MemoryCache(max_entries=2, clock=lambda: t[0])
    await c.set("a", "1", ttl_s=10)
    await c.set("b", "2", ttl_s=10)
    await c.get("a")  # touch a -> b becomes LRU
    await c.set("c", "3", ttl_s=10)
    assert await c.get("b") is None and await c.get("a") == "1"
    t[0] = 11
    assert await c.get("a") is None


class BrokenBackend:
    backend = "broken"

    async def get(self, key):
        raise ConnectionError("redis down")

    async def set(self, key, value, ttl_s):
        raise ConnectionError("redis down")


async def test_cache_outage_degrades_to_miss():
    rc = ResponseCache(BrokenBackend(), ttl_s=10, max_response_bytes=1000)
    assert await rc.get("k") is None
    assert await rc.set("k", {"a": 1}) is False


async def test_oversized_response_not_cached():
    rc = ResponseCache(MemoryCache(), ttl_s=10, max_response_bytes=50)
    assert await rc.set("k", {"content": "x" * 100}) is False
    assert await rc.get("k") is None


class FlakyRedisClient:
    """Stands in for redis.asyncio: counts calls and fails while `down`."""

    def __init__(self):
        self.down = True
        self.calls = 0

    async def get(self, key):
        self.calls += 1
        if self.down:
            raise TimeoutError("redis timeout")
        return None

    async def set(self, key, value, ex=None):
        self.calls += 1
        if self.down:
            raise TimeoutError("redis timeout")

    async def incr(self, key):
        self.calls += 1
        if self.down:
            raise TimeoutError("redis timeout")
        return 1

    async def expire(self, key, ttl):
        pass

    async def ping(self):
        return not self.down


def make_redis_cache(t):
    from app.services.cache import CircuitBreaker, RedisCache
    rc = RedisCache.__new__(RedisCache)  # skip real connection setup
    rc.client = FlakyRedisClient()
    rc.breaker = CircuitBreaker("redis", cooldown_s=10, clock=lambda: t[0])
    return rc


async def test_circuit_breaker_skips_redis_after_failure():
    t = [0.0]
    backend = make_redis_cache(t)
    cache = ResponseCache(backend, ttl_s=10, max_response_bytes=1000)
    assert await cache.get("k") is None          # real attempt fails -> circuit opens
    assert backend.client.calls == 1
    for _ in range(5):                             # while open: no Redis calls at all
        assert await cache.get("k") is None
        assert await cache.set("k", {"a": 1}) is False
    assert backend.client.calls == 1
    t[0] = 11                                      # cooldown over -> tries Redis again
    backend.client.down = False
    assert await cache.get("k") is None
    assert backend.client.calls == 2 and not backend.breaker.is_open


async def test_rate_limiter_shares_breaker_and_falls_back_to_memory():
    from app.services.rate_limit import RateLimiter
    t = [0.0]
    backend = make_redis_cache(t)
    rl = RateLimiter(100, redis_client=backend.client, breaker=backend.breaker, clock=lambda: 120.0)
    await rl.check("k")                            # Redis fails -> trips shared breaker, counts in memory
    calls = backend.client.calls
    await rl.check("k")
    await ResponseCache(backend, 10, 1000).get("x")  # cache also skips Redis now
    assert backend.client.calls == calls
    assert rl._counts[("k", 2)] == 2
