import httpx
import pytest

from app.core.errors import PlatformError
from app.providers.registry import ModelConfig, ProviderConfig, Registry
from app.routing.router import estimate_tokens, plan_route
from app.services.health import HealthTracker


def model(id, alias, provider="p1", priority=0, enabled=True, ctx=None):
    return ModelConfig(id=id, display_name=id, alias=alias, provider_id=provider, provider_model="m",
                       enabled=enabled, priority=priority, timeout_s=10, max_retries=0, context_limit=ctx)


def provider(id, enabled=True):
    return ProviderConfig(id=id, name=id, type="mock", base_url="", api_key_env=None, max_concurrency=1,
                          enabled=enabled)


@pytest.fixture
def registry():
    r = Registry(httpx.AsyncClient())
    r.apply(
        [provider("p1"), provider("p2"), provider("p-off", enabled=False)],
        [
            model("a-high", "a", "p1", priority=10, ctx=1000),
            model("a-low", "a", "p2", priority=1, ctx=100_000),
            model("b-only", "b", "p1"),
            model("c-disabled", "c", "p1", enabled=False),
            model("d-provider-off", "d", "p-off"),
        ],
    )
    return r


def test_explicit_alias_picks_highest_priority(registry):
    plan = plan_route(registry, HealthTracker(), "a", "b", 10)
    assert plan.primary.id == "a-high"
    assert [m.id for m in plan.candidates] == ["a-high", "a-low"]
    assert "primary=a-high" in plan.reason


def test_default_alias_used_when_none_given(registry):
    plan = plan_route(registry, HealthTracker(), None, "b", 10)
    assert plan.resolved_alias == "b"
    assert "(default)" in plan.reason


def test_unknown_alias_is_404(registry):
    with pytest.raises(PlatformError) as e:
        plan_route(registry, HealthTracker(), "nope", "b", 10)
    assert e.value.status_code == 404


@pytest.mark.parametrize("alias", ["c", "d"])
def test_disabled_model_or_provider_is_503(registry, alias):
    with pytest.raises(PlatformError) as e:
        plan_route(registry, HealthTracker(), alias, "b", 10)
    assert e.value.status_code == 503 and e.value.code == "model_unavailable"


def test_unhealthy_primary_goes_last_when_fallback_allowed(registry):
    h = HealthTracker(cooldown_s=60)
    h.mark_failure("p1", "connection")
    plan = plan_route(registry, h, "a", "b", 10)
    assert [m.id for m in plan.candidates] == ["a-low", "a-high"]
    assert plan.primary.id == "a-high"  # configured primary is unchanged
    assert "unhealthy" in plan.reason


def test_fallback_disabled_only_tries_primary(registry):
    h = HealthTracker(cooldown_s=60)
    h.mark_failure("p1", "connection")
    plan = plan_route(registry, h, "a", "b", 10, allow_fallback=False)
    assert [m.id for m in plan.candidates] == ["a-high"]


def test_context_limit_excludes_small_models(registry):
    plan = plan_route(registry, HealthTracker(), "a", "b", 5000)
    assert [m.id for m in plan.candidates] == ["a-low"]
    assert "context-excluded" in plan.reason


def test_context_limit_exceeded_everywhere_is_400(registry):
    with pytest.raises(PlatformError) as e:
        plan_route(registry, HealthTracker(), "a", "b", 1_000_000)
    assert e.value.code == "context_length_exceeded" and e.value.status_code == 400


def test_health_cooldown_makes_provider_eligible_again():
    t = [0.0]
    h = HealthTracker(cooldown_s=30, clock=lambda: t[0])
    h.mark_failure("p1", "x")
    assert not h.is_healthy("p1")
    t[0] = 31
    assert h.is_healthy("p1")


def test_estimate_tokens_counts_output_budget():
    msgs = [{"role": "user", "content": "x" * 400}]
    assert estimate_tokens(msgs, 100) == 100 + 4 + 100


def test_provider_secret_read_from_env_file(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text("# comment\nMY_PROVIDER_KEY=from-file\n")
    monkeypatch.delenv("MY_PROVIDER_KEY", raising=False)
    r = Registry(httpx.AsyncClient(), env_file=str(env))
    hosted = ProviderConfig(id="h", name="h", type="openai_compatible", base_url="http://x/v1",
                            api_key_env="MY_PROVIDER_KEY", max_concurrency=1, enabled=True)
    r.apply([hosted], [])
    assert r.adapter("h").api_key == "from-file"
    monkeypatch.setenv("MY_PROVIDER_KEY", "from-process")  # real environment wins
    r.apply([hosted], [])
    assert r.adapter("h").api_key == "from-process"
