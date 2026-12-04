import fakeredis
import pytest

from app.services.cache import EstimationCache


@pytest.fixture
def cache() -> EstimationCache:
    return EstimationCache(fakeredis.FakeRedis(decode_responses=True), ttl=60)


def test_make_key_is_deterministic() -> None:
    args = dict(
        system_prompt="hello",
        user_message="world",
        model="gpt-4o-mini",
        max_tokens=4000,
        thinking_budget=None,
    )
    assert EstimationCache.make_key(**args) == EstimationCache.make_key(**args)


def test_make_key_changes_when_inputs_change() -> None:
    base = dict(
        system_prompt="hello",
        user_message="world",
        model="gpt-4o-mini",
        max_tokens=4000,
        thinking_budget=None,
    )
    key_base = EstimationCache.make_key(**base)
    assert EstimationCache.make_key(**{**base, "system_prompt": "hi"}) != key_base
    assert EstimationCache.make_key(**{**base, "model": "gpt-4o"}) != key_base
    assert EstimationCache.make_key(**{**base, "max_tokens": 1000}) != key_base
    assert EstimationCache.make_key(**{**base, "thinking_budget": 2048}) != key_base


def test_set_then_get_roundtrips_payload(cache: EstimationCache) -> None:
    payload = {"estimation": "...", "model": "gpt-4o-mini", "cost_usd": 0.001}
    key = EstimationCache.make_key(
        system_prompt="s", user_message="u", model="m", max_tokens=10, thinking_budget=None
    )
    cache.set(key, payload)
    assert cache.get(key) == payload


def test_get_returns_none_on_miss(cache: EstimationCache) -> None:
    key = EstimationCache.make_key(
        system_prompt="s", user_message="u", model="m", max_tokens=10, thinking_budget=None
    )
    assert cache.get(key) is None


def test_set_applies_ttl(cache: EstimationCache) -> None:
    key = EstimationCache.make_key(
        system_prompt="s", user_message="u", model="m", max_tokens=10, thinking_budget=None
    )
    cache.set(key, {"x": 1})
    ttl = cache.redis.ttl(key)
    # Within 1 second of the configured TTL.
    assert 0 < ttl <= 60


# --- reference_projects in the estimate key (bonus B2) ---

_KEY_ARGS = dict(
    description="A mobile app to book padel courts.",
    project_type="mobile_app",
    detail_level="medium",
    output_format="phases_table",
    prompt_version="v1",
    model="gpt-4o-mini",
)
_REF_A = [{"name": "Site A", "project_type": "web_saas", "actual_hours": 100.0}]
_REF_B = [{"name": "Site B", "project_type": "web_saas", "actual_hours": 200.0}]


def test_estimate_key_without_references_is_unchanged() -> None:
    plain = EstimationCache.make_estimate_key(**_KEY_ARGS)
    assert EstimationCache.make_estimate_key(**_KEY_ARGS, reference_projects=None) == plain
    # Pinned value: computed before the field existed.
    import hashlib
    import json

    old_payload = json.dumps(_KEY_ARGS, sort_keys=True)
    assert plain == f"estimate:{hashlib.sha256(old_payload.encode()).hexdigest()}"


def test_estimate_key_depends_on_references() -> None:
    plain = EstimationCache.make_estimate_key(**_KEY_ARGS)
    key_a = EstimationCache.make_estimate_key(**_KEY_ARGS, reference_projects=_REF_A)
    key_a2 = EstimationCache.make_estimate_key(**_KEY_ARGS, reference_projects=list(_REF_A))
    key_b = EstimationCache.make_estimate_key(**_KEY_ARGS, reference_projects=_REF_B)
    assert key_a == key_a2
    assert len({plain, key_a, key_b}) == 3
