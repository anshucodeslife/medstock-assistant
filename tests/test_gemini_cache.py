import asyncio

from app import gemini
from tests.conftest import make_settings


class _CountingClient:
    calls = 0

    def __init__(self, *a, **k):
        pass

    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        return False

    async def post(self, url, json, headers):
        type(self).calls += 1
        assert json["safetySettings"], "safety settings must be sent"
        return _Resp()


class _Resp:
    status_code = 200

    def raise_for_status(self):
        return None

    def json(self):
        return {"candidates": [{"content": {"parts": [{"text": "Order ORS."}]}}]}


def test_identical_prompts_hit_the_cache(monkeypatch):
    _CountingClient.calls = 0
    monkeypatch.setattr(gemini.httpx, "AsyncClient", _CountingClient)
    s = make_settings(gemini_api_key="k")
    assert asyncio.run(gemini.generate("sys", "facts A", s)) == "Order ORS."
    assert asyncio.run(gemini.generate("sys", "facts A", s)) == "Order ORS."
    assert _CountingClient.calls == 1
    asyncio.run(gemini.generate("sys", "facts B", s))  # new stock facts -> new key
    assert _CountingClient.calls == 2


def test_empty_answer_is_not_cached(monkeypatch):
    class Empty(_Resp):
        def json(self):
            return {"candidates": [{"content": {"parts": [{"text": "  "}]}}]}

    class Client(_CountingClient):
        async def post(self, url, json, headers):
            return Empty()

    monkeypatch.setattr(gemini.httpx, "AsyncClient", Client)
    assert asyncio.run(gemini.generate("s", "p", make_settings(gemini_api_key="k"))) is None
    assert len(gemini._cache) == 0


def test_ttl_cache_expiry_and_eviction():
    cache = gemini.TTLCache(maxsize=2, ttl=10)
    cache.set("a", "1", now=0)
    cache.set("b", "2", now=0)
    assert cache.get("a", now=5) == "1"  # refreshes "a" as most recent
    cache.set("c", "3", now=5)  # evicts least recently used "b"
    assert cache.get("b", now=5) is None
    assert cache.get("a", now=20) is None  # expired
    assert cache.get("c", now=6) == "3"


def test_cache_key_depends_on_model_and_prompt():
    assert gemini.cache_key("m1", "s", "p") != gemini.cache_key("m2", "s", "p")
    assert gemini.cache_key("m", "s", "p1") != gemini.cache_key("m", "s", "p2")
    assert gemini.cache_key("m", "s", "p") == gemini.cache_key("m", "s", "p")
