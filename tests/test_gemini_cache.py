import asyncio
from typing import ClassVar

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


class _Scripted:
    """Fake client returning queued (status, body) responses and recording model URLs."""

    queue: ClassVar[list] = []
    urls: ClassVar[list] = []

    def __init__(self, *a, **k):
        pass

    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        return False

    async def post(self, url, json, headers):
        type(self).urls.append(url)
        status, body = type(self).queue.pop(0)
        resp = _Resp()
        resp.status_code = status
        resp.json = lambda: body
        return resp


def _run_scripted(monkeypatch, responses, model="gemini-2.5-flash"):
    _Scripted.queue, _Scripted.urls = list(responses), []
    monkeypatch.setattr(gemini.httpx, "AsyncClient", _Scripted)
    return asyncio.run(gemini.generate("s", "p", make_settings(gemini_api_key="k", gemini_model=model)))


OK_BODY = {"candidates": [{"content": {"parts": [{"text": "Fine."}]}}]}


def test_retired_model_falls_back_to_latest_flash(monkeypatch):
    assert _run_scripted(monkeypatch, [(404, {}), (200, OK_BODY)]) == "Fine."
    assert "gemini-2.5-flash" in _Scripted.urls[0]
    assert gemini.FALLBACK_MODELS[0] in _Scripted.urls[1]


def test_overloaded_models_are_skipped_until_one_answers(monkeypatch):
    assert _run_scripted(monkeypatch, [(503, {}), (429, {}), (200, OK_BODY)]) == "Fine."
    assert len(_Scripted.urls) == 3


def test_gives_up_after_last_model(monkeypatch):
    assert _run_scripted(monkeypatch, [(503, {}), (503, {}), (503, {})]) is None


def test_no_duplicate_model_in_chain(monkeypatch):
    assert _run_scripted(monkeypatch, [(404, {}), (404, {})], model=gemini.FALLBACK_MODELS[0]) is None
    assert len(_Scripted.urls) == 2


def test_timeout_moves_to_next_model(monkeypatch):
    calls = []

    class Client(_Scripted):
        async def post(self, url, json, headers):
            calls.append(url)
            if len(calls) == 1:
                raise gemini.httpx.ReadTimeout("slow")
            return await super().post(url, json, headers)

    _Scripted.queue, _Scripted.urls = [(200, OK_BODY)], []
    monkeypatch.setattr(gemini.httpx, "AsyncClient", Client)
    assert asyncio.run(gemini.generate("s", "p", make_settings(gemini_api_key="k"))) == "Fine."
    assert len(calls) == 2


def test_timeout_on_last_model_gives_up(monkeypatch):
    class Client(_Scripted):
        async def post(self, url, json, headers):
            raise gemini.httpx.ReadTimeout("slow")

    monkeypatch.setattr(gemini.httpx, "AsyncClient", Client)
    assert asyncio.run(gemini.generate("s", "p", make_settings(gemini_api_key="k"))) is None


def test_error_status_is_logged_without_secrets(monkeypatch, caplog):
    body = {"error": {"status": "PERMISSION_DENIED", "message": "secret details"}}
    with caplog.at_level("WARNING"):
        assert _run_scripted(monkeypatch, [(403, body)]) is None
    assert "HTTP 403 PERMISSION_DENIED" in caplog.text
    assert len(_Scripted.urls) == 1  # a bad key is not retried on other models
    assert "secret details" not in caplog.text and "k" not in caplog.records[-1].args


def test_thinking_only_answer_reports_finish_reason(monkeypatch, caplog):
    body = {"candidates": [{"content": {"role": "model"}, "finishReason": "MAX_TOKENS"}]}
    with caplog.at_level("WARNING"):
        assert _run_scripted(monkeypatch, [(200, body)]) is None
    assert "MAX_TOKENS" in caplog.text


def test_output_budget_leaves_room_for_thinking():
    assert gemini.build_payload("s", "p")["generationConfig"]["maxOutputTokens"] >= 2048
