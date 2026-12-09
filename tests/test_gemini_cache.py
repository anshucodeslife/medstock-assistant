import asyncio
from collections.abc import Callable
from typing import Any, ClassVar

import httpx
import pytest

from app import gemini
from tests.conftest import make_settings


class _Resp:
    def __init__(self, status_code: int = 200, body: dict[str, Any] | None = None) -> None:
        self.status_code = status_code
        self._body: dict[str, Any] = (
            body if body is not None else {"candidates": [{"content": {"parts": [{"text": "Order ORS."}]}}]}
        )

    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict[str, Any]:
        return self._body


class _CountingClient:
    calls: ClassVar[int] = 0

    def __init__(self, *a: object, **k: object) -> None:
        pass

    async def __aenter__(self) -> "_CountingClient":
        return self

    async def __aexit__(self, *a: object) -> bool:
        return False

    async def post(self, url: str, json: dict[str, Any], headers: dict[str, str]) -> _Resp:
        type(self).calls += 1
        assert json["safetySettings"], "safety settings must be sent"
        return _Resp()


def test_identical_prompts_hit_the_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    _CountingClient.calls = 0
    monkeypatch.setattr(httpx, "AsyncClient", _CountingClient)
    s = make_settings(gemini_api_key="k")
    assert asyncio.run(gemini.generate("sys", "facts A", s)) == "Order ORS."
    assert asyncio.run(gemini.generate("sys", "facts A", s)) == "Order ORS."
    assert _CountingClient.calls == 1
    asyncio.run(gemini.generate("sys", "facts B", s))  # new stock facts -> new key
    assert _CountingClient.calls == 2


def test_empty_answer_is_not_cached(monkeypatch: pytest.MonkeyPatch) -> None:
    class Empty(_Resp):
        def json(self) -> dict[str, Any]:
            return {"candidates": [{"content": {"parts": [{"text": "  "}]}}]}

    class Client(_CountingClient):
        async def post(self, url: str, json: dict[str, Any], headers: dict[str, str]) -> _Resp:
            return Empty()

    monkeypatch.setattr(httpx, "AsyncClient", Client)
    assert asyncio.run(gemini.generate("s", "p", make_settings(gemini_api_key="k"))) is None
    assert len(gemini._cache) == 0


def test_ttl_cache_expiry_and_eviction() -> None:
    cache = gemini.TTLCache(maxsize=2, ttl=10)
    cache.set("a", "1", now=0)
    cache.set("b", "2", now=0)
    assert cache.get("a", now=5) == "1"  # refreshes "a" as most recent
    cache.set("c", "3", now=5)  # evicts least recently used "b"
    assert cache.get("b", now=5) is None
    assert cache.get("a", now=20) is None  # expired
    assert cache.get("c", now=6) == "3"


def test_cache_key_depends_on_model_and_prompt() -> None:
    assert gemini.cache_key("m1", "s", "p") != gemini.cache_key("m2", "s", "p")
    assert gemini.cache_key("m", "s", "p1") != gemini.cache_key("m", "s", "p2")
    assert gemini.cache_key("m", "s", "p") == gemini.cache_key("m", "s", "p")


class _Scripted:
    """Fake client returning queued (status, body) responses and recording model URLs."""

    queue: ClassVar[list[tuple[int, dict[str, Any]]]] = []
    urls: ClassVar[list[str]] = []

    def __init__(self, *a: object, **k: object) -> None:
        pass

    async def __aenter__(self) -> "_Scripted":
        return self

    async def __aexit__(self, *a: object) -> bool:
        return False

    async def post(self, url: str, json: dict[str, Any], headers: dict[str, str]) -> _Resp:
        type(self).urls.append(url)
        status, body = type(self).queue.pop(0)
        resp = _Resp()
        resp.status_code = status
        resp._body = body
        return resp


def _run_scripted(
    monkeypatch: pytest.MonkeyPatch,
    responses: list[tuple[int, dict[str, Any]]],
    model: str = "gemini-2.5-flash",
) -> str | None:
    _Scripted.queue, _Scripted.urls = list(responses), []
    monkeypatch.setattr(httpx, "AsyncClient", _Scripted)
    return asyncio.run(gemini.generate("s", "p", make_settings(gemini_api_key="k", gemini_model=model)))


OK_BODY: dict[str, Any] = {"candidates": [{"content": {"parts": [{"text": "Fine."}]}}]}


def test_retired_model_falls_back_to_latest_flash(monkeypatch: pytest.MonkeyPatch) -> None:
    assert _run_scripted(monkeypatch, [(404, {}), (200, OK_BODY)]) == "Fine."
    assert "gemini-2.5-flash" in _Scripted.urls[0]
    assert gemini.FALLBACK_MODELS[0] in _Scripted.urls[1]


def test_overloaded_models_are_skipped_until_one_answers(monkeypatch: pytest.MonkeyPatch) -> None:
    assert _run_scripted(monkeypatch, [(503, {}), (429, {}), (200, OK_BODY)]) == "Fine."
    assert len(_Scripted.urls) == 3


def test_gives_up_after_last_model(monkeypatch: pytest.MonkeyPatch) -> None:
    assert _run_scripted(monkeypatch, [(503, {}), (503, {}), (503, {})]) is None


def test_no_duplicate_model_in_chain(monkeypatch: pytest.MonkeyPatch) -> None:
    assert _run_scripted(monkeypatch, [(404, {}), (404, {})], model=gemini.FALLBACK_MODELS[0]) is None
    assert len(_Scripted.urls) == 2


def test_timeout_moves_to_next_model(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []

    class Client(_Scripted):
        async def post(self, url: str, json: dict[str, Any], headers: dict[str, str]) -> _Resp:
            calls.append(url)
            if len(calls) == 1:
                raise httpx.ReadTimeout("slow")
            return await super().post(url, json, headers)

    _Scripted.queue, _Scripted.urls = [(200, OK_BODY)], []
    monkeypatch.setattr(httpx, "AsyncClient", Client)
    assert asyncio.run(gemini.generate("s", "p", make_settings(gemini_api_key="k"))) == "Fine."
    assert len(calls) == 2


def test_timeout_on_last_model_gives_up(monkeypatch: pytest.MonkeyPatch) -> None:
    class Client(_Scripted):
        async def post(self, url: str, json: dict[str, Any], headers: dict[str, str]) -> _Resp:
            raise httpx.ReadTimeout("slow")

    monkeypatch.setattr(httpx, "AsyncClient", Client)
    assert asyncio.run(gemini.generate("s", "p", make_settings(gemini_api_key="k"))) is None


def test_error_status_is_logged_without_secrets(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    body = {"error": {"status": "PERMISSION_DENIED", "message": "secret details"}}
    with caplog.at_level("WARNING"):
        assert _run_scripted(monkeypatch, [(403, body)]) is None
    assert "HTTP 403 PERMISSION_DENIED" in caplog.text
    assert len(_Scripted.urls) == 1  # a bad key is not retried on other models
    record_args = caplog.records[-1].args
    assert "secret details" not in caplog.text and (record_args is None or "k" not in record_args)


def test_thinking_only_answer_reports_finish_reason(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    body = {"candidates": [{"content": {"role": "model"}, "finishReason": "MAX_TOKENS"}]}
    with caplog.at_level("WARNING"):
        assert _run_scripted(monkeypatch, [(200, body)]) is None
    assert "MAX_TOKENS" in caplog.text


def test_output_budget_leaves_room_for_thinking() -> None:
    payload: dict[str, Any] = gemini.build_payload("s", "p")
    gen_cfg: dict[str, Any] = payload["generationConfig"]
    assert gen_cfg["maxOutputTokens"] >= 2048


def test_shared_client_used_directly_when_provided() -> None:
    class Shared(_CountingClient):
        calls: ClassVar[int] = 0

        async def post(self, url: str, json: dict[str, Any], headers: dict[str, str]) -> _Resp:
            return await super().post(url, json, headers)

    Shared.calls = 0
    shared: Any = Shared()
    assert asyncio.run(gemini.generate("s", "p", make_settings(gemini_api_key="k"), client=shared)) == "Order ORS."
    assert Shared.calls == 1


def test_run_fallback_chain_empty_when_no_models() -> None:
    dummy: Any = _CountingClient()
    fn: Callable[..., Any] = gemini._run_fallback_chain
    assert asyncio.run(fn(dummy, [], {}, {})) == ""
