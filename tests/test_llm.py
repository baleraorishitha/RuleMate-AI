"""Checks how AI services are chosen and how failures are handled. Offline: no key is used."""
import json

import httpx
import pytest

import llm
from llm import BackendError

GOOD = {"evidence_status": "supported", "answer": "ok", "citations": [{"passage_id": "P1", "quote": "words"}]}


@pytest.fixture(autouse=True)
def fresh(monkeypatch):
    llm._refused.clear()
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)
    monkeypatch.setattr(llm, "gemini_api_key", lambda: "")
    monkeypatch.setattr(llm, "groq_api_key", lambda: "groq-test")


def groq_replies(monkeypatch, *replies):
    calls, queue = [], list(replies)

    def post(url, json=None, headers=None, timeout=None):
        calls.append(json)
        code, content, extra = (queue.pop(0) if len(queue) > 1 else queue[0])
        body = {"choices": [{"message": {"content": content}}]}
        return httpx.Response(code, json=body, headers=extra)
    monkeypatch.setattr(llm.httpx, "post", post)
    return calls


def test_no_keys(monkeypatch):
    monkeypatch.setattr(llm, "groq_api_key", lambda: "")
    with pytest.raises(BackendError) as err:
        llm.generate("s", "p")
    assert err.value.kind == "no_key"


def test_groq_answers_in_strict_json(monkeypatch):
    calls = groq_replies(monkeypatch, (200, json.dumps(GOOD), {}))
    assert llm.generate("system", "prompt").answer == "ok"
    schema = calls[0]["response_format"]["json_schema"]
    assert schema["strict"] is True and schema["schema"]["additionalProperties"] is False
    assert [m["content"] for m in calls[0]["messages"]] == ["system", "prompt"]


def test_groq_moves_to_the_next_model_when_one_is_busy(monkeypatch):
    calls = groq_replies(monkeypatch, (429, "", {"retry-after": "30"}), (200, json.dumps(GOOD), {}))
    assert llm.generate("s", "p").answer == "ok"
    assert calls[0]["model"] != calls[1]["model"]


def test_daily_limit_does_not_hang(monkeypatch):
    calls = groq_replies(monkeypatch, (429, "", {"retry-after": "9000"}))
    with pytest.raises(BackendError) as err:
        llm.generate("s", "p")
    assert err.value.kind == "quota" and len(calls) == len(llm.groq_models())


def test_unreadable_answer_is_an_error_not_a_guess(monkeypatch):
    groq_replies(monkeypatch, (200, "not json", {}))
    with pytest.raises(BackendError) as err:
        llm.generate("s", "p")
    assert err.value.kind == "api"


def test_wrong_groq_key(monkeypatch):
    groq_replies(monkeypatch, (401, "", {}))
    with pytest.raises(BackendError) as err:
        llm.generate("s", "p")
    assert err.value.kind == "bad_key" and "Groq" in str(err.value)


def test_gemini_without_free_tier_falls_back_to_groq(monkeypatch):
    from google.genai import errors
    attempts = []

    class Client:
        class models:
            @staticmethod
            def generate_content(**_):
                attempts.append(1)
                raise errors.APIError(403, {"error": {"code": 403, "status": "PERMISSION_DENIED", "message":
                                      "The Gemini API free tier is not available for this project. Please set up billing."}})
    monkeypatch.setattr(llm, "gemini_api_key", lambda: "gemini-test")
    monkeypatch.setattr(llm, "_gemini_client", lambda key: Client)
    groq_replies(monkeypatch, (200, json.dumps(GOOD), {}))
    assert llm.generate("s", "p").answer == "ok"
    assert llm.generate("s", "p").answer == "ok"
    assert len(attempts) == 1                      # the refused key is not retried for every question

    monkeypatch.setattr(llm, "groq_api_key", lambda: "")
    with pytest.raises(BackendError) as err:
        llm.generate("s", "p")
    assert err.value.kind == "no_free_tier" and "valid" in str(err.value)


def test_waits_out_a_per_minute_limit_more_than_once(monkeypatch):
    busy = (429, "", {"retry-after": "12"})
    models = len(llm.groq_models())
    calls = groq_replies(monkeypatch, *[busy] * (2 * models), (200, json.dumps(GOOD), {}))
    assert llm.generate("s", "p").answer == "ok"
    assert len(calls) == 2 * models + 1


def test_waiting_has_a_total_limit(monkeypatch):
    pauses = []
    monkeypatch.setattr(llm.time, "sleep", pauses.append)
    groq_replies(monkeypatch, (429, "", {"retry-after": "12"}))
    with pytest.raises(BackendError):
        llm.generate("s", "p")
    assert 0 < sum(pauses) <= llm.MAX_WAIT


def test_waits_briefly_for_the_best_model(monkeypatch):
    calls = groq_replies(monkeypatch, (429, "", {"retry-after": "3"}), (200, json.dumps(GOOD), {}))
    assert llm.generate("s", "p").answer == "ok"
    assert calls[0]["model"] == calls[1]["model"] == llm.groq_models()[0]
