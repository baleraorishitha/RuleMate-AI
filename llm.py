"""Talks to the AI services. Google Gemini is tried first, then Groq.

Whichever key is present in .env is used. If a service refuses or is busy,
the next one takes over, so one failing account does not stop the demo.
"""
import functools
import json
import time
from typing import Literal

import httpx
from pydantic import BaseModel, Field

from config import gemini_api_key, gemini_models, groq_api_key, groq_models

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
MAX_WAIT = 30            # longest total pause, in seconds, when a per-minute limit is reached
BEST_MODEL_WAIT = 8      # wait this long for the best Groq model before using a smaller one
RECHECK_AFTER = 300      # a refused key is skipped for this long, then tried again

last_model = ""          # the model that wrote the latest answer (for the evaluation report)
_refused = {}            # key -> (time, problem)


class BackendError(Exception):
    """A problem worth explaining to the user in plain words."""

    def __init__(self, kind: str, message: str, retry_after: float | None = None):
        super().__init__(message)
        self.kind = kind
        self.retry_after = retry_after


class Citation(BaseModel):
    passage_id: str = Field(description="Passage label, e.g. P3")
    quote: str = Field(description="Exact words copied from that passage which support the answer")


class ModelAnswer(BaseModel):
    evidence_status: Literal["supported", "partial", "insufficient"]
    answer: str
    citations: list[Citation]


def _object(**properties) -> dict:
    """A JSON object where every field is required, as Groq's strict mode demands."""
    return {"type": "object", "properties": properties, "required": list(properties), "additionalProperties": False}


ANSWER_SCHEMA = _object(
    evidence_status={"type": "string", "enum": ["supported", "partial", "insufficient"]},
    answer={"type": "string"},
    citations={"type": "array", "items": _object(
        passage_id={"type": "string", "description": "Passage label, e.g. P3"},
        quote={"type": "string", "description": "Exact words copied from that passage"})})


# --------------------------------------------------------------------- Gemini
@functools.lru_cache(maxsize=2)
def _gemini_client(key: str):
    from google import genai
    from google.genai import types
    return genai.Client(api_key=key, http_options=types.HttpOptions(timeout=60_000))


def ask_gemini(key: str, system: str, prompt: str) -> ModelAnswer:
    global last_model
    from google.genai import errors, types
    config = types.GenerateContentConfig(
        system_instruction=system, response_mime_type="application/json", response_schema=ModelAnswer)
    problem = BackendError("api", "Gemini did not respond.", 3)
    for model in gemini_models():
        try:
            response = _gemini_client(key).models.generate_content(model=model, contents=prompt, config=config)
            answer = ModelAnswer.model_validate_json(response.text or "")
            last_model = model
            return answer
        except errors.APIError as exc:
            code, text = exc.code, str(exc)
            if code == 403 and ("free tier" in text or "billing" in text):
                raise BackendError("no_free_tier", "Your Gemini key is valid, but Google does not offer the "
                                   "free tier for its project.") from exc
            if code in (401, 403) or "API key" in text or "API_KEY" in text:
                raise BackendError("bad_key", "Gemini rejected the API key. Check GEMINI_API_KEY in the .env file.") from exc
            if code == 429:
                problem = BackendError("quota", "The Gemini free limit was reached.", 20)
            elif code not in (400, 404) and problem.kind != "quota":
                problem = BackendError("api", f"Gemini is unavailable right now (error {code}).", 3)
        except ValueError:
            problem = BackendError("api", "Gemini returned an unreadable answer.", 1)
        except Exception:                         # network failures come in many types
            raise BackendError("network", "Could not reach Gemini. Check the internet connection.", 3)
    raise problem


# ----------------------------------------------------------------------- Groq
def _seconds(value: str | None) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 60.0


def ask_groq(key: str, system: str, prompt: str) -> ModelAnswer:
    global last_model
    problem = BackendError("api", "Groq did not respond.", 3)
    for model in groq_models():
        body = {
            "model": model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
            "max_completion_tokens": 3000,
            "temperature": 0.1,                       # steady, literal answers
            "response_format": {"type": "json_schema", "json_schema": {
                "name": "rule_answer", "strict": True, "schema": ANSWER_SCHEMA}},
        }
        if "gpt-oss-20b" in model:
            body["reasoning_effort"] = "low"      # it overthinks, and the free plan counts those tokens
        try:
            send = functools.partial(httpx.post, GROQ_URL, json=body,
                                     headers={"Authorization": f"Bearer {key}"}, timeout=60)
            response = send()
            if response.status_code == 429 and model == groq_models()[0]:
                wait = _seconds(response.headers.get("retry-after"))
                if wait <= BEST_MODEL_WAIT:
                    time.sleep(wait + 0.5)
                    response = send()
        except httpx.HTTPError as exc:
            raise BackendError("network", "Could not reach Groq. Check the internet connection.", 3) from exc
        code = response.status_code
        if code == 200:
            try:
                answer = ModelAnswer.model_validate(json.loads(response.json()["choices"][0]["message"]["content"]))
                last_model = model
                return answer
            except (ValueError, KeyError, IndexError, TypeError):
                problem = BackendError("api", "Groq returned an unreadable answer.", 1)
        elif code == 401:
            raise BackendError("bad_key", "Groq rejected the API key. Check GROQ_API_KEY in the .env file.")
        elif code == 429:
            wait = _seconds(response.headers.get("retry-after"))
            if problem.kind != "quota" or wait < problem.retry_after:
                problem = BackendError("quota", "The Groq free limit was reached.", wait)
        elif problem.kind != "quota":
            problem = BackendError("api", f"Groq is unavailable right now (error {code}).", 3)
    raise problem


# ----------------------------------------------------------- choosing a service
def generate(system: str, prompt: str) -> ModelAnswer:
    """Return a structured answer from the first service that works."""
    services = [(ask, key) for ask, key in ((ask_gemini, gemini_api_key()), (ask_groq, groq_api_key())) if key]
    if not services:
        raise BackendError("no_key", "No AI key found. Add GROQ_API_KEY or GEMINI_API_KEY to the .env file.")

    waited = 0.0
    while True:
        problems = []
        for ask, key in services:
            when, refusal = _refused.get(key, (0, None))
            if refusal and time.time() - when < RECHECK_AFTER:
                problems.append(refusal)
                continue
            try:
                return ask(key, system, prompt)
            except BackendError as exc:
                if exc.kind in ("bad_key", "no_free_tier"):
                    _refused[key] = (time.time(), exc)
                problems.append(exc)
        # Problems that pass by themselves are worth waiting for, up to MAX_WAIT in total.
        temporary = [p for p in problems if p.retry_after is not None]
        pause = min((p.retry_after for p in temporary), default=0) + 0.5
        if not temporary or waited + pause > MAX_WAIT:
            break
        time.sleep(pause)
        waited += pause
    shown = temporary or problems
    advice = " Please try again in a minute." if temporary else ""
    raise BackendError(shown[0].kind, " ".join(str(p) for p in shown) + advice)
