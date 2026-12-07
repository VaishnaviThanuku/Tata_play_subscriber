# Task 1: one reliable call_llm function; the offline mock by default, LLM_MODE=live for a real endpoint
import logging
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
import mock_llm  # noqa: E402

MODEL = "openai/gpt-4o-mini"
BASE_DELAY = 0.05
MAX_RETRIES = 3
NO_RETRY = {400: "bad request", 401: "unauthorised (missing or invalid key)", 404: "wrong URL (not found)"}
MOCK_KEY = "offline-mock"  # accepted by the mock, not a credential

log = logging.getLogger("llm_client")

STATS = {"posts": 0, "rate_limited": 0, "recovered": 0, "length": 0}
LAST = {"finish_reason": None, "attempts": 0}


class LLMError(RuntimeError):
    """A request the API refused; status is the HTTP status code."""

    def __init__(self, status, message):
        """Keep the status code and build a readable message."""
        super().__init__(f"LLM request failed with HTTP {status}: {message}")
        self.status = status


def reset_stats():
    """Set every counter back to 0."""
    for k in STATS:
        STATS[k] = 0
    LAST.update(finish_reason=None, attempts=0)


def is_live():
    """True when LLM_MODE is 'live'."""
    return os.environ.get("LLM_MODE", "").strip().lower() == "live"


def endpoint():
    """LLM_URL in live mode, otherwise the mock's URL."""
    return os.environ.get("LLM_URL", mock_llm.URL) if is_live() else mock_llm.URL


def build_headers():
    """Authorization and Content-Type headers; the live key comes from LLM_API_KEY."""
    if is_live():
        key = os.environ.get("LLM_API_KEY", "")
        if not key:
            raise LLMError(401, "LLM_MODE=live but the environment variable LLM_API_KEY is not set")
    else:
        key = MOCK_KEY
    return {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}


def build_payload(messages, temperature=0.0, max_tokens=300):
    """The JSON body of a chat-completion request."""
    return {"model": os.environ.get("LLM_MODEL", MODEL) if is_live() else MODEL,
            "messages": messages, "temperature": temperature, "max_tokens": max_tokens}


def _post(url, headers, payload):
    """Send one request (requests.post live, mock_llm.post otherwise) and count it."""
    STATS["posts"] += 1
    if is_live():
        import requests
        return requests.post(url, headers=headers, json=payload, timeout=60)
    return mock_llm.post(url, headers=headers, json=payload)


def call_llm(messages, temperature=0.0, max_tokens=300, *, url=None, headers=None):
    """Return the reply text on 200; retry only 429 with backoff; raise LLMError on anything else."""
    url = url or endpoint()
    headers = build_headers() if headers is None else headers
    payload = build_payload(messages, temperature, max_tokens)

    for attempt in range(MAX_RETRIES + 1):
        resp = _post(url, headers, payload)
        if resp.status_code == 200:
            choice = resp.json()["choices"][0]
            LAST.update(finish_reason=choice.get("finish_reason"), attempts=attempt + 1)
            if attempt:
                STATS["recovered"] += 1
            if choice.get("finish_reason") == "length":
                STATS["length"] += 1
                log.warning("reply cut off at max_tokens=%s (finish_reason='length')", max_tokens)
            return choice["message"]["content"]
        if resp.status_code == 429:
            STATS["rate_limited"] += 1
            if attempt == MAX_RETRIES:
                raise LLMError(429, f"still rate limited after {MAX_RETRIES} retries")
            time.sleep(BASE_DELAY * 2 ** attempt)
            continue
        reason = NO_RETRY.get(resp.status_code, "unexpected status")
        try:
            detail = resp.json().get("error", {}).get("message", "")
        except ValueError:
            detail = resp.text[:200]
        raise LLMError(resp.status_code, f"{reason} - {detail}")
    raise AssertionError("unreachable")
