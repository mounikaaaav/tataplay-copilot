"""Reliable client for a chat-completion API (offline mock by default, real endpoint via LLM_MODE=live)."""
import os
import time

import mock_llm

MODEL = "openai/gpt-4o-mini"
BASE_DELAY = 0.05
MAX_RETRIES = 3
STATS = {"rate_limited_recovered": 0, "length_truncations": 0, "last_finish_reason": None}


class LLMError(RuntimeError):
    """Raised when the chat API returns a non-retryable error or retries are exhausted."""

    def __init__(self, status_code, message):
        super().__init__(f"LLM request failed with status {status_code}: {message}")
        self.status_code = status_code


def reset_stats():
    """Zero the client's counters (rate limits recovered, truncated replies)."""
    STATS.update(rate_limited_recovered=0, length_truncations=0, last_finish_reason=None)


def _send(url, headers, payload):
    """POST the payload to the mock, or to the real endpoint when LLM_MODE=live."""
    if os.environ.get("LLM_MODE", "").lower() == "live":
        import requests
        return requests.post(url, headers=headers, json=payload, timeout=60)
    return mock_llm.post(url, headers=headers, json=payload)


def call_llm_full(messages, temperature=0.0, max_tokens=300, url=None, api_key=None):
    """Call the chat API and return (text, finish_reason).

    Retries only on HTTP 429 (at most 3 retries, waiting BASE_DELAY * 2**n before retry n) and raises LLMError
    immediately for 400, 401, 404 and any other non-200 status. In live mode the URL and key come from the
    environment (LLM_URL, LLM_API_KEY); no key is ever stored in the code.
    """
    live = os.environ.get("LLM_MODE", "").lower() == "live"
    if live:
        url = url or os.environ.get("LLM_URL", mock_llm.URL)
        key = api_key if api_key is not None else os.environ.get("LLM_API_KEY", "")
        model = os.environ.get("LLM_MODEL", MODEL)
    else:
        url = url or mock_llm.URL
        key = api_key if api_key is not None else "mock-key"
        model = MODEL
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    payload = {"model": model, "messages": messages, "temperature": temperature, "max_tokens": max_tokens}

    for attempt in range(MAX_RETRIES + 1):
        resp = _send(url, headers, payload)
        if resp.status_code == 200:
            choice = resp.json()["choices"][0]
            finish = choice.get("finish_reason")
            STATS["last_finish_reason"] = finish
            if finish == "length":
                STATS["length_truncations"] += 1
                print(f"[llm_client] reply was cut off by max_tokens={max_tokens} (finish_reason=length)")
            return choice["message"]["content"], finish
        if resp.status_code == 429 and attempt < MAX_RETRIES:
            STATS["rate_limited_recovered"] += 1
            time.sleep(BASE_DELAY * 2 ** attempt)
            continue
        message = resp.json().get("error", {}).get("message", "") if resp.status_code != 200 else ""
        raise LLMError(resp.status_code, message)
    raise LLMError(429, "rate limit retries exhausted")


def call_llm(messages, temperature=0.0, max_tokens=300, url=None, api_key=None):
    """Call the chat API and return only the reply text (see call_llm_full for retry and error rules)."""
    return call_llm_full(messages, temperature, max_tokens, url, api_key)[0]
