"""OpenAI-compatible LLM client wrapping OpenClaw gateway."""

from __future__ import annotations

import json
import logging
import time
from typing import Any

from openai import APIError, APITimeoutError, OpenAI, RateLimitError

from quant_agent.config import settings

log = logging.getLogger(__name__)

MAX_RETRIES = 5
RETRY_BASE_DELAY = 10  # seconds


def _client() -> OpenAI:
    return OpenAI(
        base_url=settings.openclaw_base_url,
        api_key=settings.openclaw_gateway_token,
        timeout=settings.openclaw_timeout_secs,
    )


def chat(
    messages: list[dict[str, str]],
    *,
    temperature: float = 0.2,
    max_tokens: int = 4096,
    model: str | None = None,
) -> str:
    """Send a chat completion request with automatic retry on transient errors."""
    client = _client()

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            resp = client.chat.completions.create(
                model=model or settings.openclaw_model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            content = resp.choices[0].message.content or ""

            # Check for rate limit messages embedded in content
            if "rate limit" in content.lower() and len(content) < 200:
                if attempt < MAX_RETRIES:
                    delay = RETRY_BASE_DELAY * attempt
                    log.warning("Rate limit in response body (attempt %d/%d), retrying in %ds...",
                                attempt, MAX_RETRIES, delay)
                    time.sleep(delay)
                    continue
                raise RuntimeError(f"Rate limited after {MAX_RETRIES} attempts: {content}")

            log.debug("LLM response (%d chars): %s…", len(content), content[:200])
            return content

        except (RateLimitError, APITimeoutError) as e:
            if attempt < MAX_RETRIES:
                delay = RETRY_BASE_DELAY * attempt
                log.warning("%s (attempt %d/%d), retrying in %ds...",
                            type(e).__name__, attempt, MAX_RETRIES, delay)
                time.sleep(delay)
            else:
                raise
        except APIError as e:
            if e.status_code and e.status_code >= 500 and attempt < MAX_RETRIES:
                delay = RETRY_BASE_DELAY * attempt
                log.warning("Server error %s (attempt %d/%d), retrying in %ds...",
                            e.status_code, attempt, MAX_RETRIES, delay)
                time.sleep(delay)
            else:
                raise

    raise RuntimeError("Exhausted all retry attempts")


def chat_json(
    messages: list[dict[str, str]],
    *,
    temperature: float = 0.1,
    max_tokens: int = 4096,
) -> dict[str, Any]:
    """Chat expecting a JSON response. Extracts JSON from markdown fences if needed."""
    raw = chat(messages, temperature=temperature, max_tokens=max_tokens)
    # Strip markdown code fences
    text = raw.strip()
    if text.startswith("```"):
        lines = text.split("\n")
        lines = [ln for ln in lines if not ln.strip().startswith("```")]
        text = "\n".join(lines)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # Try to find JSON object in the text
        start = text.find("{")
        end = text.rfind("}") + 1
        if start >= 0 and end > start:
            return json.loads(text[start:end])
        raise ValueError(f"Could not parse JSON from LLM response:\n{raw[:500]}")
