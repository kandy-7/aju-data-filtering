"""Groq API client for translating natural language instructions into structured plans."""

from __future__ import annotations

import json
import re
from typing import Any

from groq import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    BadRequestError,
    Groq,
    RateLimitError,
)

from config import (
    LLM_MAX_TOKENS,
    LLM_TEMPERATURE,
    LLM_TIMEOUT_SECONDS,
    get_groq_api_key,
    get_groq_model,
)


class GroqClientError(Exception):
    """Raised when Groq API communication or response parsing fails."""


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    """Parse a JSON object from raw model output, stripping optional code fences."""
    cleaned = raw_text.strip()
    if not cleaned:
        raise GroqClientError("Model returned an empty response.")

    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL | re.IGNORECASE)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        first_brace = cleaned.find("{")
        last_brace = cleaned.rfind("}")
        if first_brace != -1 and last_brace > first_brace:
            try:
                parsed = json.loads(cleaned[first_brace : last_brace + 1])
            except json.JSONDecodeError as exc:
                raise GroqClientError(
                    f"Model returned invalid JSON. Raw output could not be parsed: {exc}"
                ) from exc
        else:
            raise GroqClientError("Model response did not contain a valid JSON object.")

    if not isinstance(parsed, dict):
        raise GroqClientError("Model JSON response must be a JSON object at the top level.")
    return parsed


def generate_operation_plan(
    messages: list[dict[str, str]],
    api_key: str | None = None,
    model: str | None = None,
) -> tuple[dict[str, Any], str]:
    """Send messages to Groq API and return the parsed JSON plan and raw text."""
    resolved_key = (api_key if api_key is not None else get_groq_api_key()).strip()
    resolved_model = (model if model is not None else get_groq_model()).strip()

    if not resolved_key or resolved_key == "your_api_key_here":
        raise GroqClientError(
            "Groq API key is missing or still set to the placeholder value. "
            "Please configure GROQ_API_KEY in your .env file."
        )

    client = Groq(api_key=resolved_key, timeout=LLM_TIMEOUT_SECONDS)

    try:
        response = client.chat.completions.create(
            model=resolved_model,
            messages=messages,
            temperature=LLM_TEMPERATURE,
            max_tokens=LLM_MAX_TOKENS,
            response_format={"type": "json_object"},
        )
    except AuthenticationError as exc:
        raise GroqClientError(
            "Invalid Groq API key. Please verify GROQ_API_KEY in your .env file."
        ) from exc
    except RateLimitError as exc:
        raise GroqClientError(
            "Groq API rate limit exceeded. Please wait a moment and retry."
        ) from exc
    except APITimeoutError as exc:
        raise GroqClientError(
            "Groq API request timed out. Please check your connection and retry."
        ) from exc
    except APIConnectionError as exc:
        raise GroqClientError(
            "Network error while connecting to Groq API. Check your internet connection and retry."
        ) from exc
    except BadRequestError as exc:
        raise GroqClientError(f"Groq API rejected the request: {exc}") from exc
    except APIStatusError as exc:
        raise GroqClientError(
            f"Groq API returned status {exc.status_code}: {exc.message}"
        ) from exc
    except Exception as exc:
        raise GroqClientError(f"Unexpected Groq API error: {exc}") from exc

    if not response.choices:
        raise GroqClientError("Groq API returned no completion choices.")

    raw_content = response.choices[0].message.content or ""
    parsed_plan = _extract_json_object(raw_content)
    return parsed_plan, raw_content
