"""Real-time Groq REST API client with JSON extraction and exponential backoff."""
import json
import re
import time
from typing import Any, Dict, List, Optional
import requests

GROQ_CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"

DEFAULT_GROQ_MODELS = [
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant",
    "mixtral-8x7b-32768",
]


class GroqAPIError(Exception):
    """Raised when the Groq API returns a non-recoverable error."""


def extract_json_object(raw_text: str) -> Dict[str, Any]:
    """Parse JSON safely from LLM text, stripping markdown code fences or prose."""
    if not isinstance(raw_text, str) or not raw_text.strip():
        raise ValueError("LLM returned empty response.")

    cleaned = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", cleaned, re.IGNORECASE)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
        return {"items": parsed}
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            parsed = json.loads(cleaned[start : end + 1])
            if isinstance(parsed, dict):
                return parsed
            return {"items": parsed}
        raise


class GroqClient:
    """Lightweight, Python 3.8-compatible Groq Chat Completions client."""

    def __init__(
        self,
        api_key: str,
        model: str = "llama-3.3-70b-versatile",
        timeout: int = 30,
        max_retries: int = 3,
    ) -> None:
        self.api_key = (api_key or "").strip()
        self.model = model
        self.timeout = timeout
        self.max_retries = max_retries
        self.session = requests.Session()

    def is_configured(self) -> bool:
        return bool(self.api_key)

    def chat_completion(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.1,
        max_tokens: int = 700,
        json_mode: bool = True,
    ) -> Dict[str, Any]:
        """Call Groq Chat Completions endpoint in real time with retry on 429/5xx."""
        if not self.api_key:
            raise GroqAPIError("Missing Groq API key.")

        headers = {
            "Authorization": "Bearer {}".format(self.api_key),
            "Content-Type": "application/json",
        }
        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        last_error: Optional[Exception] = None
        for attempt in range(self.max_retries):
            t0 = time.perf_counter()
            try:
                resp = self.session.post(
                    GROQ_CHAT_URL,
                    headers=headers,
                    json=payload,
                    timeout=self.timeout,
                )
                latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)

                if resp.status_code == 200:
                    body = resp.json()
                    choices = body.get("choices") or []
                    content = ""
                    if choices:
                        content = choices[0].get("message", {}).get("content", "")
                    usage = body.get("usage") or {}
                    return {
                        "content": content,
                        "latency_ms": latency_ms,
                        "prompt_tokens": int(usage.get("prompt_tokens", 0)),
                        "completion_tokens": int(usage.get("completion_tokens", 0)),
                        "total_tokens": int(usage.get("total_tokens", 0)),
                    }

                # Retry on rate limit or transient server errors
                if resp.status_code in {429, 500, 502, 503, 504}:
                    wait_sec = min(8.0, 1.2 * (2 ** attempt))
                    last_error = GroqAPIError(
                        "HTTP {} from Groq: {}".format(resp.status_code, resp.text[:240])
                    )
                    time.sleep(wait_sec)
                    continue

                # If json_object mode rejected by a specific model, retry once without it
                if resp.status_code == 400 and json_mode and "response_format" in resp.text.lower():
                    payload.pop("response_format", None)
                    json_mode = False
                    continue

                raise GroqAPIError(
                    "Groq API error (HTTP {}): {}".format(resp.status_code, resp.text[:300])
                )

            except requests.RequestException as exc:
                last_error = exc
                time.sleep(min(5.0, 1.0 * (2 ** attempt)))

        raise GroqAPIError("Groq API failed after retries: {}".format(last_error))

    def test_connection(self) -> Dict[str, Any]:
        """Verify API key and selected model in real time."""
        result = self.chat_completion(
            system_prompt="Return ONLY JSON: {\"status\": \"ok\"}",
            user_prompt="Ping",
            temperature=0.0,
            max_tokens=32,
            json_mode=True,
        )
        parsed = extract_json_object(result["content"])
        return {
            "ok": True,
            "model": self.model,
            "latency_ms": result["latency_ms"],
            "response": parsed,
        }
