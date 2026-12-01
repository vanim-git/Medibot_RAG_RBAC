"""Thin wrapper around the Groq cloud inference API."""
from __future__ import annotations

from functools import lru_cache

from groq import Groq, GroqError

from .config import GROQ_API_KEY, LLM_MODEL


class LLMUnavailableError(RuntimeError):
    """Raised when the cloud LLM cannot be reached (missing key, auth, rate limit, network)."""


@lru_cache(maxsize=1)
def _client() -> Groq:
    if not GROQ_API_KEY:
        raise LLMUnavailableError("GROQ_API_KEY is not set. Copy backend/.env.example to backend/.env and add your key.")
    return Groq(api_key=GROQ_API_KEY)


def chat(system: str, user: str, *, model: str = LLM_MODEL, temperature: float = 0.0,
         max_tokens: int = 1024, json_mode: bool = False) -> str:
    kwargs = {"response_format": {"type": "json_object"}} if json_mode else {}
    try:
        resp = _client().chat.completions.create(
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            **kwargs,
        )
    except GroqError as exc:
        raise LLMUnavailableError(f"LLM call failed: {exc}") from exc
    return resp.choices[0].message.content or ""
