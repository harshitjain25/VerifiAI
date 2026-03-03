"""
Unified LLM client that wraps Groq and Anthropic behind a single interface.

Switch provider via the LLM_PROVIDER env var ("groq" | "anthropic").
All pipeline modules call this client — swapping provider in .env affects
the entire system with no code changes.
"""

import json
import logging
import os
from typing import Optional

logger = logging.getLogger(__name__)

# Default models per provider
_GROQ_DEFAULT_MODEL = "llama-3.3-70b-versatile"
_ANTHROPIC_DEFAULT_MODEL = "claude-opus-4-6"


class LLMClient:
    """Unified client for Groq and Anthropic LLMs."""

    def __init__(self, provider: Optional[str] = None):
        self.provider = (provider or os.getenv("LLM_PROVIDER", "groq")).lower()

        if self.provider == "groq":
            from groq import Groq
            api_key = os.getenv("GROQ_API_KEY")
            if not api_key:
                raise ValueError("GROQ_API_KEY is not set in environment")
            self._client = Groq(api_key=api_key)
            self.default_model = _GROQ_DEFAULT_MODEL

        elif self.provider == "anthropic":
            from anthropic import Anthropic
            api_key = os.getenv("ANTHROPIC_API_KEY")
            if not api_key:
                raise ValueError("ANTHROPIC_API_KEY is not set in environment")
            self._client = Anthropic(api_key=api_key)
            self.default_model = _ANTHROPIC_DEFAULT_MODEL

        else:
            raise ValueError(f"Unknown LLM provider: '{self.provider}'. Use 'groq' or 'anthropic'.")

        logger.info("LLMClient initialized: provider=%s model=%s", self.provider, self.default_model)

    def chat_completion(
        self,
        user_prompt: str,
        system_prompt: str = "You are a helpful assistant.",
        model: Optional[str] = None,
        temperature: float = 0.1,
        max_tokens: int = 4096,
    ) -> str:
        """
        Send a chat completion request and return the raw response string.

        The caller is responsible for JSON parsing — this method only returns
        the raw text output from the model.
        """
        target_model = model or self.default_model

        try:
            if self.provider == "groq":
                return self._groq_completion(user_prompt, system_prompt, target_model, temperature, max_tokens)
            else:
                return self._anthropic_completion(user_prompt, system_prompt, target_model, temperature, max_tokens)
        except Exception as e:
            logger.error("LLM completion failed: %s", str(e))
            raise

    def _groq_completion(
        self,
        user_prompt: str,
        system_prompt: str,
        model: str,
        temperature: float,
        max_tokens: int,
    ) -> str:
        response = self._client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return response.choices[0].message.content or ""

    def _anthropic_completion(
        self,
        user_prompt: str,
        system_prompt: str,
        model: str,
        temperature: float,
        max_tokens: int,
    ) -> str:
        response = self._client.messages.create(
            model=model,
            system=system_prompt,
            messages=[{"role": "user", "content": user_prompt}],
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return response.content[0].text if response.content else ""

    def json_completion(
        self,
        user_prompt: str,
        system_prompt: str = "You are a helpful assistant. Always respond with valid JSON only.",
        model: Optional[str] = None,
        temperature: float = 0.1,
        max_tokens: int = 4096,
    ) -> dict:
        """
        Send a completion request and parse the response as JSON.

        Strips markdown code fences if present. Returns an empty dict on
        parse failure (never raises, so the pipeline can handle gracefully).
        """
        raw = self.chat_completion(
            user_prompt=user_prompt,
            system_prompt=system_prompt,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
        )

        # Strip markdown code fences that some models add
        cleaned = raw.strip()
        if cleaned.startswith("```"):
            lines = cleaned.split("\n")
            # Remove first line (```json or ```) and last line (```)
            inner_lines = lines[1:-1] if lines[-1].strip() == "```" else lines[1:]
            cleaned = "\n".join(inner_lines).strip()

        try:
            return json.loads(cleaned)
        except json.JSONDecodeError as e:
            logger.warning("JSON parse failed for LLM response: %s\nRaw response: %s", str(e), raw[:500])
            return {}


# ─── Module-level singleton ───────────────────────────────────────────────────

_client_instance: Optional[LLMClient] = None


def get_llm_client() -> LLMClient:
    """Return the shared LLMClient singleton (lazy-initialized)."""
    global _client_instance
    if _client_instance is None:
        _client_instance = LLMClient()
    return _client_instance
