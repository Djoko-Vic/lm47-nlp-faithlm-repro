"""Explainer & contrary-hint LLM wrapper (`g_E`) — local HF or API via env vars.

Security rule (AGENTS.md Section 10): API keys MUST be read exclusively from
environment variables (e.g., OPENAI_API_KEY, ANTHROPIC_API_KEY, HF_TOKEN),
never via CLI arguments or committed config files.
"""

from __future__ import annotations

import os


def get_api_key(env_var: str) -> str:
    """Read an API key from an environment variable without logging its value."""
    value = os.environ.get(env_var, "").strip()
    if not value:
        raise EnvironmentError(
            f"Required environment variable {env_var!r} is not set. "
            "Export it in your shell or .env (never pass via CLI args)."
        )
    return value


class ExplainerModel:
    """Stub interface for the explainer / hint-generator LLM `g_E(·)`."""

    def __init__(
        self,
        model_name: str,
        *,
        temperature: float = 0.9,
        top_p: float = 0.9,
    ) -> None:
        self.model_name = model_name
        self.temperature = float(temperature)
        self.top_p = float(top_p)

    def generate(self, prompt: str, *, max_new_tokens: int = 512) -> str:
        """Generate a completion string from the configured explainer LLM."""
        raise NotImplementedError(
            "ExplainerModel.generate() will be implemented at M3 after confirming "
            "explainer model & API budget in AGENTS.md Section 1."
        )
