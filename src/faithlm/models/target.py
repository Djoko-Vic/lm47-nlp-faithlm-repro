"""Target LLM wrapper (`f`) — local Hugging Face (with optional 4-bit) or API.

Per AGENTS.md Section 1 & 10, live model loading is deferred until hardware
(GPU VRAM), target checkpoint, and decoding settings (DECISIONS.md D06) are confirmed.
"""

from __future__ import annotations

from typing import Any


class TargetModel:
    """Stub interface for the target LLM `f(·)` (e.g., Vicuna-7B, Phi-2)."""

    def __init__(self, model_name: str, *, temperature: float = 0.7, load_in_4bit: bool = False) -> None:
        self.model_name = model_name
        self.temperature = temperature
        self.load_in_4bit = load_in_4bit

    def predict(self, question: str, *, hint: str | None = None) -> str:
        """Return the model's discrete answer, optionally conditioned on a contrary hint."""
        raise NotImplementedError("TargetModel.predict() will be implemented at M1/M3.")

    def answer_probabilities(self, question: str, choices: list[str], *, hint: str | None = None) -> dict[str, float]:
        """Return normalized answer probabilities for `score_mode='prob_diff'`."""
        raise NotImplementedError("TargetModel.answer_probabilities() will be implemented at M3.")
