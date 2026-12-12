"""Contrary-hint contradiction quality evaluation (§4.5, M6)."""

from __future__ import annotations

from typing import Any


def evaluate_hint_quality(records: list[dict[str, Any]], cfg: dict[str, Any]) -> dict[str, Any]:
    """Classify (explanation, hint) pairs via NLI models and LLM judge on 100 samples."""
    raise NotImplementedError("Contrary-hint quality evaluation is scheduled for M6.")
