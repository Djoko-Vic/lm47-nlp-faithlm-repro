"""Self-consistency (CoT) baseline (M5) — evaluated with the same `fidelity()`."""

from __future__ import annotations

from typing import Any


def run_selfconsistency(samples: list[dict[str, Any]], cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """Sample multiple CoT rationales, aggregate by majority answer, and score fidelity."""
    raise NotImplementedError("Self-consistency baseline is scheduled for M5.")
