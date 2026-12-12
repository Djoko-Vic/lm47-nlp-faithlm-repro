"""SelfExp baseline (M5) — evaluated with the same `fidelity()` and JSONL schema."""

from __future__ import annotations

from typing import Any


def run_selfexp(samples: list[dict[str, Any]], cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """Generate self-explanations directly from the target model and score them."""
    raise NotImplementedError("SelfExp baseline is scheduled for M5.")
