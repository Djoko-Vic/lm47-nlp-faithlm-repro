"""Contrary-hint generation and improvement hook (`hint_postprocess`)."""

from __future__ import annotations

from typing import Any

from faithlm.models.explainer import generate_text


def hint_postprocess(explanation: str, hint: str, cfg: dict[str, Any]) -> str:
    """Post-process a generated contrary hint before feeding it to the target model.

    Interface contract (AGENTS.md Section 7):
    - By default (`use_hint_filter=False`), returns `hint` unchanged.
    - When `cfg.get("use_hint_filter")` is True, delegates to the verification /
      improvement teammate's filter in `faithlm.improvements.hint_filter`.
    """
    if cfg.get("use_hint_filter", False):
        from faithlm.improvements.hint_filter import filter_hint

        return filter_hint(explanation=explanation, hint=hint, cfg=cfg)
    return hint


def generate_hint(explanation: str, cfg: dict[str, Any]) -> str:
    """Generate one sentence that contradicts the explanation's key reason."""
    return generate_text(
        "Identify the key reason in the explanation. Write one plausible sentence that "
        "directly contradicts that reason. Do not pick or recommend an answer choice. "
        "Return only the contrary hint.\n\n"
        f"Explanation: {explanation}",
        cfg,
        for_hint=True,
    )
