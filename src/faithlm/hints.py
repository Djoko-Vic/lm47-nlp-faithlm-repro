"""Contrary-hint generation and improvement hook (`hint_postprocess`)."""

from __future__ import annotations

from typing import Any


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
    """Generate a contrary hint `¬E_NL` opposing `explanation`.

    Implemented in M3 once project model/API choices in AGENTS.md Section 1 are finalized.
    """
    raise NotImplementedError(
        "generate_hint() is a M3 stub. Finalize model/API settings in AGENTS.md Section 1 "
        "and DECISIONS.md before wiring live explainer calls, or use faithlm.mock for G1."
    )
