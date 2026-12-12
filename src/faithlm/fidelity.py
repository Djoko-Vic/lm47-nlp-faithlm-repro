"""Fidelity scoring interface and early-stopping rules."""

from __future__ import annotations

from typing import Any


def should_stop(step: int, scores: list[float], flips: list[bool], cfg: dict[str, Any]) -> bool:
    """Determine whether Algorithm 1 should stop early after `step`.

    Supported `cfg['stop_rule']` values:
    - `'paper'`: Stop immediately once the target model flips its answer (`any(flips)`).
    - `'code'`: Match upstream `main_local.py:350` — check only when `step % 5 == 0`
      and stop if `sum(scores) != 0`.
    - `'none'`: Never stop early (run all `cfg['steps']` iterations).
    """
    rule = cfg.get("stop_rule", "paper")
    if rule == "paper":
        return bool(flips and flips[-1])
    if rule == "code":
        return (step % 5 == 0) and (sum(scores) != 0)
    if rule == "none":
        return False
    raise ValueError(f"Unsupported stop_rule: {rule!r}. Expected 'paper', 'code', or 'none'.")


def fidelity(question: str, answer: str, explanation: str, cfg: dict[str, Any]) -> dict[str, Any]:
    """Compute fidelity `S_E` of `explanation` via contrary-hint intervention.

    Interface contract (AGENTS.md Section 7) — MUST return:
        {
            "score": float,
            "flipped": bool,
            "hint": str,
            "new_answer": str,
        }

    Implemented in M3 once target/explainer choices in AGENTS.md Section 1 and
    score_mode details in DECISIONS.md (D05, D06) are finalized.
    """
    raise NotImplementedError(
        "fidelity() is a M3 stub. Finalize model/API settings in AGENTS.md Section 1 "
        "and DECISIONS.md before wiring live models, or use faithlm.mock.fidelity for G1."
    )
