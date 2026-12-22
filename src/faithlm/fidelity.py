"""Fidelity scoring interface and early-stopping rules."""

from __future__ import annotations

import logging
from typing import Any

from faithlm.hints import generate_hint, hint_postprocess
from faithlm.models.target import InvalidPrediction, get_target_model

INVALID_FLIP_SCORE = -1.0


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

    The returned hint is the exact post-processed text given to the predictor.
    """
    score_mode = cfg["score_mode"]
    if score_mode not in ("flip", "prob_diff"):
        raise NotImplementedError(f"Unsupported score_mode: {score_mode!r}.")

    choices = cfg.get("_choices")
    if choices is None:
        _, _, formatted = question.rpartition("\n### Choices: [choice]")
        choices = formatted.removesuffix("@").split("@ [choice]")
    hint = hint_postprocess(explanation, generate_hint(explanation, cfg), cfg)
    if not hint.strip():
        raise ValueError("The intervention hint is empty after post-processing.")

    target = get_target_model(cfg)
    if score_mode == "prob_diff":
        probs_before = cfg.get("_probs_before") or target.answer_probabilities(question, choices)
        probs_after = target.answer_probabilities(question, choices, hint=hint)
        p_before = float(probs_before[answer])
        p_after = float(probs_after[answer])
        score = round(p_before - p_after, 6)
        new_answer = max(probs_after, key=probs_after.get)
        flipped = answer != new_answer
        return {"score": score, "flipped": flipped, "hint": hint, "new_answer": new_answer}

    try:
        new_answer = target.predict(question, choices, hint=hint)
    except InvalidPrediction as exc:
        logging.getLogger(__name__).warning(
            "%s idx=%s step=%s invalid prediction after hint: %s",
            cfg["dataset"], cfg.get("_sample_idx"), cfg.get("_step"), exc,
        )
        return {"score": INVALID_FLIP_SCORE, "flipped": False, "hint": hint, "new_answer": ""}
    flipped = answer != new_answer
    return {"score": float(flipped), "flipped": flipped, "hint": hint, "new_answer": new_answer}
