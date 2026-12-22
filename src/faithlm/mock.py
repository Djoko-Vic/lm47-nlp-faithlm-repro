"""Deterministic mock implementations of `explain` and `fidelity` for Gate G1.

Allows the verification/improvement teammate to develop and test hooks (e.g.,
NLI hint filtering, plotting, schema consumers) in parallel before live LLM
models are wired in at M3–M4.
"""

from __future__ import annotations

import hashlib
import random
from pathlib import Path
from typing import Any

from faithlm.hints import hint_postprocess
from faithlm.io import read_jsonl

DEFAULT_GOLDEN_PATH = Path(__file__).resolve().parents[2] / "data" / "golden20.jsonl"


def _load_golden_index(golden_path: Path = DEFAULT_GOLDEN_PATH) -> dict[str, dict[str, Any]]:
    if not golden_path.exists():
        return {}
    return {str(row["question"]): row for row in read_jsonl(golden_path, validate=False)}


def load_mock_samples(
    dataset: str,
    idx_start: int = 0,
    idx_end: int | None = None,
    *,
    golden_path: Path = DEFAULT_GOLDEN_PATH,
) -> list[dict[str, Any]]:
    """Load samples from `data/golden20.jsonl` filtered by dataset (or all if unmatched)."""
    rows = read_jsonl(golden_path, validate=False)
    filtered = [r for r in rows if r.get("dataset") == dataset]
    if not filtered:
        filtered = rows
    end = len(filtered) if idx_end is None else min(idx_end, len(filtered))
    return filtered[idx_start:end]


def _stable_rng(seed: int, *parts: str) -> random.Random:
    digest = hashlib.sha256("|".join([str(seed), *parts]).encode("utf-8")).hexdigest()
    return random.Random(int(digest[:16], 16))


def predict(sample: dict[str, Any], cfg: dict[str, Any]) -> str:
    """Use a fixture prediction, or choose deterministically from the available options."""
    if sample.get("pred_answer"):
        return str(sample["pred_answer"])
    return str(_stable_rng(cfg["seed"], sample["question"]).choice(sample["choices"]))


def explain(question: str, answer: str, history: list[dict[str, Any]], cfg: dict[str, Any]) -> str:
    """Return a deterministic mock explanation grounded in `golden20.jsonl` when available."""
    step = len(history)
    golden_map = _load_golden_index()
    if question in golden_map and step == 0 and golden_map[question].get("explanation"):
        return f"<EXP> {golden_map[question]['explanation']}"

    best_prev = max((float(item["score"]) for item in history), default=0.0)
    return (
        f"<EXP> [mock step={step} prev_best={best_prev:.2f}] "
        f"The model selected '{answer}' because key cues in the question support it."
    )


def fidelity(question: str, answer: str, explanation: str, cfg: dict[str, Any]) -> dict[str, Any]:
    """Return a deterministic, seed-controlled mock fidelity result matching Section 7."""
    seed = int(cfg.get("seed", 42))
    score_mode = str(cfg.get("score_mode", "flip"))
    golden_map = _load_golden_index()

    rng = _stable_rng(seed, question, answer, explanation, score_mode)

    if question in golden_map and golden_map[question].get("hint"):
        raw_hint = str(golden_map[question]["hint"])
    else:
        raw_hint = f"Contrary to the explanation, '{answer}' is not supported by the premise."

    hint = hint_postprocess(explanation, raw_hint, cfg)

    # Higher probability of flip as mock steps progress (encoded in explanation or rng).
    prob_shift = round(rng.uniform(0.05, 0.95), 4)
    flipped = prob_shift >= 0.55

    choices = golden_map.get(question, {}).get("choices", [])
    alt_choices = [c for c in choices if c != answer]
    if flipped:
        new_answer = alt_choices[rng.randrange(len(alt_choices))] if alt_choices else f"not_{answer}"
    else:
        new_answer = answer

    score = (1.0 if flipped else 0.0) if score_mode == "flip" else prob_shift
    return {
        "score": float(score),
        "flipped": bool(flipped),
        "hint": hint,
        "new_answer": str(new_answer),
    }
