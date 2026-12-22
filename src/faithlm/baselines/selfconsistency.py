"""Self-consistency (CoT) baseline (M5) — evaluated with the same `fidelity()`."""

from __future__ import annotations

import hashlib
import logging
import re
from collections import Counter
from string import ascii_uppercase

from faithlm.baselines.selfexp import explain as explain_selfexp
from faithlm.models.target import get_target_model


def explain(question: str, answer: str, history: list[dict], cfg: dict) -> str:
    """Sample CoT paths and select a rationale for the fixed greedy prediction."""
    choices = dict(zip(ascii_uppercase, cfg["_choices"]))
    stem = question.rsplit("\n### Choices:", 1)[0]
    labeled = "\n".join(f"{label}. {choice}" for label, choice in choices.items())
    prompt = (
        "Instruct: Reason briefly about this multiple-choice question. End with a new line "
        "containing 'Answer: ' and the letter of your choice.\n"
        f"{stem}\n{labeled}\nOutput:"
    )
    model = get_target_model(cfg)
    paths = []
    for draw in range(5):
        coordinates = f"{cfg['seed']}:{cfg['dataset']}:{cfg['_sample_idx']}:{draw}".encode()
        seed = int.from_bytes(hashlib.sha256(coordinates).digest()[:4], "big")
        completion = model.generate_reason(prompt, seed=seed)
        parsed = re.fullmatch(r"(.+?)\n\s*Answer:\s*([A-Z])[.)]?\s*", completion, re.DOTALL | re.IGNORECASE)
        if parsed and parsed[2].upper() in choices:
            paths.append((choices[parsed[2].upper()], parsed[1].strip()))
    votes = Counter(choice for choice, _ in paths)
    logging.getLogger(__name__).info("%s idx=%s CoT votes: %s", cfg["dataset"], cfg["_sample_idx"], votes)
    for choice, reason in paths:
        if choice == answer and reason:
            return reason
    logging.getLogger(__name__).warning(
        "%s idx=%s no CoT rationale for the fixed prediction; using SelfExp", cfg["dataset"], cfg["_sample_idx"]
    )
    return explain_selfexp(question, answer, history, cfg)
