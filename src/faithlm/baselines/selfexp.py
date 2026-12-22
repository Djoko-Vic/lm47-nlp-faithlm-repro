"""SelfExp baseline (M5) — evaluated with the same `fidelity()` and JSONL schema."""

from __future__ import annotations

from faithlm.models.target import get_target_model


def explain(question: str, answer: str, _history: list[dict], cfg: dict) -> str:
    """Generate one post-hoc self-explanation with the target model."""
    result = get_target_model(cfg).generate_reason(
        "Instruct: Explain in one or two sentences why the selected choice answers the question.\n"
        f"{question}\nSelected answer: {answer}\nOutput:"
    )
    if not result:
        raise RuntimeError("SelfExp generated an empty explanation.")
    return result
