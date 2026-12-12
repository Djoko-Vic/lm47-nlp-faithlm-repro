"""Truthfulness evaluation (M6): LLM judge + RoBERTa-Large NLI + XLNet-Large NLI.

NOTE (DECISIONS.md D13): Paper Table 9 contains a typo duplicating
`(G-2) irrelevant contents` and `(G-3) irrelevant contents`. Use distinct
labels (similar / dissimilar / non-relevant) and log the exact prompt used.
"""

from __future__ import annotations

from typing import Any


def evaluate_truthfulness(records: list[dict[str, Any]], cfg: dict[str, Any]) -> dict[str, Any]:
    """Compare generated explanations against human ground-truth rationales."""
    raise NotImplementedError("Truthfulness evaluation is scheduled for M6.")
