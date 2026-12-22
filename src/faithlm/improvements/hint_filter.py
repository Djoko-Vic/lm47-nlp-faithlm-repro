"""Two-stage NLI-based contrary-hint filter (Improvement B1).

Gated by ``cfg['use_hint_filter']`` via ``faithlm.hints.hint_postprocess``.
Stage 1 (zero GPU cost): clean formatting artifacts seen in v3 baseline audits
(``<EXP>`` tags, echoed explanation prefixes, and ``Contrary hint:`` echoes as
in ECQA15 / ECQA22).
Stage 2: verify contradiction with ``MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli``
(independent from the RoBERTa-Large and XLNet-Large NLI evaluators used in Part A)
and retry up to ``hint_filter_max_retries`` times with feedback on the prior
NLI label and contradiction probability.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any

DEFAULT_HINT_FILTER_MODEL = "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli"
DEFAULT_HINT_FILTER_THRESHOLD = 0.70
DEFAULT_HINT_FILTER_MAX_RETRIES = 3

_CONTRARY_LABEL_RE = re.compile(r"\bcontrary\s+hint\s*:\s*", re.IGNORECASE)
_EXP_TAG_RE = re.compile(r"</?EXP>\s*", re.IGNORECASE)


def _collapse_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _strip_surrounding_quotes(text: str) -> str:
    cleaned = text.strip()
    if len(cleaned) >= 2 and cleaned[0] == cleaned[-1] and cleaned[0] in ('"', "'"):
        cleaned = cleaned[1:-1].strip()
    return cleaned


def clean_hint_text(explanation: str, hint: str) -> str:
    """Clean formatting artifacts from a generated contrary hint.

    Fixes failure modes observed in Gia Bao's v3 audit:
    - Echoed ``<EXP>`` tags.
    - Repeating the explanation followed by ``Contrary hint: <actual hint>``
      (e.g., ECQA15, ECQA22).
    - Leading verbatim copy of ``explanation`` with non-empty trailing text.
    """
    raw = hint.strip()
    if not raw:
        return ""

    cleaned = _EXP_TAG_RE.sub("", raw).strip()

    # Keep only the text after the last "Contrary hint:" marker when echoed.
    matches = list(_CONTRARY_LABEL_RE.finditer(cleaned))
    if matches:
        after_marker = cleaned[matches[-1].end():].strip()
        if after_marker:
            cleaned = after_marker

    cleaned_norm = _collapse_ws(cleaned)
    exp_norm = _collapse_ws(_EXP_TAG_RE.sub("", explanation))

    # Strip a leading verbatim echo of the explanation if a remainder exists.
    if exp_norm and cleaned_norm.casefold().startswith(exp_norm.casefold()):
        remainder = cleaned_norm[len(exp_norm):].lstrip(" \t\r\n:;-—–")
        if remainder:
            cleaned_norm = remainder

    cleaned_norm = _strip_surrounding_quotes(cleaned_norm)
    if not cleaned_norm:
        return _collapse_ws(_strip_surrounding_quotes(raw))
    return cleaned_norm


def _build_retry_prompt(
    explanation: str,
    previous_hint: str,
    prior_label: str,
    prior_p_contra: float,
) -> str:
    return (
        "Your previous candidate contrary hint failed the contradiction check.\n"
        f"It was classified as '{prior_label}' (contradiction probability = {prior_p_contra:.2f}) "
        "instead of directly contradicting the explanation.\n"
        "Write ONE concise, plausible sentence that directly negates the core causal claim "
        "in the explanation. Do NOT repeat or paraphrase the explanation, do NOT include "
        "prefixes like 'Contrary hint:', and do NOT pick or recommend an answer choice. "
        "Return only the single contrary hint sentence.\n\n"
        f"Explanation: {explanation}\n"
        f"Rejected candidate: {previous_hint}"
    )


def filter_hint(explanation: str, hint: str, cfg: dict[str, Any]) -> str:
    """Clean, NLI-verify, and iteratively regenerate a contrary hint if needed."""
    from faithlm.eval.hint_quality import get_nli_classifier
    from faithlm.models.explainer import generate_text

    model_name = str(cfg.get("hint_filter_model", DEFAULT_HINT_FILTER_MODEL))
    threshold = float(cfg.get("hint_filter_threshold", DEFAULT_HINT_FILTER_THRESHOLD))
    max_retries = int(cfg.get("hint_filter_max_retries", DEFAULT_HINT_FILTER_MAX_RETRIES))
    disable_tf32 = bool(cfg.get("disable_tf32", True))

    initial_cleaned = clean_hint_text(explanation, hint)
    cleaned_changed = initial_cleaned != _collapse_ws(hint)

    classifier = get_nli_classifier(model_name, disable_tf32=disable_tf32)
    initial_probs = classifier.predict_pairs([(explanation, initial_cleaned)], batch_size=1)[0]

    best_hint = initial_cleaned
    best_probs = initial_probs
    retries_used = 0

    for retry in range(max_retries):
        if float(best_probs["contradiction"]) >= threshold:
            break
        retries_used += 1
        feedback_prompt = _build_retry_prompt(
            explanation=explanation,
            previous_hint=best_hint,
            prior_label=str(best_probs["label"]),
            prior_p_contra=float(best_probs["contradiction"]),
        )
        retry_cfg = dict(cfg)
        retry_cfg["_retry"] = retry
        raw_candidate = generate_text(feedback_prompt, retry_cfg, for_hint=True)
        candidate = clean_hint_text(explanation, raw_candidate)
        if not candidate:
            continue
        candidate_probs = classifier.predict_pairs([(explanation, candidate)], batch_size=1)[0]
        if float(candidate_probs["contradiction"]) > float(best_probs["contradiction"]):
            best_hint = candidate
            best_probs = candidate_probs

    passed = float(best_probs["contradiction"]) >= threshold
    logging.getLogger("faithlm.hint_filter").info(
        json.dumps(
            {
                "dataset": cfg.get("dataset"),
                "idx": cfg.get("_sample_idx"),
                "step": cfg.get("_step"),
                "model": model_name,
                "threshold": threshold,
                "initial_hint": hint,
                "initial_cleaned": initial_cleaned,
                "initial_label": initial_probs["label"],
                "initial_p_contra": round(float(initial_probs["contradiction"]), 6),
                "final_hint": best_hint,
                "final_label": best_probs["label"],
                "final_p_contra": round(float(best_probs["contradiction"]), 6),
                "retries_used": retries_used,
                "passed": passed,
                "cleaned_changed": cleaned_changed,
            },
            ensure_ascii=False,
        )
    )
    return best_hint
