"""Contrary-hint contradiction quality evaluation (§4.5, Task A1).

Provides:
- Dynamic-label ``NLIClassifier`` wrapper (never hardcodes integer class IDs).
- Pure-Python offline helpers for label normalization, Cohen's kappa, agreement
  summaries, and conditional/false-flip analysis.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from functools import lru_cache
from typing import Any

from faithlm.models import configure_cuda_determinism

DEFAULT_NLI_EVAL_MODELS = (
    "ynie/roberta-large-snli_mnli_fever_anli_R1_R2_R3-nli",
    "ynie/xlnet-large-cased-snli_mnli_fever_anli_R1_R2_R3-nli",
)


def normalize_nli_label(raw_label: str) -> str:
    """Normalize Hugging Face NLI label strings to canonical three-way names."""
    key = str(raw_label).strip().lower().replace("-", "_").replace(" ", "_")
    if "contra" in key:
        return "contradiction"
    if "entail" in key:
        return "entailment"
    if "neutral" in key or "non_relevant" in key:
        return "neutral"
    raise ValueError(f"Unrecognized NLI label string: {raw_label!r}")


def map_audit_label(label: str) -> str:
    """Map manual/Codex 3-way audit labels to canonical NLI labels."""
    key = str(label).strip().lower()
    mapping = {
        "contradiction": "contradiction",
        "neutral_or_mixed": "neutral",
        "neutral": "neutral",
        "agreement": "entailment",
        "entailment": "entailment",
    }
    if key not in mapping:
        raise ValueError(f"Unknown audit label: {label!r}. Expected one of {sorted(mapping)}.")
    return mapping[key]


def cohens_kappa(y1: Sequence[str], y2: Sequence[str]) -> float:
    """Compute Cohen's kappa between two equal-length sequences of discrete labels."""
    if len(y1) != len(y2):
        raise ValueError(f"Label sequences must have equal length, got {len(y1)} and {len(y2)}.")
    n = len(y1)
    if n == 0:
        return 0.0
    p_o = sum(a == b for a, b in zip(y1, y2)) / n
    c1 = Counter(y1)
    c2 = Counter(y2)
    labels = set(c1) | set(c2)
    p_e = sum((c1[lbl] / n) * (c2[lbl] / n) for lbl in labels)
    if p_e >= 1.0:
        return 1.0 if p_o == 1.0 else 0.0
    return (p_o - p_e) / (1.0 - p_e)


def agreement_summary(y1: Sequence[str], y2: Sequence[str]) -> dict[str, float]:
    """Return 3-class and binary (contradiction vs. non-contradiction) agreement stats."""
    if len(y1) != len(y2):
        raise ValueError(f"Label sequences must have equal length, got {len(y1)} and {len(y2)}.")
    n = len(y1)
    if n == 0:
        return {
            "n": 0,
            "acc_3class": 0.0,
            "kappa_3class": 0.0,
            "acc_binary_contra": 0.0,
            "kappa_binary_contra": 0.0,
        }
    b1 = ["contradiction" if x == "contradiction" else "non_contradiction" for x in y1]
    b2 = ["contradiction" if x == "contradiction" else "non_contradiction" for x in y2]
    return {
        "n": n,
        "acc_3class": round(sum(a == b for a, b in zip(y1, y2)) / n, 6),
        "kappa_3class": round(cohens_kappa(y1, y2), 6),
        "acc_binary_contra": round(sum(a == b for a, b in zip(b1, b2)) / n, 6),
        "kappa_binary_contra": round(cohens_kappa(b1, b2), 6),
    }


def _to_bool(val: Any) -> bool:
    if isinstance(val, bool):
        return val
    return str(val).strip().lower() in ("true", "1", "yes")


def conditional_flip_stats(rows: Sequence[dict[str, Any]], label_key: str) -> dict[str, Any]:
    """Compute contradiction rate and conditional/false-flip rates."""
    n_total = len(rows)
    if n_total == 0:
        return {
            "n_total": 0,
            "n_contra": 0,
            "n_non_contra": 0,
            "contra_rate": 0.0,
            "n_flips": 0,
            "n_flips_contra": 0,
            "false_flip_count": 0,
            "flip_rate_given_contra": None,
            "flip_rate_given_non_contra": None,
            "false_flip_share": None,
        }
    contra_rows = [r for r in rows if r[label_key] == "contradiction"]
    non_contra_rows = [r for r in rows if r[label_key] != "contradiction"]
    flips_contra = sum(_to_bool(r["flipped"]) for r in contra_rows)
    false_flips = sum(_to_bool(r["flipped"]) for r in non_contra_rows)
    total_flips = flips_contra + false_flips
    return {
        "n_total": n_total,
        "n_contra": len(contra_rows),
        "n_non_contra": len(non_contra_rows),
        "contra_rate": round(len(contra_rows) / n_total, 6),
        "n_flips": total_flips,
        "n_flips_contra": flips_contra,
        "false_flip_count": false_flips,
        "flip_rate_given_contra": round(flips_contra / len(contra_rows), 6) if contra_rows else None,
        "flip_rate_given_non_contra": (
            round(false_flips / len(non_contra_rows), 6) if non_contra_rows else None
        ),
        "false_flip_share": round(false_flips / total_flips, 6) if total_flips else None,
    }


class NLIClassifier:
    """Lazy-loading Hugging Face sequence classifier with dynamic ``id2label`` mapping."""

    def __init__(
        self,
        model_name: str,
        *,
        device: str | None = None,
        fp16: bool = False,
        disable_tf32: bool = True,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.fp16 = fp16
        self.disable_tf32 = disable_tf32
        self._model = None
        self._tokenizer = None
        self._id_to_canonical: dict[int, str] = {}

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        configure_cuda_determinism(self.disable_tf32)
        target_device = self.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        # Keep weights in FP32 to avoid XLNet Half/Float einsum crashes and DeBERTa-v3 FP16 overflow.
        self._tokenizer = None
        try:
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        except Exception:
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name, use_fast=False)
        self._model = AutoModelForSequenceClassification.from_pretrained(
            self.model_name, torch_dtype=torch.float32
        ).to(target_device).eval()

        id2label = getattr(self._model.config, "id2label", {})
        if not id2label:
            raise ValueError(f"Model {self.model_name!r} exposes no config.id2label mapping.")
        self._id_to_canonical = {
            int(idx): normalize_nli_label(lbl) for idx, lbl in id2label.items()
        }
        canonical_set = set(self._id_to_canonical.values())
        expected = {"entailment", "neutral", "contradiction"}
        if canonical_set != expected:
            raise ValueError(
                f"Model {self.model_name!r} id2label resolved to {canonical_set}, expected {expected}."
            )

    def predict_pairs(
        self,
        pairs: Sequence[tuple[str, str]],
        *,
        batch_size: int = 32,
        max_length: int = 512,
    ) -> list[dict[str, Any]]:
        """Score ``(premise, hypothesis)`` pairs and return canonical probability dicts."""
        if not pairs:
            return []
        import torch

        self._ensure_loaded()
        results: list[dict[str, Any]] = []
        for start in range(0, len(pairs), batch_size):
            batch = pairs[start:start + batch_size]
            premises = [p for p, _ in batch]
            hypotheses = [h for _, h in batch]
            encoded = self._tokenizer(
                premises,
                hypotheses,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            ).to(self._model.device)
            with torch.inference_mode():
                if self.fp16 and str(self._model.device).startswith("cuda"):
                    with torch.autocast("cuda", dtype=torch.float16):
                        logits = self._model(**encoded).logits.float()
                else:
                    logits = self._model(**encoded).logits.float()
                probs = torch.softmax(logits, dim=-1).cpu().tolist()
            for row_probs in probs:
                scores = {"entailment": 0.0, "neutral": 0.0, "contradiction": 0.0}
                for idx, val in enumerate(row_probs):
                    scores[self._id_to_canonical[idx]] += float(val)
                label = max(scores, key=scores.get)
                results.append(
                    {
                        "label": label,
                        "entailment": scores["entailment"],
                        "neutral": scores["neutral"],
                        "contradiction": scores["contradiction"],
                    }
                )
        return results


@lru_cache(maxsize=2)
def get_nli_classifier(
    model_name: str,
    *,
    device: str | None = None,
    fp16: bool = False,
    disable_tf32: bool = True,
) -> NLIClassifier:
    """Return a cached ``NLIClassifier`` instance."""
    return NLIClassifier(model_name, device=device, fp16=fp16, disable_tf32=disable_tf32)


def evaluate_hint_quality(records: list[dict[str, Any]], cfg: dict[str, Any]) -> dict[str, Any]:
    """Classify (explanation, hint) pairs with configured NLI model(s)."""
    model_names = cfg.get("nli_eval_models", list(DEFAULT_NLI_EVAL_MODELS))
    pairs = [(str(r["explanation"]), str(r["hint"])) for r in records]
    out: dict[str, Any] = {}
    for model_name in model_names:
        preds = get_nli_classifier(model_name).predict_pairs(pairs)
        key = model_name.split("/")[-1]
        out[key] = {
            "predictions": preds,
            "summary": conditional_flip_stats(
                [{"flipped": r.get("flipped", False), "lbl": p["label"]} for r, p in zip(records, preds)],
                "lbl",
            ),
        }
    return out
