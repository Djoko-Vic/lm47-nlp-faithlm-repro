"""Algorithm 1 (local explanation refinement) and Algorithm 2 (prompt optimization)."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

from faithlm.config import compute_config_hash
from faithlm.fidelity import fidelity as default_fidelity
from faithlm.fidelity import should_stop
from faithlm.hints import hint_postprocess
from faithlm.io import append_records, load_completed_indices

ExplainFn = Callable[[str, str, list[dict[str, Any]], dict[str, Any]], str]
FidelityFn = Callable[[str, str, str, dict[str, Any]], dict[str, Any]]
PredictFn = Callable[[dict[str, Any], dict[str, Any]], str]


def explain(question: str, answer: str, history: list[dict[str, Any]], cfg: dict[str, Any]) -> str:
    """Generate a new explanation given `(question, answer)` and optimization `history`.

    Interface contract (AGENTS.md Section 7):
    - `history` is a list of `{"explanation": str, "score": float}` dicts from prior steps.
    - Returns a single explanation string.

    Implemented in M3/M4 once explainer settings in AGENTS.md Section 1 are finalized.
    """
    raise NotImplementedError(
        "explain() is a M3/M4 stub. Finalize explainer settings in AGENTS.md Section 1 "
        "before wiring live models, or use faithlm.mock.explain for G1."
    )


def carry_forward_scores(step_scores: Sequence[float], total_steps: int) -> list[float]:
    """Extend a stopped sample's score trajectory to `total_steps` via carry-forward."""
    if total_steps <= 0:
        raise ValueError("total_steps must be positive.")
    if not step_scores:
        return [0.0] * total_steps
    padded = list(step_scores[:total_steps])
    last_score = float(padded[-1])
    while len(padded) < total_steps:
        padded.append(last_score)
    return padded


def _default_run_id(cfg: dict[str, Any], *, is_mock: bool = False) -> str:
    date_str = datetime.now(timezone.utc).strftime("%Y%m%d")
    tag = "mock" if is_mock else "alg1"
    return f"{date_str}_{tag}_{cfg['dataset']}_seed{cfg['seed']}"


def run_algorithm_1(
    samples: Sequence[dict[str, Any]],
    cfg: dict[str, Any],
    *,
    explain_fn: ExplainFn | None = None,
    fidelity_fn: FidelityFn | None = None,
    predict_fn: PredictFn | None = None,
    output_path: str | Path | None = None,
    run_id: str | None = None,
    resume: bool = True,
) -> list[dict[str, Any]]:
    """Run FaithLM Algorithm 1 over `samples`, saving per-sample JSONL records.

    Args:
        samples: Sequence of dicts containing at least `idx`, `question`, `gt_answer`
            (and optionally `pred_answer` if `predict_fn` is omitted).
        cfg: Validated config dictionary.
        explain_fn: Override for `explain()` (e.g., `faithlm.mock.explain`).
        fidelity_fn: Override for `fidelity()` (e.g., `faithlm.mock.fidelity`).
        predict_fn: Optional target-model predictor returning `pred_answer` for a sample.
        output_path: Optional JSONL file path; if set, records are appended after each sample.
        run_id: Optional run identifier; defaults to `<YYYYMMDD>_alg1_<dataset>_seed<seed>`.
        resume: If True and `output_path` exists, skips sample indices already written.

    Returns:
        List of all newly produced JSONL step records.
    """
    active_explain = explain_fn or explain
    active_fidelity = fidelity_fn or default_fidelity
    cfg_hash = compute_config_hash(cfg)
    active_run_id = run_id or _default_run_id(cfg, is_mock=(explain_fn is not None))

    completed = load_completed_indices(output_path) if (resume and output_path) else set()
    all_records: list[dict[str, Any]] = []

    hint_model = cfg["hint_model"] if cfg["separate_hint_model"] else cfg["explainer_model"]

    for sample in samples:
        sample_idx = int(sample["idx"])
        if sample_idx in completed:
            continue

        question = str(sample["question"])
        gt_answer = str(sample["gt_answer"])
        if predict_fn is not None:
            pred_answer = str(predict_fn(sample, cfg))
        elif "pred_answer" in sample:
            pred_answer = str(sample["pred_answer"])
        else:
            raise ValueError(
                f"Sample idx={sample_idx} has no 'pred_answer' and no predict_fn was provided."
            )

        history: list[dict[str, Any]] = []
        scores: list[float] = []
        flips: list[bool] = []
        sample_records: list[dict[str, Any]] = []

        for step in range(int(cfg["steps"])):
            explanation = active_explain(question, pred_answer, history, cfg)
            fid_out = active_fidelity(question, pred_answer, explanation, cfg)

            raw_hint = str(fid_out["hint"])
            final_hint = hint_postprocess(explanation, raw_hint, cfg)
            score = float(fid_out["score"])
            flipped = bool(fid_out["flipped"])
            new_answer = str(fid_out["new_answer"])

            history.append({"explanation": explanation, "score": score})
            scores.append(score)
            flips.append(flipped)

            record = {
                "run_id": active_run_id,
                "dataset": str(cfg["dataset"]),
                "idx": sample_idx,
                "question": question,
                "gt_answer": gt_answer,
                "pred_answer": pred_answer,
                "step": step,
                "explanation": explanation,
                "hint": final_hint,
                "new_answer": new_answer,
                "score": score,
                "flipped": flipped,
                "score_mode": str(cfg["score_mode"]),
                "stop_rule": str(cfg["stop_rule"]),
                "target_model": str(cfg["target_model"]),
                "explainer_model": str(cfg["explainer_model"]),
                "hint_model": str(hint_model),
                "seed": int(cfg["seed"]),
                "config_hash": cfg_hash,
            }
            sample_records.append(record)

            if should_stop(step, scores, flips, cfg):
                break

        if output_path is not None:
            append_records(output_path, sample_records)
        all_records.extend(sample_records)

    return all_records


def run_algorithm_2(*args: Any, **kwargs: Any) -> Any:
    """Trigger prompt optimization (Algorithm 2) — deferred to M7 per AGENTS.md Section 9."""
    raise NotImplementedError("Algorithm 2 is scheduled for M7 (optional priority tier).")
