#!/usr/bin/env python3
"""Evaluate contrary-hint contradiction quality using independent NLI models (Task A1).

Scores:
1. The 100-row manual/Codex audit CSV (`reports/baseline_v3/hint_audit_100.csv`):
   computes 3-class and binary contradiction agreement (accuracy + Cohen's kappa).
2. All valid FaithLM pairs across raw JSONL runs in `--raw-dir`:
   computes contradiction rate, P(flip | contradiction), P(flip | non-contradiction),
   and false-flip share.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
from pathlib import Path
from typing import Any

from faithlm.eval.hint_quality import (
    DEFAULT_NLI_EVAL_MODELS,
    agreement_summary,
    conditional_flip_stats,
    get_nli_classifier,
    map_audit_label,
)
from faithlm.fidelity import INVALID_FLIP_SCORE
from faithlm.io import read_jsonl


def _release_cuda_cache() -> None:
    get_nli_classifier.cache_clear()
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def _short_name(model_id: str) -> str:
    slug = model_id.split("/")[-1].lower()
    if "roberta" in slug:
        return "roberta_nli"
    if "xlnet" in slug:
        return "xlnet_nli"
    if "deberta" in slug:
        return "deberta_nli"
    return slug.replace("-", "_")


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _iter_valid_alg1_rows(raw_dir: Path, *, method_filter: str = "alg1") -> list[dict[str, Any]]:
    collected: list[dict[str, Any]] = []
    for path in sorted(raw_dir.glob("*.jsonl")):
        if path.name.endswith((".prompts.jsonl", ".hint_filter.jsonl")):
            continue
        for row in read_jsonl(path, validate=True):
            if method_filter and f"_{method_filter}_" not in row["run_id"]:
                continue
            valid = bool(row["pred_answer"] and row["new_answer"]) and not (
                row["score_mode"] == "flip" and float(row["score"]) == INVALID_FLIP_SCORE
            )
            if valid and row.get("explanation") and row.get("hint"):
                collected.append(row)
    return collected


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--audit-csv",
        type=Path,
        default=Path("reports/baseline_v3/hint_audit_100.csv"),
    )
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("reports/verification"))
    parser.add_argument(
        "--models",
        nargs="+",
        default=list(DEFAULT_NLI_EVAL_MODELS),
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--method-filter", type=str, default="alg1")
    parser.add_argument("--disable-tf32", action="store_true", default=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    short_names = [_short_name(m) for m in args.models]

    # 1. Evaluate 100-row audit CSV if present
    agreement_report: dict[str, Any] = {}
    if args.audit_csv and args.audit_csv.exists():
        with args.audit_csv.open("r", encoding="utf-8") as fh:
            audit_rows = list(csv.DictReader(fh))
        audit_pairs = [(r["explanation"], r["hint"]) for r in audit_rows]
        codex_labels = [map_audit_label(r["judgment"]) for r in audit_rows]

        for model_id, col in zip(args.models, short_names):
            clf = get_nli_classifier(model_id, disable_tf32=args.disable_tf32)
            preds = clf.predict_pairs(audit_pairs, batch_size=args.batch_size)
            for row, pred in zip(audit_rows, preds):
                row[f"{col}_label"] = pred["label"]
                row[f"{col}_p_contra"] = round(float(pred["contradiction"]), 6)
                row[f"{col}_p_entail"] = round(float(pred["entailment"]), 6)
                row[f"{col}_p_neutral"] = round(float(pred["neutral"]), 6)
            model_labels = [p["label"] for p in preds]
            agreement_report[f"{col}_vs_codex"] = {
                "overall": agreement_summary(codex_labels, model_labels),
            }
            for ds in sorted({r["dataset"] for r in audit_rows}):
                c_ds = [map_audit_label(r["judgment"]) for r in audit_rows if r["dataset"] == ds]
                m_ds = [r[f"{col}_label"] for r in audit_rows if r["dataset"] == ds]
                agreement_report[f"{col}_vs_codex"][ds] = agreement_summary(c_ds, m_ds)
            _release_cuda_cache()

        if len(short_names) >= 2:
            c0, c1 = short_names[0], short_names[1]
            agreement_report[f"{c0}_vs_{c1}"] = {
                "overall": agreement_summary(
                    [r[f"{c0}_label"] for r in audit_rows],
                    [r[f"{c1}_label"] for r in audit_rows],
                )
            }

        # Check optional human labels column if filled in
        if audit_rows and "human_judgment" in audit_rows[0] and all(
            r.get("human_judgment", "").strip() for r in audit_rows
        ):
            human_labels = [map_audit_label(r["human_judgment"]) for r in audit_rows]
            agreement_report["human_vs_codex"] = agreement_summary(human_labels, codex_labels)
            for col in short_names:
                agreement_report[f"{col}_vs_human"] = agreement_summary(
                    human_labels, [r[f"{col}_label"] for r in audit_rows]
                )

        # Conditional flip stats on audit CSV
        audit_flip_stats: dict[str, Any] = {"codex": {}}
        mapped_audit = [dict(r, codex_canon=map_audit_label(r["judgment"])) for r in audit_rows]
        for ds in sorted({r["dataset"] for r in mapped_audit}):
            sub = [r for r in mapped_audit if r["dataset"] == ds]
            audit_flip_stats["codex"][ds] = conditional_flip_stats(sub, "codex_canon")
        for col in short_names:
            audit_flip_stats[col] = {
                ds: conditional_flip_stats([r for r in audit_rows if r["dataset"] == ds], f"{col}_label")
                for ds in sorted({r["dataset"] for r in audit_rows})
            }
        agreement_report["audit_conditional_flips"] = audit_flip_stats

        _write_csv(args.output_dir / "hint_nli_100.csv", audit_rows)
        (args.output_dir / "hint_nli_agreement.json").write_text(
            json.dumps(agreement_report, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(f"[eval_hint_quality] Wrote audit NLI results for {len(audit_rows)} rows.")

    # 2. Evaluate all valid FaithLM pairs across raw JSONL runs
    all_rows = _iter_valid_alg1_rows(args.raw_dir, method_filter=args.method_filter)
    if not all_rows:
        raise ValueError(f"No valid rows found in {args.raw_dir} (method_filter={args.method_filter!r}).")

    export_rows: list[dict[str, Any]] = [
        {
            "run_id": r["run_id"],
            "dataset": r["dataset"],
            "seed": r["seed"],
            "idx": r["idx"],
            "step": r["step"],
            "flipped": r["flipped"],
            "score": r["score"],
            "score_mode": r["score_mode"],
            "explanation": r["explanation"],
            "hint": r["hint"],
        }
        for r in all_rows
    ]
    all_pairs = [(r["explanation"], r["hint"]) for r in export_rows]
    summary_rows: list[dict[str, Any]] = []
    for model_id, col in zip(args.models, short_names):
        clf = get_nli_classifier(model_id, disable_tf32=args.disable_tf32)
        preds = clf.predict_pairs(all_pairs, batch_size=args.batch_size)
        for row, pred in zip(export_rows, preds):
            row[f"{col}_label"] = pred["label"]
            row[f"{col}_p_contra"] = round(float(pred["contradiction"]), 6)

        for ds in sorted({r["dataset"] for r in export_rows}):
            sub = [r for r in export_rows if r["dataset"] == ds]
            stats = conditional_flip_stats(sub, f"{col}_label")
            summary_rows.append({"dataset": ds, "evaluator": col, "model_id": model_id} | stats)
            print(
                f"[eval_hint_quality] {ds} | {col}: contra={stats['n_contra']}/{stats['n_total']} "
                f"({stats['contra_rate']*100:.1f}%) | P(flip|contra)={stats['flip_rate_given_contra']} | "
                f"P(flip|non_contra)={stats['flip_rate_given_non_contra']} | "
                f"false_flips={stats['false_flip_count']}/{stats['n_flips']}"
            )
        _release_cuda_cache()

    _write_csv(args.output_dir / "hint_nli_all_pairs.csv", export_rows)
    _write_csv(args.output_dir / "hint_nli_summary.csv", summary_rows)


if __name__ == "__main__":
    main()
