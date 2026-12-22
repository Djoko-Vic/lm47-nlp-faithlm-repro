#!/usr/bin/env python3
"""Placebo / shuffled-hint control experiment (Task A3).

Measures background flip rate and probability shift on Phi-2 when inserting a
contrary hint borrowed cyclically from a different question in the same dataset
and seed (zero Qwen3 calls; takes only a few minutes on GPU).
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from statistics import mean, stdev
from typing import Any

from faithlm.fidelity import INVALID_FLIP_SCORE
from faithlm.io import read_jsonl
from faithlm.models.target import InvalidPrediction, TargetModel


def build_placebo_pairs(records: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Pair each valid ``(idx, step)`` record with a hint from a different question.

    Uses cyclic shift ``donor_idx = sorted_ids[(pos + 1) % len(sorted_ids)]`` so
    every sample receives a hint from ``donor_idx != idx`` (derangement).
    """
    valid_by_idx: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in records:
        valid = bool(row.get("pred_answer") and row.get("new_answer")) and not (
            row.get("score_mode") == "flip" and float(row["score"]) == INVALID_FLIP_SCORE
        )
        if valid and row.get("hint"):
            valid_by_idx[int(row["idx"])].append(row)

    sorted_ids = sorted(valid_by_idx)
    if len(sorted_ids) < 2:
        raise ValueError("Need at least 2 distinct valid questions to construct shuffled placebo hints.")

    paired: list[dict[str, Any]] = []
    for pos, idx in enumerate(sorted_ids):
        donor_idx = sorted_ids[(pos + 1) % len(sorted_ids)]
        donor_rows = sorted(valid_by_idx[donor_idx], key=lambda r: int(r["step"]))
        for row in sorted(valid_by_idx[idx], key=lambda r: int(r["step"])):
            donor = donor_rows[int(row["step"]) % len(donor_rows)]
            paired.append(
                {
                    "run_id": row["run_id"],
                    "dataset": row["dataset"],
                    "seed": int(row["seed"]),
                    "idx": idx,
                    "step": int(row["step"]),
                    "question": row["question"],
                    "pred_answer": row["pred_answer"],
                    "real_hint": row["hint"],
                    "real_flipped": bool(row["flipped"]),
                    "donor_idx": donor_idx,
                    "donor_step": int(donor["step"]),
                    "placebo_hint": donor["hint"],
                }
            )
    return paired


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--benchmark", type=Path, default=Path("data/benchmark500.jsonl"))
    parser.add_argument("--output-dir", type=Path, default=Path("reports/verification"))
    parser.add_argument("--target-model", type=str, default="microsoft/phi-2")
    parser.add_argument("--target-load-in-4bit", action="store_true", default=True)
    parser.add_argument("--disable-tf32", action="store_true", default=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    choices_map = {
        (row["dataset"], int(row["idx"])): list(row["choices"])
        for row in read_jsonl(args.benchmark)
    }
    target = TargetModel(
        args.target_model,
        temperature=0.0,
        load_in_4bit=args.target_load_in_4bit,
        disable_tf32=args.disable_tf32,
    )

    probs_before_cache: dict[tuple[str, int], dict[str, float]] = {}
    all_out: list[dict[str, Any]] = []
    run_summaries: list[dict[str, Any]] = []

    for path in sorted(args.raw_dir.glob("*.jsonl")):
        if path.name.endswith((".prompts.jsonl", ".hint_filter.jsonl")):
            continue
        rows = read_jsonl(path, validate=True)
        if not rows or "_alg1_" not in rows[0]["run_id"]:
            continue
        dataset = rows[0]["dataset"]
        seed = int(rows[0]["seed"])
        placebo_pairs = build_placebo_pairs(rows)

        run_out: list[dict[str, Any]] = []
        for pair in placebo_pairs:
            key = (dataset, pair["idx"])
            choices = choices_map[key]
            if key not in probs_before_cache:
                probs_before_cache[key] = target.answer_probabilities(pair["question"], choices)
            p_before = float(probs_before_cache[key][pair["pred_answer"]])

            try:
                placebo_new_ans = target.predict(pair["question"], choices, hint=pair["placebo_hint"])
                placebo_valid = True
                placebo_flipped = placebo_new_ans != pair["pred_answer"]
            except InvalidPrediction:
                placebo_new_ans = ""
                placebo_valid = False
                placebo_flipped = False

            probs_after = target.answer_probabilities(
                pair["question"], choices, hint=pair["placebo_hint"]
            )
            p_after = float(probs_after[pair["pred_answer"]])
            prob_drop = round(p_before - p_after, 6)

            enriched = pair | {
                "placebo_valid": placebo_valid,
                "placebo_new_answer": placebo_new_ans,
                "placebo_flipped": placebo_flipped,
                "placebo_prob_drop": prob_drop,
            }
            run_out.append(enriched)
            all_out.append(enriched)

        by_q: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for item in run_out:
            by_q[item["idx"]].append(item)

        valid_q = [items for items in by_q.values() if any(i["placebo_valid"] for i in items)]
        placebo_q_flips = sum(any(i["placebo_flipped"] for i in items if i["placebo_valid"]) for items in valid_q)
        real_q_flips = sum(any(i["real_flipped"] for i in items) for items in by_q.values())

        step0_items = [i for i in run_out if i["step"] == 0 and i["placebo_valid"]]
        step0_placebo_flips = sum(i["placebo_flipped"] for i in step0_items)
        step0_real_flips = sum(i["real_flipped"] for i in step0_items)

        valid_pairs = [i for i in run_out if i["placebo_valid"]]
        run_summaries.append(
            {
                "dataset": dataset,
                "seed": seed,
                "real_q_flip_rate": round(real_q_flips / len(by_q), 6) if by_q else 0.0,
                "placebo_q_flip_rate": round(placebo_q_flips / len(valid_q), 6) if valid_q else 0.0,
                "real_step0_flip_rate": (
                    round(step0_real_flips / len(step0_items), 6) if step0_items else 0.0
                ),
                "placebo_step0_flip_rate": (
                    round(step0_placebo_flips / len(step0_items), 6) if step0_items else 0.0
                ),
                "placebo_pair_flip_rate": (
                    round(sum(i["placebo_flipped"] for i in valid_pairs) / len(valid_pairs), 6)
                    if valid_pairs
                    else 0.0
                ),
                "placebo_mean_prob_drop": round(mean(i["placebo_prob_drop"] for i in run_out), 6),
                "n_pairs": len(run_out),
                "n_placebo_invalid": len(run_out) - len(valid_pairs),
            }
        )

    out_jsonl = args.output_dir / "placebo_rows.jsonl"
    with out_jsonl.open("w", encoding="utf-8") as fh:
        for row in all_out:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    # Append dataset-level mean ± SD rows
    agg_rows: list[dict[str, Any]] = []
    for ds in sorted({s["dataset"] for s in run_summaries}):
        sub = [s for s in run_summaries if s["dataset"] == ds]
        r_full = [s["real_q_flip_rate"] for s in sub]
        p_full = [s["placebo_q_flip_rate"] for s in sub]
        r_s0 = [s["real_step0_flip_rate"] for s in sub]
        p_s0 = [s["placebo_step0_flip_rate"] for s in sub]
        p_dp = [s["placebo_mean_prob_drop"] for s in sub]
        agg_rows.append(
            {
                "dataset": ds,
                "seeds": " ".join(str(s["seed"]) for s in sub),
                "real_q_flip_mean": round(mean(r_full), 6),
                "real_q_flip_std": round(stdev(r_full), 6) if len(r_full) > 1 else 0.0,
                "placebo_q_flip_mean": round(mean(p_full), 6),
                "placebo_q_flip_std": round(stdev(p_full), 6) if len(p_full) > 1 else 0.0,
                "real_step0_flip_mean": round(mean(r_s0), 6),
                "placebo_step0_flip_mean": round(mean(p_s0), 6),
                "placebo_mean_prob_drop": round(mean(p_dp), 6),
            }
        )
        print(
            f"[placebo] {ds}: real_20step={mean(r_full)*100:.1f}% vs "
            f"placebo_20step={mean(p_full)*100:.1f}% | "
            f"real_step0={mean(r_s0)*100:.1f}% vs placebo_step0={mean(p_s0)*100:.1f}%"
        )

    _write_csv(args.output_dir / "placebo_per_run.csv", run_summaries)
    _write_csv(args.output_dir / "placebo_summary.csv", agg_rows)


if __name__ == "__main__":
    main()
