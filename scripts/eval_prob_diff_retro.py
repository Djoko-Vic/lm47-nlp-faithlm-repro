#!/usr/bin/env python3
"""Retrospective continuous `prob_diff` scoring over existing v3 JSONL logs (Task A4a).

Re-scores all 18 raw runs (FaithLM, SelfExp, Self-consistency) using single-pass
softmax probabilities on option letters A..E without regenerating hints.
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev
from typing import Any

from faithlm.io import read_jsonl
from faithlm.models.target import TargetModel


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
    out_rows: list[dict[str, Any]] = []
    run_stats: list[dict[str, Any]] = []

    for path in sorted(args.raw_dir.glob("*.jsonl")):
        if path.name.endswith((".prompts.jsonl", ".hint_filter.jsonl")):
            continue
        rows = read_jsonl(path, validate=True)
        if not rows:
            continue

        dataset = rows[0]["dataset"]
        seed = int(rows[0]["seed"])
        method = rows[0]["run_id"].split("_", 2)[1]

        by_q: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for row in rows:
            if not row.get("pred_answer") or not row.get("hint"):
                continue
            key = (dataset, int(row["idx"]))
            choices = choices_map[key]
            if key not in probs_before_cache:
                probs_before_cache[key] = target.answer_probabilities(row["question"], choices)
            probs_before = probs_before_cache[key]
            probs_after = target.answer_probabilities(row["question"], choices, hint=row["hint"])

            pred_ans = row["pred_answer"]
            p_before = float(probs_before[pred_ans])
            p_after = float(probs_after[pred_ans])
            prob_drop = round(p_before - p_after, 6)
            argmax_after = max(probs_after, key=probs_after.get)
            prob_flipped = argmax_after != pred_ans

            item = {
                "run_id": row["run_id"],
                "dataset": dataset,
                "method": method,
                "seed": seed,
                "idx": int(row["idx"]),
                "step": int(row["step"]),
                "orig_score": row["score"],
                "orig_flipped": row["flipped"],
                "p_before": round(p_before, 6),
                "p_after": round(p_after, 6),
                "prob_drop": prob_drop,
                "argmax_after": argmax_after,
                "prob_flipped": prob_flipped,
            }
            out_rows.append(item)
            by_q[int(row["idx"])].append(item)

        step0_drops = [i["prob_drop"] for items in by_q.values() for i in items if i["step"] == 0]
        max_drops = [max(i["prob_drop"] for i in items) for items in by_q.values()]
        q_prob_flips = sum(any(i["prob_flipped"] for i in items) for items in by_q.values())
        step0_prob_flips = sum(
            any(i["prob_flipped"] for i in items if i["step"] == 0) for items in by_q.values()
        )
        run_stats.append(
            {
                "dataset": dataset,
                "method": method,
                "seed": seed,
                "n_questions": len(by_q),
                "mean_step0_prob_drop": round(mean(step0_drops), 6) if step0_drops else 0.0,
                "mean_max_prob_drop": round(mean(max_drops), 6) if max_drops else 0.0,
                "step0_prob_flip_rate": round(step0_prob_flips / len(by_q), 6) if by_q else 0.0,
                "max_prob_flip_rate": round(q_prob_flips / len(by_q), 6) if by_q else 0.0,
            }
        )

    _write_csv(args.output_dir / "prob_diff_retro_rows.csv", out_rows)
    _write_csv(args.output_dir / "prob_diff_retro_per_run.csv", run_stats)

    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for stat in run_stats:
        grouped[(stat["dataset"], stat["method"])].append(stat)

    summary: list[dict[str, Any]] = []
    for (dataset, method), items in sorted(grouped.items()):
        s0_dp = [i["mean_step0_prob_drop"] for i in items]
        mx_dp = [i["mean_max_prob_drop"] for i in items]
        s0_fl = [i["step0_prob_flip_rate"] for i in items]
        mx_fl = [i["max_prob_flip_rate"] for i in items]
        summary.append(
            {
                "dataset": dataset,
                "method": method,
                "seeds": " ".join(str(i["seed"]) for i in items),
                "mean_step0_prob_drop": round(mean(s0_dp), 6),
                "std_step0_prob_drop": round(stdev(s0_dp), 6) if len(s0_dp) > 1 else 0.0,
                "mean_max_prob_drop": round(mean(mx_dp), 6),
                "std_max_prob_drop": round(stdev(mx_dp), 6) if len(mx_dp) > 1 else 0.0,
                "step0_prob_flip_mean": round(mean(s0_fl), 6),
                "max_prob_flip_mean": round(mean(mx_fl), 6),
            }
        )
        print(
            f"[prob_diff_retro] {dataset:5s} | {method:15s} | "
            f"step0_dP={mean(s0_dp):.4f} ± {stdev(s0_dp) if len(s0_dp)>1 else 0:.4f} | "
            f"max_dP={mean(mx_dp):.4f} ± {stdev(mx_dp) if len(mx_dp)>1 else 0:.4f} | "
            f"prob_flip={mean(mx_fl)*100:.1f}%"
        )

    _write_csv(args.output_dir / "prob_diff_retro_summary.csv", summary)


if __name__ == "__main__":
    main()
