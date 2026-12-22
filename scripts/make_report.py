#!/usr/bin/env python3
"""Summarize per-sample flip, prob_diff, invalid predictions, and trajectories from JSONL."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

from faithlm.fidelity import INVALID_FLIP_SCORE
from faithlm.io import read_jsonl


def _is_valid_row(row: dict) -> bool:
    if not (row["pred_answer"] and row["new_answer"]):
        return False
    if row["score_mode"] == "flip" and float(row["score"]) == INVALID_FLIP_SCORE:
        return False
    return True


def summarize(path: Path, minimum_steps: int = 1) -> tuple[dict, list[dict]]:
    records = read_jsonl(path, validate=True)
    if not records:
        raise ValueError(f"{path}: expected nonempty JSONL.")
    modes = {row["score_mode"] for row in records}
    if len(modes) != 1 or next(iter(modes)) not in {"flip", "prob_diff"}:
        raise ValueError(f"{path}: expected single score_mode in {{'flip', 'prob_diff'}}, got {modes}.")
    score_mode = next(iter(modes))

    first = records[0]
    fields = ("run_id", "config_hash", "seed", "dataset")
    if any(any(row[key] != first[key] for key in fields) for row in records):
        raise ValueError(f"{path}: contains multiple runs.")
    samples = defaultdict(list)
    for row in records:
        samples[row["idx"]].append(row)
    for rows in samples.values():
        rows.sort(key=lambda row: row["step"])
        if [row["step"] for row in rows] != list(range(len(rows))):
            raise ValueError(f"{path}: missing or duplicate step for idx={rows[0]['idx']}.")
        for row in rows:
            valid = bool(row["pred_answer"] and row["new_answer"])
            flipped = valid and row["pred_answer"] != row["new_answer"]
            if score_mode == "flip":
                score = float(flipped) if valid else INVALID_FLIP_SCORE
                if row["score"] != score or row["flipped"] != flipped:
                    raise ValueError(
                        f"{path}: inconsistent flip record for idx={row['idx']} step={row['step']}."
                    )
            else:
                if row["flipped"] != flipped:
                    raise ValueError(
                        f"{path}: inconsistent prob_diff flip flag for idx={row['idx']} step={row['step']}."
                    )

    valid = [row for row in records if _is_valid_row(row)]
    valid_ids = {row["idx"] for row in valid}
    flipped_ids = {row["idx"] for row in valid if row["flipped"]}
    method = first["run_id"].split("_", 2)[1]

    run = {key: first[key] for key in fields} | {
        "method": method,
        "score_mode": score_mode,
        "samples": len(samples),
        "valid_samples": len(valid_ids),
        "flipped_samples": len(flipped_ids),
        "valid_pairs": len(valid),
        "flipped_pairs": sum(row["flipped"] for row in valid),
        "invalid_before": sum(not row["pred_answer"] for row in records),
        "invalid_after": sum(bool(row["pred_answer"]) and not row["new_answer"] for row in records),
        "flip_rate": len(flipped_ids) / len(valid_ids) if valid_ids else None,
    }
    if score_mode == "prob_diff":
        step0_scores = [float(row["score"]) for row in valid if row["step"] == 0]
        max_scores = [
            max(float(r["score"]) for r in valid if r["idx"] == idx) for idx in sorted(valid_ids)
        ]
        run["mean_step0_score"] = mean(step0_scores) if step0_scores else None
        run["mean_max_score"] = mean(max_scores) if max_scores else None

    curve = []
    for step in range(max(minimum_steps, max(len(rows) for rows in samples.values()))):
        eligible = [row for row in valid if row["step"] <= step]
        eligible_ids = sorted({row["idx"] for row in eligible})
        denominator = len(eligible_ids)
        numerator = len({row["idx"] for row in eligible if row["flipped"]})
        point = {key: run[key] for key in (*fields, "method", "score_mode")} | {
            "step": step + 1,
            "valid_samples": denominator,
            "flipped_samples": numerator,
            "flip_rate": numerator / denominator if denominator else None,
        }
        if score_mode == "prob_diff":
            best_scores = [
                max(float(r["score"]) for r in eligible if r["idx"] == idx) for idx in eligible_ids
            ]
            point["best_score_so_far"] = mean(best_scores) if best_scores else None
        curve.append(point)
    return run, curve


def write_csv(path: Path, rows: list[dict]) -> None:
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate FaithLM runs into report artifacts.")
    parser.add_argument("--input-dir", type=str, default="results/raw")
    parser.add_argument("--output-dir", type=str, default="results/figures")
    parser.add_argument("--expected-samples", type=int, help="Expected sample count in each run.")
    parser.add_argument("--steps", type=int, default=20, help="Carry curves forward to at least this many steps.")
    parser.add_argument("--plot", action="store_true", help="Save per-seed curves using matplotlib.")
    args = parser.parse_args()
    summaries, curves = [], []
    for path in sorted(Path(args.input_dir).glob("*.jsonl")):
        if path.name.endswith((".prompts.jsonl", ".hint_filter.jsonl")):
            continue
        summary, curve = summarize(path, minimum_steps=args.steps)
        if args.expected_samples is not None and summary["samples"] != args.expected_samples:
            raise ValueError(f"{path}: expected {args.expected_samples} samples, got {summary['samples']}.")
        summaries.append(summary)
        curves.extend(curve)
    if not summaries:
        parser.error("No result JSONL files found.")
    if len({row["method"].startswith("mock") for row in summaries}) > 1:
        parser.error("Use separate input directories for mock and live results.")

    groups = defaultdict(list)
    for row in summaries:
        groups[row["dataset"], row["method"], row["score_mode"]].append(row)
    comparison = []
    for (dataset, method, score_mode), rows in sorted(groups.items()):
        seeds = [row["seed"] for row in rows]
        if len(set(seeds)) != len(seeds):
            raise ValueError(f"Several {dataset}/{method}/{score_mode} runs share a seed. Choose one per seed.")
        rates = [row["flip_rate"] for row in rows if row["flip_rate"] is not None]
        entry = {
            "dataset": dataset,
            "method": method,
            "score_mode": score_mode,
            "seeds": " ".join(map(str, sorted(seeds))),
            "seeds_with_valid_pairs": len(rates),
            "mean": mean(rates) if rates else None,
            "sample_std": stdev(rates) if len(rates) > 1 else None,
        }
        if score_mode == "prob_diff":
            s0 = [row["mean_step0_score"] for row in rows if row.get("mean_step0_score") is not None]
            mx = [row["mean_max_score"] for row in rows if row.get("mean_max_score") is not None]
            entry["mean_step0_score"] = mean(s0) if s0 else None
            entry["std_step0_score"] = stdev(s0) if len(s0) > 1 else None
            entry["mean_max_score"] = mean(mx) if mx else None
            entry["std_max_score"] = stdev(mx) if len(mx) > 1 else None
        comparison.append(entry)

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "runs.csv", summaries)
    write_csv(output / "curves.csv", curves)
    write_csv(output / "comparison.csv", comparison)
    for row in summaries:
        extra = ""
        if row["score_mode"] == "prob_diff":
            s0 = row.get("mean_step0_score")
            mx = row.get("mean_max_score")
            extra = (
                f" | step0_dP={s0:.4f}" if s0 is not None else " | step0_dP=n/a"
            ) + (f" max_dP={mx:.4f}" if mx is not None else " max_dP=n/a")
        print(
            f"{row['dataset']} {row['method']} [{row['score_mode']}] seed={row['seed']} "
            f"flip={row['flipped_samples']}/{row['valid_samples']} samples, "
            f"{row['flipped_pairs']}/{row['valid_pairs']} pairs | "
            f"invalid before={row['invalid_before']} after={row['invalid_after']}{extra}"
        )

    if args.plot:
        import matplotlib.pyplot as plt

        for dataset in sorted({row["dataset"] for row in curves}):
            fig, ax = plt.subplots(layout="constrained")
            for summary in summaries:
                if summary["dataset"] != dataset:
                    continue
                rows = [row for row in curves if row["run_id"] == summary["run_id"]]
                ax.plot(
                    [row["step"] for row in rows],
                    [row["flip_rate"] for row in rows],
                    marker=".",
                    label=f"{summary['method']}[{summary['score_mode']}] seed {summary['seed']}",
                )
            ax.set(xlabel="Step", ylabel="Cumulative sample flip rate", ylim=(0, 1), title=dataset)
            ax.legend()
            fig.savefig(output / f"{dataset}.png", dpi=180)
            plt.close(fig)


if __name__ == "__main__":
    main()
