#!/usr/bin/env python3
"""Summarize per-sample flip, invalid predictions, and trajectories from JSONL."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

from faithlm.fidelity import INVALID_FLIP_SCORE
from faithlm.io import read_jsonl


def summarize(path: Path, minimum_steps: int = 1) -> tuple[dict, list[dict]]:
    records = read_jsonl(path, validate=True)
    if not records or {row["score_mode"] for row in records} != {"flip"}:
        raise ValueError(f"{path}: expected nonempty flip JSONL.")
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
            score = float(flipped) if valid else INVALID_FLIP_SCORE
            if row["score"] != score or row["flipped"] != flipped:
                raise ValueError(f"{path}: inconsistent flip record for idx={row['idx']} step={row['step']}.")

    valid = [row for row in records if row["score"] != INVALID_FLIP_SCORE]
    valid_ids = {row["idx"] for row in valid}
    flipped_ids = {row["idx"] for row in valid if row["flipped"]}
    method = first["run_id"].split("_", 2)[1]
    run = {key: first[key] for key in fields} | {
        "method": method,
        "samples": len(samples),
        "valid_samples": len(valid_ids),
        "flipped_samples": len(flipped_ids),
        "valid_pairs": len(valid),
        "flipped_pairs": sum(row["flipped"] for row in valid),
        "invalid_before": sum(not row["pred_answer"] for row in records),
        "invalid_after": sum(bool(row["pred_answer"]) and not row["new_answer"] for row in records),
        "flip_rate": len(flipped_ids) / len(valid_ids) if valid_ids else None,
    }
    curve = []
    for step in range(max(minimum_steps, max(len(rows) for rows in samples.values()))):
        eligible = [row for row in valid if row["step"] <= step]
        denominator = len({row["idx"] for row in eligible})
        numerator = len({row["idx"] for row in eligible if row["flipped"]})
        curve.append({key: run[key] for key in (*fields, "method")} | {
            "step": step + 1, "valid_samples": denominator, "flipped_samples": numerator,
            "flip_rate": numerator / denominator if denominator else None,
        })
    return run, curve


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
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
        if path.name.endswith(".prompts.jsonl"):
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
        groups[row["dataset"], row["method"]].append(row)
    comparison = []
    for (dataset, method), rows in sorted(groups.items()):
        seeds = [row["seed"] for row in rows]
        if len(set(seeds)) != len(seeds):
            raise ValueError(f"Several {dataset}/{method} runs share a seed. Choose one per seed.")
        rates = [row["flip_rate"] for row in rows if row["flip_rate"] is not None]
        comparison.append({
            "dataset": dataset, "method": method, "seeds": " ".join(map(str, sorted(seeds))),
            "seeds_with_valid_pairs": len(rates), "mean": mean(rates) if rates else None,
            "sample_std": stdev(rates) if len(rates) > 1 else None,
        })
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "runs.csv", summaries)
    write_csv(output / "curves.csv", curves)
    write_csv(output / "comparison.csv", comparison)
    for row in summaries:
        print(
            f"{row['dataset']} {row['method']} seed={row['seed']} "
            f"flip={row['flipped_samples']}/{row['valid_samples']} samples, "
            f"{row['flipped_pairs']}/{row['valid_pairs']} pairs | "
            f"invalid before={row['invalid_before']} after={row['invalid_after']}"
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
                    [row["step"] for row in rows], [row["flip_rate"] for row in rows],
                    marker=".", label=f"{summary['method']} seed {summary['seed']}",
                )
            ax.set(xlabel="Step", ylabel="Cumulative sample flip rate", ylim=(0, 1), title=dataset)
            ax.legend()
            fig.savefig(output / f"{dataset}.png", dpi=180)
            plt.close(fig)


if __name__ == "__main__":
    main()
