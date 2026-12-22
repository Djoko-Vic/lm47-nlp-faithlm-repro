#!/usr/bin/env python3
"""Prepare a balanced manual audit of generated FaithLM hints."""

from __future__ import annotations

import argparse
import csv
import random
from collections import defaultdict
from pathlib import Path

from faithlm.io import read_jsonl


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--run-seed", type=int, default=42)
    parser.add_argument("--audit-seed", type=int, default=42)
    parser.add_argument("--per-dataset", type=int, default=50)
    args = parser.parse_args()
    if args.per_dataset < 1:
        parser.error("--per-dataset must be positive.")
    rng = random.Random(args.audit_seed)
    runs = {"ecqa": set(), "copa": set()}
    candidates = defaultdict(list)
    for path in sorted(args.input_dir.glob("*.jsonl")):
        if path.name.endswith(".prompts.jsonl"):
            continue
        for row in read_jsonl(path, validate=True):
            dataset = row["dataset"]
            if dataset not in runs or row["seed"] != args.run_seed or "_alg1_" not in row["run_id"]:
                continue
            runs[dataset].add(row["run_id"])
            if row["explanation"] and row["hint"]:
                candidates[dataset, row["idx"]].append(row)
    if any(len(ids) != 1 for ids in runs.values()):
        parser.error("Expected one selected FaithLM run per dataset.")
    rows = []
    for dataset in runs:
        indices = sorted(idx for name, idx in candidates if name == dataset)
        if len(indices) < args.per_dataset:
            parser.error(f"{dataset}: {len(indices)} questions have hints, need {args.per_dataset}.")
        for idx in rng.sample(indices, args.per_dataset):
            choices = sorted(candidates[dataset, idx], key=lambda item: item["step"])
            rows.append(rng.choice(choices))
    rng.shuffle(rows)
    fields = ["dataset", "idx", "run_id", "step", "question", "explanation", "hint", "judgment", "notes"]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Exported {len(rows)} hints to {args.output}. Fill judgment with contradiction, neutral, or agreement.")


if __name__ == "__main__":
    main()
