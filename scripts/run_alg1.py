#!/usr/bin/env python3
"""Run FaithLM Algorithm 1 (supports --mock for Gate G1 end-to-end testing)."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path

from faithlm.config import compute_config_hash, load_config
from faithlm.data import load_dataset_records
from faithlm.mock import explain as mock_explain
from faithlm.mock import fidelity as mock_fidelity
from faithlm.mock import load_mock_samples
from faithlm.optimize import run_algorithm_1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run FaithLM Algorithm 1.")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/ecqa_pilot.yaml",
        help="Path to YAML config file.",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Use deterministic mock explain/fidelity and data/golden20.jsonl (Gate G1).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional seed override.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Optional explicit JSONL output path (defaults to <output_dir>/<run_id>.jsonl).",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Do not skip sample indices already present in the output JSONL.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    if args.seed is not None:
        cfg["seed"] = int(args.seed)

    cfg_hash = compute_config_hash(cfg)
    date_str = datetime.now(timezone.utc).strftime("%Y%m%d")
    mode_tag = "mock" if args.mock else "alg1"
    run_id = f"{date_str}_{mode_tag}_{cfg['dataset']}_seed{cfg['seed']}_{cfg_hash[:6]}"

    out_path = (
        Path(args.output)
        if args.output
        else Path(cfg["output_dir"]) / f"{run_id}.jsonl"
    )

    if args.mock:
        samples = load_mock_samples(cfg["dataset"], cfg["idx_start"], cfg["idx_end"])
        records = run_algorithm_1(
            samples,
            cfg,
            explain_fn=mock_explain,
            fidelity_fn=mock_fidelity,
            output_path=out_path,
            run_id=run_id,
            resume=not args.no_resume,
        )
    else:
        samples = load_dataset_records(cfg["dataset"], cfg["idx_start"], cfg["idx_end"])
        records = run_algorithm_1(
            samples,
            cfg,
            output_path=out_path,
            run_id=run_id,
            resume=not args.no_resume,
        )

    num_samples = len({r["idx"] for r in records})
    flipped_samples = len({r["idx"] for r in records if r["flipped"]})
    print(
        f"[run_alg1] run_id={run_id} | config_hash={cfg_hash} | "
        f"samples={num_samples} | records={len(records)} | "
        f"flipped_samples={flipped_samples}/{num_samples} | output={out_path}"
    )


if __name__ == "__main__":
    main()
