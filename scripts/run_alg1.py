#!/usr/bin/env python3
"""Run FaithLM Algorithm 1 (supports --mock for Gate G1 end-to-end testing)."""

from __future__ import annotations

import argparse
import hashlib
import logging
from datetime import datetime, timezone
from pathlib import Path

from faithlm.config import compute_config_hash, load_config
from faithlm.data import load_dataset_records
from faithlm.fidelity import INVALID_FLIP_SCORE
from faithlm.improvements.hint_filter import (
    DEFAULT_HINT_FILTER_MAX_RETRIES,
    DEFAULT_HINT_FILTER_MODEL,
    DEFAULT_HINT_FILTER_THRESHOLD,
)
from faithlm.io import read_jsonl
from faithlm.mock import explain as mock_explain
from faithlm.mock import fidelity as mock_fidelity
from faithlm.mock import load_mock_samples
from faithlm.mock import predict as mock_predict
from faithlm.models.target import CHOICE_PARSER_VERSION, get_target_model
from faithlm.optimize import run_algorithm_1


def parse_args(*, baseline_only: bool = False) -> argparse.Namespace:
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
        "--samples",
        type=Path,
        help="Read normalized live samples from JSONL instead of downloading the dataset.",
    )
    baselines = ("selfexp", "selfconsistency")
    parser.add_argument("--method", choices=baselines if baseline_only else ("alg1", *baselines),
                        default=None if baseline_only else "alg1", required=baseline_only)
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


def main(*, baseline_only: bool = False) -> None:
    args = parse_args(baseline_only=baseline_only)
    cfg = load_config(args.config)
    if args.seed is not None:
        cfg["seed"] = int(args.seed)
    if args.samples:
        if args.mock:
            raise ValueError("--samples is for live inference. Mock reads data/golden20.jsonl.")
        cfg["samples_sha256"] = hashlib.sha256(args.samples.read_bytes()).hexdigest()
    if args.method != "alg1":
        cfg["method"] = args.method
        cfg["steps"] = 1
        if not cfg["separate_hint_model"]:
            cfg["hint_model"] = cfg["explainer_model"]
        cfg["separate_hint_model"] = True
        cfg["explainer_model"] = cfg["target_model"]

    if not args.mock:
        cfg["choice_parser"] = CHOICE_PARSER_VERSION
        if cfg["use_hint_filter"]:
            cfg.setdefault("hint_filter_model", DEFAULT_HINT_FILTER_MODEL)
            cfg.setdefault("hint_filter_threshold", DEFAULT_HINT_FILTER_THRESHOLD)
            cfg.setdefault("hint_filter_max_retries", DEFAULT_HINT_FILTER_MAX_RETRIES)
    cfg_hash = compute_config_hash(cfg)
    date_str = datetime.now(timezone.utc).strftime("%Y%m%d")
    mode_tag = f"mock{args.method}" if args.mock and args.method != "alg1" else "mock" if args.mock else args.method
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
            predict_fn=mock_predict,
            output_path=out_path,
            run_id=run_id,
            resume=not args.no_resume,
        )
    else:
        if cfg["score_mode"] not in ("flip", "prob_diff"):
            raise ValueError("Live Algorithm 1 requires score_mode in ('flip', 'prob_diff').")
        if args.samples:
            samples = [
                row for row in read_jsonl(args.samples)
                if row["dataset"] == cfg["dataset"] and cfg["idx_start"] <= row["idx"] < cfg["idx_end"]
            ]
            if {row["idx"] for row in samples} != set(range(cfg["idx_start"], cfg["idx_end"])):
                raise ValueError("Sample file does not cover the configured dataset and index slice.")
            if len(samples) != cfg["idx_end"] - cfg["idx_start"]:
                raise ValueError("Sample file contains duplicate indices in the configured slice.")
            samples.sort(key=lambda row: row["idx"])
        else:
            samples = load_dataset_records(cfg["dataset"], cfg["idx_start"], cfg["idx_end"])
        target = get_target_model(cfg)

        def predict_sample(sample: dict, _cfg: dict) -> str:
            if cfg["score_mode"] == "prob_diff":
                probs = target.answer_probabilities(sample["question"], sample["choices"])
                sample["_probs_before"] = probs
                return max(probs, key=probs.get)
            return target.predict(sample["question"], sample["choices"])

        out_path.parent.mkdir(parents=True, exist_ok=True)
        prompt_path = out_path.with_suffix(".prompts.jsonl")
        prompt_logger = logging.getLogger("faithlm.prompts")
        prompt_logger.setLevel(logging.INFO)
        prompt_handler = logging.FileHandler(prompt_path, encoding="utf-8")
        prompt_logger.addHandler(prompt_handler)

        filter_logger = logging.getLogger("faithlm.hint_filter")
        filter_handler = None
        filter_path = None
        if cfg["use_hint_filter"]:
            filter_path = out_path.with_suffix(".hint_filter.jsonl")
            filter_logger.setLevel(logging.INFO)
            filter_handler = logging.FileHandler(filter_path, encoding="utf-8")
            filter_logger.addHandler(filter_handler)
        try:
            records = run_algorithm_1(
                samples,
                cfg,
                predict_fn=predict_sample,
                output_path=out_path,
                run_id=run_id,
                resume=not args.no_resume,
            )
        finally:
            prompt_logger.removeHandler(prompt_handler)
            prompt_handler.close()
            if filter_handler is not None:
                filter_logger.removeHandler(filter_handler)
                filter_handler.close()
        print(f"[run_alg1] prompts={prompt_path}")
        if filter_path is not None:
            print(f"[run_alg1] hint_filter={filter_path}")

    num_samples = len({r["idx"] for r in records})
    valid_pairs = [
        r for r in records
        if bool(r["pred_answer"] and r["new_answer"])
        and not (r["score_mode"] == "flip" and r["score"] == INVALID_FLIP_SCORE)
    ]
    valid_samples = len({r["idx"] for r in valid_pairs})
    flipped_pairs = sum(r["flipped"] for r in valid_pairs)
    flipped_samples = len({r["idx"] for r in records if r["flipped"]})
    invalid_before = sum(not r["pred_answer"] for r in records)
    invalid_after = len(records) - len(valid_pairs) - invalid_before
    print(
        f"[run_alg1] run_id={run_id} | config_hash={cfg_hash} | "
        f"new_samples={num_samples} | new_records={len(records)} | "
        f"flipped_samples={flipped_samples}/{valid_samples} | flipped_pairs={flipped_pairs}/{len(valid_pairs)} | "
        f"invalid_before={invalid_before} | invalid_after={invalid_after} | output={out_path}"
    )


if __name__ == "__main__":
    main()
