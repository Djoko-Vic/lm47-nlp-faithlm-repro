#!/usr/bin/env python3
"""Evaluate ECQA explanation truthfulness against human rationales (Task A2).

Uses:
1. RoBERTa-Large NLI (`ynie/roberta-large-snli_mnli_fever_anli_R1_R2_R3-nli`)
2. XLNet-Large NLI (`ynie/xlnet-large-cased-snli_mnli_fever_anli_R1_R2_R3-nli`)
3. Local LLM judge (`Qwen/Qwen3-8B`, greedy, `enable_thinking=False`) with the
   corrected Paper Table 9 prompt (DECISIONS.md D13).
"""

from __future__ import annotations

import argparse
import csv
import gc
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev
from typing import Any

from faithlm.eval.hint_quality import DEFAULT_NLI_EVAL_MODELS, get_nli_classifier
from faithlm.eval.truthfulness import (
    build_truthfulness_judge_prompt,
    extract_ecqa_human_rationales,
    map_nli_to_truthfulness,
    parse_truthfulness_grade,
    select_final_explanations,
)
from faithlm.io import read_jsonl
from faithlm.models.explainer import ExplainerModel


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
    return slug.replace("-", "_")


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
    parser.add_argument(
        "--benchmark",
        type=Path,
        default=Path("data/benchmark500.jsonl"),
    )
    parser.add_argument(
        "--rationales",
        type=Path,
        default=Path("data/ecqa20_human_rationale.jsonl"),
    )
    parser.add_argument("--output-dir", type=Path, default=Path("reports/verification"))
    parser.add_argument("--num-samples", type=int, default=20)
    parser.add_argument("--nli-models", nargs="+", default=list(DEFAULT_NLI_EVAL_MODELS))
    parser.add_argument("--judge-model", type=str, default="Qwen/Qwen3-8B")
    parser.add_argument("--skip-llm-judge", action="store_true")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--disable-tf32", action="store_true", default=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    if args.rationales.exists():
        rationale_rows = read_jsonl(args.rationales)
    else:
        rationale_rows = extract_ecqa_human_rationales(
            args.benchmark, args.rationales, n=args.num_samples
        )
    human_map = {int(r["idx"]): str(r["human_rationale"]) for r in rationale_rows}

    eval_rows: list[dict[str, Any]] = []
    for path in sorted(args.raw_dir.glob("*.jsonl")):
        if path.name.endswith((".prompts.jsonl", ".hint_filter.jsonl")):
            continue
        selected = select_final_explanations(path)
        for row in selected:
            if row["dataset"] != "ecqa" or int(row["idx"]) not in human_map:
                continue
            method = row["run_id"].split("_", 2)[1]
            eval_rows.append(
                {
                    "run_id": row["run_id"],
                    "method": method,
                    "seed": int(row["seed"]),
                    "idx": int(row["idx"]),
                    "step": int(row["step"]),
                    "explanation": row["explanation"],
                    "human_rationale": human_map[int(row["idx"])],
                }
            )

    if not eval_rows:
        raise ValueError(f"No ECQA final explanations found in {args.raw_dir}.")

    pairs = [(r["human_rationale"], r["explanation"]) for r in eval_rows]
    evaluator_cols: list[str] = []

    for model_id in args.nli_models:
        col = _short_name(model_id)
        evaluator_cols.append(col)
        clf = get_nli_classifier(model_id, disable_tf32=args.disable_tf32)
        preds = clf.predict_pairs(pairs, batch_size=args.batch_size)
        for row, pred in zip(eval_rows, preds):
            row[f"{col}_grade"] = map_nli_to_truthfulness(pred["label"])
            row[f"{col}_p_entail"] = round(float(pred["entailment"]), 6)
        _release_cuda_cache()

    if not args.skip_llm_judge:
        _release_cuda_cache()
        col = "qwen3_judge"
        evaluator_cols.append(col)
        judge = ExplainerModel(
            args.judge_model,
            temperature=0.0,
            top_p=1.0,
            disable_tf32=args.disable_tf32,
        )
        for row in eval_rows:
            prompt = build_truthfulness_judge_prompt(row["explanation"], row["human_rationale"])
            raw_reply = judge.generate(prompt, max_new_tokens=12, seed=42)
            row[f"{col}_raw"] = raw_reply
            row[f"{col}_grade"] = parse_truthfulness_grade(raw_reply)

    _write_csv(args.output_dir / "ecqa_truthfulness_rows.csv", eval_rows)

    # Aggregate mean ± SD of "similar" rate across seeds per (method, evaluator)
    per_run: dict[tuple[str, str, int], list[str]] = defaultdict(list)
    for row in eval_rows:
        for col in evaluator_cols:
            per_run[(row["method"], col, row["seed"])].append(row[f"{col}_grade"])

    grouped: dict[tuple[str, str], list[dict[str, float]]] = defaultdict(list)
    for (method, col, seed), grades in sorted(per_run.items()):
        n = len(grades)
        grouped[(method, col)].append(
            {
                "seed": seed,
                "n": n,
                "similar": sum(g == "similar" for g in grades) / n,
                "dissimilar": sum(g == "dissimilar" for g in grades) / n,
                "non_relevant": sum(g == "non_relevant" for g in grades) / n,
                "invalid": sum(g == "invalid" for g in grades) / n,
            }
        )

    summary_rows: list[dict[str, Any]] = []
    for (method, col), seed_stats in sorted(grouped.items()):
        sim_rates = [s["similar"] for s in seed_stats]
        dis_rates = [s["dissimilar"] for s in seed_stats]
        non_rates = [s["non_relevant"] for s in seed_stats]
        inv_rates = [s["invalid"] for s in seed_stats]
        entry = {
            "method": method,
            "evaluator": col,
            "seeds": " ".join(str(s["seed"]) for s in seed_stats),
            "mean_similar": round(mean(sim_rates), 6),
            "std_similar": round(stdev(sim_rates), 6) if len(sim_rates) > 1 else 0.0,
            "mean_dissimilar": round(mean(dis_rates), 6),
            "mean_non_relevant": round(mean(non_rates), 6),
            "mean_invalid": round(mean(inv_rates), 6),
        }
        summary_rows.append(entry)
        print(
            f"[eval_truthfulness] {method:15s} | {col:12s} | "
            f"similar={entry['mean_similar']*100:5.1f}% ± {entry['std_similar']*100:4.1f}% | "
            f"dissimilar={entry['mean_dissimilar']*100:5.1f}% | "
            f"non_relevant={entry['mean_non_relevant']*100:5.1f}%"
        )

    _write_csv(args.output_dir / "ecqa_truthfulness_summary.csv", summary_rows)


if __name__ == "__main__":
    main()
