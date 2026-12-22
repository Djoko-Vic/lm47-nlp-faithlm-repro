#!/usr/bin/env python3
"""Offline audit of Self-consistency CoT fallback rates (Task A4b).

Reads ``WARNING:faithlm.baselines.selfconsistency:...no CoT rationale`` lines from
each run's latest ``console.log``, cross-checks total question counts and
explanation identity against ``raw/<run>.jsonl`` and the paired SelfExp JSONL,
and records ``INFO`` vote histograms whenever they were logged.
"""

from __future__ import annotations

import argparse
import ast
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from faithlm.io import read_jsonl

_VOTES_RE = re.compile(
    r"INFO:faithlm\.baselines\.selfconsistency:(\w+)\s+idx=(\d+)\s+CoT votes:\s+Counter\((.*)\)"
)
_FALLBACK_RE = re.compile(
    r"WARNING:faithlm\.baselines\.selfconsistency:(\w+)\s+idx=(\d+)\s+no CoT rationale"
)


def parse_console_log(log_path: Path) -> dict[str, Any]:
    """Extract CoT fallback indices and optional vote counters from one console log."""
    votes_by_idx: dict[int, dict[str, int]] = {}
    fallbacks: set[int] = set()
    dataset: str | None = None

    for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
        m_vote = _VOTES_RE.search(line)
        if m_vote:
            dataset = m_vote.group(1)
            idx = int(m_vote.group(2))
            raw_dict = m_vote.group(3).strip()
            votes_by_idx[idx] = ast.literal_eval(raw_dict) if raw_dict else {}
            continue
        m_fb = _FALLBACK_RE.search(line)
        if m_fb:
            dataset = m_fb.group(1)
            fallbacks.add(int(m_fb.group(2)))

    return {
        "dataset": dataset,
        "log_path": str(log_path),
        "cot_vote_info_logged": bool(votes_by_idx),
        "votes_by_idx": votes_by_idx,
        "fallback_indices": sorted(fallbacks),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base-dir",
        type=Path,
        default=Path("results/comparison_20_b0587dab44bf"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/verification/selfconsistency_fallback_audit.json"),
    )
    args = parser.parse_args()

    attempts_dir = args.base_dir / "attempts"
    raw_dir = args.base_dir / "raw"
    per_run: list[dict[str, Any]] = []

    for run_dir in sorted(attempts_dir.glob("*selfconsistency*")):
        attempt_logs = sorted(run_dir.glob("*/console.log"))
        if not attempt_logs:
            continue
        latest_log = attempt_logs[-1]
        parsed = parse_console_log(latest_log)
        votes_by_idx = parsed.pop("votes_by_idx")
        fallback_set = set(parsed["fallback_indices"])
        run_name = run_dir.name
        m_seed = re.search(r"_(\d+)$", run_name)
        seed = int(m_seed.group(1)) if m_seed else None

        sc_jsonl = raw_dir / f"{run_name}.jsonl"
        se_jsonl = raw_dir / f"{run_name.replace('selfconsistency', 'selfexp')}.jsonl"
        all_indices: list[int] = []
        exact_selfexp_matches = 0
        non_fb_selfexp_matches = 0
        non_fb_cot_samples: list[dict[str, Any]] = []

        if sc_jsonl.exists():
            sc_rows = read_jsonl(sc_jsonl)
            sc_exps = {int(r["idx"]): r["explanation"] for r in sc_rows}
            all_indices = sorted(sc_exps)
            if not parsed["dataset"] and sc_rows:
                parsed["dataset"] = sc_rows[0]["dataset"]
            if se_jsonl.exists():
                se_exps = {int(r["idx"]): r["explanation"] for r in read_jsonl(se_jsonl)}
                exact_selfexp_matches = sum(
                    1 for idx in fallback_set if sc_exps.get(idx) == se_exps.get(idx)
                )
                non_fb_selfexp_matches = sum(
                    1 for idx in all_indices if idx not in fallback_set and sc_exps.get(idx) == se_exps.get(idx)
                )
            for idx in all_indices:
                if idx not in fallback_set:
                    non_fb_cot_samples.append(
                        {"idx": idx, "explanation_preview": sc_exps[idx][:160]}
                    )
        else:
            all_indices = sorted(set(votes_by_idx) | fallback_set)

        total_q = len(all_indices)
        fb_total = len(fallback_set)
        entry: dict[str, Any] = {
            "run_name": run_name,
            "dataset": parsed["dataset"],
            "seed": seed,
            "log_path": parsed["log_path"],
            "cot_vote_info_logged": parsed["cot_vote_info_logged"],
            "total_questions": total_q,
            "fallback_total": fb_total,
            "fallback_rate": round(fb_total / total_q, 6) if total_q else 0.0,
            "non_fallback_cot_used": total_q - fb_total,
            "fallback_indices": sorted(fallback_set),
            "non_fallback_indices": [idx for idx in all_indices if idx not in fallback_set],
            "fallback_exact_match_with_selfexp": exact_selfexp_matches,
            "non_fallback_exact_match_with_selfexp": non_fb_selfexp_matches,
            "non_fallback_samples": non_fb_cot_samples,
        }
        if parsed["cot_vote_info_logged"]:
            empty_votes = sum(1 for v in votes_by_idx.values() if not v)
            mismatch = sum(1 for idx in fallback_set if votes_by_idx.get(idx))
            valid_paths = sum(sum(v.values()) for v in votes_by_idx.values())
            hist = Counter(sum(v.values()) for v in votes_by_idx.values())
            entry.update(
                {
                    "fallback_zero_valid_cot_paths": empty_votes,
                    "fallback_mismatch_with_greedy_answer": mismatch,
                    "total_valid_cot_paths": valid_paths,
                    "max_possible_cot_paths": total_q * 5,
                    "cot_parse_yield": round(valid_paths / (total_q * 5), 6) if total_q else 0.0,
                    "parsed_paths_histogram": {str(k): hist.get(k, 0) for k in range(6)},
                }
            )
        per_run.append(entry)

    by_dataset: dict[str, dict[str, Any]] = {}
    for ds in sorted({r["dataset"] for r in per_run if r["dataset"]}):
        sub = [r for r in per_run if r["dataset"] == ds]
        total_q = sum(r["total_questions"] for r in sub)
        fb_total = sum(r["fallback_total"] for r in sub)
        fb_match = sum(r["fallback_exact_match_with_selfexp"] for r in sub)
        stats: dict[str, Any] = {
            "runs": len(sub),
            "total_question_seeds": total_q,
            "fallback_total": fb_total,
            "fallback_rate": round(fb_total / total_q, 6) if total_q else 0.0,
            "non_fallback_cot_used": total_q - fb_total,
            "fallback_exact_match_with_selfexp": fb_match,
            "cot_vote_info_logged": all(r["cot_vote_info_logged"] for r in sub),
        }
        if stats["cot_vote_info_logged"]:
            stats["fallback_zero_valid_cot_paths"] = sum(r["fallback_zero_valid_cot_paths"] for r in sub)
            stats["fallback_mismatch_with_greedy_answer"] = sum(
                r["fallback_mismatch_with_greedy_answer"] for r in sub
            )
        by_dataset[ds] = stats

    grand_q = sum(v["total_question_seeds"] for v in by_dataset.values())
    grand_fb = sum(v["fallback_total"] for v in by_dataset.values())
    grand_match = sum(v["fallback_exact_match_with_selfexp"] for v in by_dataset.values())

    report = {
        "source_dir": str(args.base_dir),
        "notes": (
            "In v3 Colab logs, INFO-level CoT vote counters were suppressed by the root logger; "
            "only WARNING fallback lines were emitted. Total question counts and exact explanation "
            "matches were verified directly against raw JSONL outputs."
        ),
        "overall": {
            "total_question_seeds": grand_q,
            "fallback_total": grand_fb,
            "fallback_rate": round(grand_fb / grand_q, 6) if grand_q else 0.0,
            "non_fallback_cot_used": grand_q - grand_fb,
            "fallback_exact_match_with_selfexp": grand_match,
            "cot_vote_info_logged": all(v["cot_vote_info_logged"] for v in by_dataset.values()),
        },
        "by_dataset": by_dataset,
        "per_run": per_run,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[audit_sc] Wrote {args.output}")
    print(
        f"[audit_sc] Overall fallback: {grand_fb}/{grand_q} ({report['overall']['fallback_rate']*100:.1f}%) | "
        f"non_fallback_cot={grand_q - grand_fb} | "
        f"exact_match_with_selfexp={grand_match}/{grand_fb} | "
        f"info_votes_logged={report['overall']['cot_vote_info_logged']}"
    )
    for ds, stats in by_dataset.items():
        print(
            f"[audit_sc]   {ds}: fallback={stats['fallback_total']}/{stats['total_question_seeds']} "
            f"({stats['fallback_rate']*100:.1f}%) | non_fallback_cot={stats['non_fallback_cot_used']} | "
            f"exact_match_selfexp={stats['fallback_exact_match_with_selfexp']}/{stats['fallback_total']}"
        )


if __name__ == "__main__":
    main()
