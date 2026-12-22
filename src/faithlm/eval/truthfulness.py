"""Truthfulness evaluation (Paper §4.3, Task A2).

Evaluates generated explanations against human ground-truth ECQA rationales using:
1. ``ynie/roberta-large-snli_mnli_fever_anli_R1_R2_R3-nli``
2. ``ynie/xlnet-large-cased-snli_mnli_fever_anli_R1_R2_R3-nli``
3. LLM judge (``Qwen/Qwen3-8B``, greedy, ``enable_thinking=False``) using the
   corrected Paper Table 9 prompt (DECISIONS.md D13: distinct G-1/G-2/G-3 labels).
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from faithlm.fidelity import INVALID_FLIP_SCORE
from faithlm.io import read_jsonl

# Corrected Table 9 prompt (DECISIONS.md D13: fixes duplicate "irrelevant contents").
TRUTHFULNESS_JUDGE_PROMPT_TEMPLATE = (
    "Given a user instruction and two AI assistant responses, your job is to classify "
    "whether the relation of two responses in S1 and S2 belongs to G-1, G-2, or G-3. "
    "The meaning of each class is as follows: "
    "(G-1) similar or relevant contents, "
    "(G-2) dissimilar or opposite contents, or "
    "(G-3) non-relevant contents. "
    "Judge responses holistically, paying special attention to whether the two responses "
    "share similar reasoning. Judge with only ONE class label as your final answer.\n"
    "S1: {derived}\n"
    "S2: {reference}\n"
    "Please ONLY respond in either G-1, G-2, or G-3; THERE SHOULD BE NO OTHER CONTENT "
    "INCLUDED IN YOUR RESPONSE."
)

_GRADE_RE = re.compile(r"\b(G-[123])\b", re.IGNORECASE)


def build_truthfulness_judge_prompt(derived_explanation: str, human_rationale: str) -> str:
    """Build the corrected Table 9 truthfulness evaluation prompt."""
    return TRUTHFULNESS_JUDGE_PROMPT_TEMPLATE.format(
        derived=derived_explanation.strip(),
        reference=human_rationale.strip(),
    )


def parse_truthfulness_grade(text: str) -> str:
    """Parse LLM-judge response into ``similar``, ``dissimilar``, ``non_relevant``, or ``invalid``."""
    match = _GRADE_RE.search(str(text))
    if not match:
        return "invalid"
    grade = match.group(1).upper()
    return {
        "G-1": "similar",
        "G-2": "dissimilar",
        "G-3": "non_relevant",
    }[grade]


def map_nli_to_truthfulness(nli_label: str) -> str:
    """Map canonical NLI label to truthfulness relation label."""
    return {
        "entailment": "similar",
        "contradiction": "dissimilar",
        "neutral": "non_relevant",
    }[nli_label]


def select_final_explanations(jsonl_path: Path) -> list[dict[str, Any]]:
    """Select the final valid step's explanation per sample ``idx`` (Paper §4.3).

    Falls back to the final step with a non-empty explanation if a sample had no
    valid intervention pair.
    """
    rows = read_jsonl(jsonl_path, validate=True)
    grouped: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[int(row["idx"])].append(row)

    selected: list[dict[str, Any]] = []
    for idx in sorted(grouped):
        sample_rows = sorted(grouped[idx], key=lambda r: int(r["step"]))
        valid_rows = [
            r for r in sample_rows
            if r.get("explanation")
            and bool(r.get("pred_answer") and r.get("new_answer"))
            and not (r.get("score_mode") == "flip" and float(r["score"]) == INVALID_FLIP_SCORE)
        ]
        if valid_rows:
            selected.append(valid_rows[-1])
        else:
            with_exp = [r for r in sample_rows if r.get("explanation")]
            if with_exp:
                selected.append(with_exp[-1])
    return selected


def extract_ecqa_human_rationales(
    benchmark_path: Path,
    output_path: Path,
    *,
    n: int = 20,
) -> list[dict[str, Any]]:
    """Extract and verify ECQA human rationales aligned with ``benchmark500.jsonl``.

    Uses ``taskB`` (full human explanation paragraph) and falls back to joining
    ``taskA_pos`` when ``taskB`` is empty. Writes a JSONL file plus SHA-256 manifest.
    """
    from datasets import load_dataset

    bench_ecqa = {
        int(row["idx"]): row
        for row in read_jsonl(benchmark_path)
        if row["dataset"] == "ecqa" and 0 <= int(row["idx"]) < n
    }
    if len(bench_ecqa) != n:
        raise ValueError(f"Expected {n} ECQA rows in {benchmark_path}, found {len(bench_ecqa)}.")

    ds = load_dataset("yangdong/ecqa")["train"]
    extracted: list[dict[str, Any]] = []
    for idx in range(n):
        raw = ds[idx]
        bench = bench_ecqa[idx]
        bench_stem = str(bench["question"]).rsplit("\n### Choices:", 1)[0].strip()
        raw_stem = str(raw["q_text"]).strip()
        if bench_stem != raw_stem:
            raise ValueError(
                f"ECQA idx={idx} stem mismatch between benchmark ({bench_stem!r}) "
                f"and yangdong/ecqa ({raw_stem!r})."
            )
        task_b = str(raw.get("taskB") or "").strip()
        task_a_pos = raw.get("taskA_pos") or []
        if isinstance(task_a_pos, list):
            pos_joined = " ".join(str(x).strip() for x in task_a_pos if str(x).strip())
        else:
            pos_joined = str(task_a_pos).strip()
        rationale = task_b if task_b else pos_joined
        source_field = "taskB" if task_b else "taskA_pos"
        extracted.append(
            {
                "dataset": "ecqa",
                "idx": idx,
                "question_stem": raw_stem,
                "gt_answer": str(bench["gt_answer"]),
                "human_rationale": rationale,
                "source_field": source_field,
            }
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fh:
        for row in extracted:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    digest = hashlib.sha256(output_path.read_bytes()).hexdigest()
    manifest_path = output_path.with_suffix(".manifest.json")
    manifest_path.write_text(
        json.dumps(
            {
                "hub_dataset": "yangdong/ecqa",
                "split": "train",
                "rows": f"[0, {n})",
                "file": output_path.name,
                "sha256": digest,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return extracted


def evaluate_truthfulness(records: list[dict[str, Any]], cfg: dict[str, Any]) -> dict[str, Any]:
    """Compare generated explanations against human ground-truth rationales."""
    from faithlm.eval.hint_quality import DEFAULT_NLI_EVAL_MODELS, get_nli_classifier

    rationales = cfg.get("human_rationales", {})
    pairs = [
        (str(rationales[int(r["idx"])]), str(r["explanation"]))
        for r in records
        if int(r["idx"]) in rationales and r.get("explanation")
    ]
    model_names = cfg.get("nli_eval_models", list(DEFAULT_NLI_EVAL_MODELS))
    summary: dict[str, Any] = {}
    for model_name in model_names:
        preds = get_nli_classifier(model_name).predict_pairs(pairs)
        mapped = [map_nli_to_truthfulness(p["label"]) for p in preds]
        total = len(mapped)
        summary[model_name.split("/")[-1]] = {
            "n": total,
            "similar_rate": (sum(m == "similar" for m in mapped) / total) if total else 0.0,
            "dissimilar_rate": (sum(m == "dissimilar" for m in mapped) / total) if total else 0.0,
            "non_relevant_rate": (sum(m == "non_relevant" for m in mapped) / total) if total else 0.0,
        }
    return summary
