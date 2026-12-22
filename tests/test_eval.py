"""Offline unit tests for Part A evaluation helpers, placebo builder, and make_report."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from faithlm.eval.hint_quality import (
    NLIClassifier,
    agreement_summary,
    cohens_kappa,
    conditional_flip_stats,
    map_audit_label,
    normalize_nli_label,
)
from faithlm.eval.truthfulness import (
    build_truthfulness_judge_prompt,
    map_nli_to_truthfulness,
    parse_truthfulness_grade,
    select_final_explanations,
)
from faithlm.io import append_records
from scripts import make_report
from scripts.run_placebo_control import build_placebo_pairs


def _sample_record(
    *,
    run_id: str,
    idx: int,
    step: int,
    score_mode: str,
    pred_answer: str = "opt_a",
    new_answer: str = "opt_a",
    score: float = 0.0,
    flipped: bool = False,
    explanation: str = "exp",
    hint: str = "hint",
) -> dict:
    return {
        "run_id": run_id,
        "dataset": "ecqa",
        "idx": idx,
        "question": f"Q{idx}?\n### Choices: [choice]opt_a@ [choice]opt_b@",
        "gt_answer": "opt_a",
        "pred_answer": pred_answer,
        "step": step,
        "explanation": explanation,
        "hint": hint,
        "new_answer": new_answer,
        "score": score,
        "flipped": flipped,
        "score_mode": score_mode,
        "stop_rule": "paper",
        "target_model": "microsoft/phi-2",
        "explainer_model": "Qwen/Qwen3-8B",
        "hint_model": "Qwen/Qwen3-8B",
        "seed": 42,
        "config_hash": "abc123def456",
    }


class TestHintQualityHelpers(unittest.TestCase):
    def test_label_normalization_and_audit_mapping(self) -> None:
        self.assertEqual(normalize_nli_label("CONTRADICTION"), "contradiction")
        self.assertEqual(normalize_nli_label("entailment"), "entailment")
        self.assertEqual(normalize_nli_label("LABEL_NEUTRAL"), "neutral")
        with self.assertRaises(ValueError):
            normalize_nli_label("unknown_tag")

        self.assertEqual(map_audit_label("contradiction"), "contradiction")
        self.assertEqual(map_audit_label("neutral_or_mixed"), "neutral")
        self.assertEqual(map_audit_label("agreement"), "entailment")

    def test_cohens_kappa_and_agreement_summary(self) -> None:
        y = ["contradiction", "neutral", "entailment", "contradiction"]
        self.assertAlmostEqual(cohens_kappa(y, y), 1.0)
        y2 = ["contradiction", "contradiction", "entailment", "contradiction"]
        summary = agreement_summary(y, y2)
        self.assertEqual(summary["n"], 4)
        self.assertAlmostEqual(summary["acc_3class"], 0.75)
        self.assertGreater(summary["kappa_3class"], 0.5)
        self.assertAlmostEqual(summary["acc_binary_contra"], 0.75)

    def test_conditional_flip_stats(self) -> None:
        rows = [
            {"lbl": "contradiction", "flipped": True},
            {"lbl": "contradiction", "flipped": False},
            {"lbl": "entailment", "flipped": True},
            {"lbl": "neutral", "flipped": False},
        ]
        stats = conditional_flip_stats(rows, "lbl")
        self.assertEqual(stats["n_total"], 4)
        self.assertEqual(stats["n_contra"], 2)
        self.assertAlmostEqual(stats["contra_rate"], 0.5)
        self.assertEqual(stats["n_flips"], 2)
        self.assertEqual(stats["false_flip_count"], 1)
        self.assertAlmostEqual(stats["false_flip_share"], 0.5)
        self.assertAlmostEqual(stats["flip_rate_given_contra"], 0.5)
        self.assertAlmostEqual(stats["flip_rate_given_non_contra"], 0.5)

    def test_nli_classifier_falls_back_to_slow_tokenizer(self) -> None:
        fake_torch = MagicMock()
        fake_torch.cuda.is_available.return_value = True
        fake_torch.float32 = "float32"

        fake_model = MagicMock()
        fake_model.to.return_value.eval.return_value = fake_model
        fake_model.config.id2label = {0: "contradiction", 1: "neutral", 2: "entailment"}

        fake_tok = MagicMock()
        fake_transformers = MagicMock()
        fake_transformers.AutoTokenizer.from_pretrained.side_effect = [
            ValueError("Error parsing line b'\\x0e' in spiece.model"),
            fake_tok,
        ]
        fake_transformers.AutoModelForSequenceClassification.from_pretrained.return_value = fake_model

        clf = NLIClassifier("ynie/xlnet-large-cased-snli_mnli_fever_anli_R1_R2_R3-nli")
        with patch.dict(sys.modules, {"torch": fake_torch, "transformers": fake_transformers}):
            clf._ensure_loaded()

        self.assertIs(clf._tokenizer, fake_tok)
        self.assertEqual(fake_transformers.AutoTokenizer.from_pretrained.call_count, 2)
        second_call = fake_transformers.AutoTokenizer.from_pretrained.call_args_list[1]
        self.assertEqual(second_call.kwargs.get("use_fast"), False)
        model_call = fake_transformers.AutoModelForSequenceClassification.from_pretrained.call_args
        self.assertEqual(model_call.kwargs.get("torch_dtype"), "float32")


class TestTruthfulnessHelpers(unittest.TestCase):
    def test_prompt_fixes_duplicate_g2_g3_labels(self) -> None:
        prompt = build_truthfulness_judge_prompt("derived", "human")
        self.assertIn("(G-1) similar or relevant contents", prompt)
        self.assertIn("(G-2) dissimilar or opposite contents", prompt)
        self.assertIn("(G-3) non-relevant contents", prompt)

    def test_parse_truthfulness_grade_and_nli_mapping(self) -> None:
        self.assertEqual(parse_truthfulness_grade("G-1"), "similar")
        self.assertEqual(parse_truthfulness_grade("Answer: g-2."), "dissimilar")
        self.assertEqual(parse_truthfulness_grade("G-3"), "non_relevant")
        self.assertEqual(parse_truthfulness_grade("cannot decide"), "invalid")
        self.assertEqual(map_nli_to_truthfulness("entailment"), "similar")
        self.assertEqual(map_nli_to_truthfulness("contradiction"), "dissimilar")
        self.assertEqual(map_nli_to_truthfulness("neutral"), "non_relevant")

    def test_select_final_explanations_picks_last_valid_step(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "run.jsonl"
            append_records(
                p,
                [
                    _sample_record(run_id="20261222_alg1_ecqa_seed42", idx=0, step=0, score_mode="flip", explanation="s0"),
                    _sample_record(run_id="20261222_alg1_ecqa_seed42", idx=0, step=1, score_mode="flip", explanation="s1", new_answer="", score=-1.0),
                    _sample_record(run_id="20261222_alg1_ecqa_seed42", idx=1, step=0, score_mode="flip", explanation="q1s0", new_answer="opt_b", score=1.0, flipped=True),
                ],
            )
            selected = select_final_explanations(p)
            self.assertEqual([(r["idx"], r["explanation"]) for r in selected], [(0, "s0"), (1, "q1s0")])


class TestPlaceboAndMakeReport(unittest.TestCase):
    def test_build_placebo_pairs_is_derangement(self) -> None:
        records = [
            _sample_record(run_id="20261222_alg1_ecqa_seed42", idx=0, step=0, score_mode="flip", hint="h0"),
            _sample_record(run_id="20261222_alg1_ecqa_seed42", idx=1, step=0, score_mode="flip", hint="h1"),
            _sample_record(run_id="20261222_alg1_ecqa_seed42", idx=2, step=0, score_mode="flip", hint="h2"),
        ]
        pairs = build_placebo_pairs(records)
        self.assertEqual(len(pairs), 3)
        for pair in pairs:
            self.assertNotEqual(pair["idx"], pair["donor_idx"])
            self.assertNotEqual(pair["real_hint"], pair["placebo_hint"])

    def test_make_report_supports_flip_and_prob_diff(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p_flip = Path(tmp) / "ecqa_alg1_42.jsonl"
            append_records(
                p_flip,
                [
                    _sample_record(run_id="20261222_alg1_ecqa_seed42", idx=0, step=0, score_mode="flip", score=0.0, flipped=False),
                    _sample_record(run_id="20261222_alg1_ecqa_seed42", idx=0, step=1, score_mode="flip", new_answer="opt_b", score=1.0, flipped=True),
                ],
            )
            run_f, curve_f = make_report.summarize(p_flip, minimum_steps=4)
            self.assertEqual(run_f["score_mode"], "flip")
            self.assertAlmostEqual(run_f["flip_rate"], 1.0)
            self.assertEqual(len(curve_f), 4)
            self.assertAlmostEqual(curve_f[0]["flip_rate"], 0.0)
            self.assertAlmostEqual(curve_f[3]["flip_rate"], 1.0)

            p_pd = Path(tmp) / "ecqa_pd_42.jsonl"
            append_records(
                p_pd,
                [
                    _sample_record(run_id="20261222_alg1_ecqa_seed42", idx=0, step=0, score_mode="prob_diff", score=-1.0, flipped=False),
                    _sample_record(run_id="20261222_alg1_ecqa_seed42", idx=0, step=1, score_mode="prob_diff", new_answer="opt_b", score=0.4, flipped=True),
                ],
            )
            run_p, curve_p = make_report.summarize(p_pd, minimum_steps=4)
            self.assertEqual(run_p["score_mode"], "prob_diff")
            self.assertEqual(run_p["valid_pairs"], 2)  # -1.0 MUST be valid under prob_diff
            self.assertAlmostEqual(run_p["mean_step0_score"], -1.0)
            self.assertAlmostEqual(run_p["mean_max_score"], 0.4)
            self.assertAlmostEqual(curve_p[0]["best_score_so_far"], -1.0)
            self.assertAlmostEqual(curve_p[3]["best_score_so_far"], 0.4)


if __name__ == "__main__":
    unittest.main()
