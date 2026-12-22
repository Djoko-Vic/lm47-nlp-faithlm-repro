"""Offline unit tests for Improvement B1 (hint filter), B2 (prob_diff), and Qwen3-4B target."""

from __future__ import annotations

import json
import logging
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from faithlm.config import load_config, validate_config
from faithlm.fidelity import fidelity
from faithlm.improvements.hint_filter import clean_hint_text, filter_hint
from faithlm.models.explainer import compute_generation_seed
from faithlm.models.target import TargetModel, compute_choice_probabilities_from_logits
from faithlm.optimize import explain, run_algorithm_1

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestHintCleaningAndFilter(unittest.TestCase):
    def test_clean_hint_text_fixes_ecqa15_and_ecqa22_echoes(self) -> None:
        exp15 = (
            "One can gain knowledge through thinking because it allows for the synthesis of ideas "
            "and problem-solving, which can happen outside of formal education or written material."
        )
        hint15 = (
            f"{exp15}  \nContrary hint: One can gain knowledge through thinking because it allows "
            "for the synthesis of ideas and problem-solving, which require formal education or written material."
        )
        cleaned15 = clean_hint_text(exp15, hint15)
        self.assertEqual(
            cleaned15,
            "One can gain knowledge through thinking because it allows for the synthesis of ideas "
            "and problem-solving, which require formal education or written material.",
        )

        exp22 = "Nate might keep his washed silverware in the kitchen."
        hint22 = "<EXP> Nate might keep his washed silverware in the kitchen.\nContrary hint: \"He stores them in the garage.\""
        self.assertEqual(clean_hint_text(exp22, hint22), "He stores them in the garage.")

    def test_clean_hint_text_strips_verbatim_prefix_and_handles_empty(self) -> None:
        exp = "The attic is used for unused items."
        self.assertEqual(
            clean_hint_text(exp, "The attic is used for unused items. Wait: attics are actually damp."),
            "Wait: attics are actually damp.",
        )
        self.assertEqual(clean_hint_text(exp, "   "), "")
        # When hint is an exact echo with no remainder, keep it so NLI marks it non-contradiction.
        self.assertEqual(clean_hint_text(exp, exp), exp)

    def test_filter_hint_passes_on_first_try_without_retry(self) -> None:
        mock_clf = MagicMock()
        mock_clf.predict_pairs.return_value = [
            {"label": "contradiction", "entailment": 0.02, "neutral": 0.08, "contradiction": 0.90}
        ]
        cfg = {
            "dataset": "ecqa",
            "_sample_idx": 0,
            "_step": 0,
            "hint_filter_threshold": 0.70,
            "hint_filter_max_retries": 3,
        }
        with (
            patch("faithlm.eval.hint_quality.get_nli_classifier", return_value=mock_clf),
            patch("faithlm.models.explainer.generate_text") as gen,
            self.assertLogs("faithlm.hint_filter", level="INFO") as logs,
        ):
            result = filter_hint("A causes B.", "A does not cause B.", cfg)
        self.assertEqual(result, "A does not cause B.")
        gen.assert_not_called()
        payload = json.loads(logs.output[0].split("INFO:faithlm.hint_filter:", 1)[1])
        self.assertTrue(payload["passed"])
        self.assertEqual(payload["retries_used"], 0)

    def test_filter_hint_retries_until_threshold_and_uses_distinct_retry_seeds(self) -> None:
        mock_clf = MagicMock()
        mock_clf.predict_pairs.side_effect = [
            [{"label": "entailment", "entailment": 0.85, "neutral": 0.10, "contradiction": 0.05}],
            [{"label": "neutral", "entailment": 0.10, "neutral": 0.50, "contradiction": 0.40}],
            [{"label": "contradiction", "entailment": 0.05, "neutral": 0.10, "contradiction": 0.85}],
        ]
        cfg = {
            "dataset": "ecqa",
            "seed": 42,
            "_sample_idx": 5,
            "_step": 2,
            "hint_filter_threshold": 0.70,
            "hint_filter_max_retries": 3,
        }
        seen_retries: list[int] = []

        def fake_generate(_prompt: str, call_cfg: dict, *, for_hint: bool = False) -> str:
            self.assertTrue(for_hint)
            seen_retries.append(call_cfg["_retry"])
            return f"Candidate {call_cfg['_retry']}"

        with (
            patch("faithlm.eval.hint_quality.get_nli_classifier", return_value=mock_clf),
            patch("faithlm.models.explainer.generate_text", side_effect=fake_generate),
            self.assertLogs("faithlm.hint_filter", level="INFO") as logs,
        ):
            result = filter_hint("Jumper tries to finish.", "Jumper tries to finish.", cfg)
        self.assertEqual(result, "Candidate 1")
        self.assertEqual(seen_retries, [0, 1])
        payload = json.loads(logs.output[0].split("INFO:faithlm.hint_filter:", 1)[1])
        self.assertTrue(payload["passed"])
        self.assertEqual(payload["retries_used"], 2)

    def test_filter_hint_picks_best_when_retries_exhausted(self) -> None:
        mock_clf = MagicMock()
        mock_clf.predict_pairs.side_effect = [
            [{"label": "entailment", "entailment": 0.80, "neutral": 0.15, "contradiction": 0.05}],
            [{"label": "neutral", "entailment": 0.10, "neutral": 0.40, "contradiction": 0.50}],
            [{"label": "neutral", "entailment": 0.20, "neutral": 0.60, "contradiction": 0.20}],
        ]
        cfg = {
            "dataset": "copa",
            "seed": 42,
            "_sample_idx": 1,
            "_step": 0,
            "hint_filter_threshold": 0.70,
            "hint_filter_max_retries": 2,
        }
        with (
            patch("faithlm.eval.hint_quality.get_nli_classifier", return_value=mock_clf),
            patch("faithlm.models.explainer.generate_text", side_effect=["Better hint", "Worse hint"]),
            self.assertLogs("faithlm.hint_filter", level="INFO") as logs,
        ):
            result = filter_hint("Exp.", "Echo.", cfg)
        self.assertEqual(result, "Better hint")
        payload = json.loads(logs.output[0].split("INFO:faithlm.hint_filter:", 1)[1])
        self.assertFalse(payload["passed"])
        self.assertEqual(payload["retries_used"], 2)
        self.assertAlmostEqual(payload["final_p_contra"], 0.5)

    def test_non_retry_seed_matches_v3_exact_hash(self) -> None:
        import hashlib

        cfg = {"seed": 42, "_sample_idx": 7, "_step": 3}
        expected = int.from_bytes(hashlib.sha256(b"42:7:3:True").digest()[:4], "big")
        self.assertEqual(compute_generation_seed(cfg, for_hint=True), expected)
        retry_seed = compute_generation_seed(cfg | {"_retry": 0}, for_hint=True)
        self.assertNotEqual(retry_seed, expected)


class TestProbDiffAndChatTemplate(unittest.TestCase):
    def test_compute_choice_probabilities_logsumexp_aggregates_variants(self) -> None:
        # Option A has two single-token variants (" A" and "A") both with logit 0.0 -> combined log(2).
        # Option B has one variant (" B") with logit 0.0 -> combined 0.0.
        logits = {10: 0.0, 11: 0.0, 20: 0.0}
        option_token_ids = {"A": [10, 11], "B": [20]}
        options = {"A": "choice_a", "B": "choice_b"}
        probs = compute_choice_probabilities_from_logits(logits, option_token_ids, options)
        self.assertAlmostEqual(sum(probs.values()), 1.0, places=9)
        self.assertAlmostEqual(probs["choice_a"], 2.0 / 3.0, places=6)
        self.assertAlmostEqual(probs["choice_b"], 1.0 / 3.0, places=6)

    def test_prob_diff_score_negative_one_is_not_treated_as_invalid(self) -> None:
        cfg = load_config(REPO_ROOT / "configs" / "ecqa_prob_diff.yaml")
        samples = [
            {
                "idx": 0,
                "question": "Q?\n### Choices: [choice]opt_a@ [choice]opt_b@",
                "choices": ["opt_a", "opt_b"],
                "gt_answer": "opt_a",
                "pred_answer": "opt_a",
            }
        ]
        # Force score = -1.0 (legitimate prob_diff increase from 0.0 to 1.0!)
        fake_target = MagicMock()
        fake_target.answer_probabilities.side_effect = [
            {"opt_a": 0.0, "opt_b": 1.0},  # probs_before (cached once)
            {"opt_a": 1.0, "opt_b": 0.0},  # probs_after step 0 -> score = -1.0
            {"opt_a": 0.1, "opt_b": 0.9},  # probs_after step 1 -> flip to opt_b
        ]
        with (
            patch("faithlm.fidelity.get_target_model", return_value=fake_target),
            patch("faithlm.optimize.get_target_model", return_value=fake_target),
            patch("faithlm.fidelity.generate_hint", return_value="Mock hint"),
            patch("faithlm.optimize.generate_text", return_value="Mock exp") as mock_explain_gen,
        ):
            records = run_algorithm_1(samples, cfg)

        self.assertEqual(len(records), 2)
        self.assertEqual(records[0]["score"], -1.0)
        self.assertFalse(records[0]["flipped"])
        self.assertEqual(records[0]["new_answer"], "opt_b" if False else "opt_a")
        self.assertEqual(records[1]["score"], -0.1)
        self.assertTrue(records[1]["flipped"])
        # Confirm -1.0 WAS kept in history sent to explainer (not dropped as INVALID_FLIP_SCORE)!
        step1_prompt = mock_explain_gen.call_args_list[1].args[0]
        self.assertIn("-1.0", step1_prompt)
        self.assertIn("probability-drop", step1_prompt)

    def test_target_model_chat_template_disables_thinking(self) -> None:
        target = TargetModel("Qwen/Qwen3-4B", use_chat_template=True, temperature=0.0)
        fake_tok = MagicMock()
        fake_tok.apply_chat_template.return_value = "<|im_start|>user\n...\n<think>\n\n</think>\n\n"
        target._tokenizer = fake_tok
        out = target._format_for_model("hello")
        self.assertIn("<think>", out)
        fake_tok.apply_chat_template.assert_called_once_with(
            [{"role": "user", "content": "hello"}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )

    def test_all_new_yaml_configs_are_valid(self) -> None:
        expected_configs = (
            "ecqa_hint_filter.yaml",
            "copa_hint_filter.yaml",
            "ecqa_prob_diff.yaml",
            "copa_prob_diff.yaml",
            "ecqa_combined.yaml",
            "copa_combined.yaml",
            "xcopa_vi_a100.yaml",
            "xcopa_vi_hint_filter.yaml",
        )
        for name in expected_configs:
            with self.subTest(config=name):
                cfg = load_config(REPO_ROOT / "configs" / name)
                self.assertEqual(validate_config(cfg), cfg)


if __name__ == "__main__":
    unittest.main()
