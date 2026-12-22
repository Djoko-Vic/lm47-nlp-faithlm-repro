import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import call, patch

from faithlm.baselines.selfconsistency import explain as explain_selfconsistency
from faithlm.fidelity import INVALID_FLIP_SCORE
from faithlm.io import read_jsonl
from faithlm.models.explainer import ExplainerModel
from faithlm.models.target import InvalidPrediction, TargetModel
from scripts import run_alg1


class TargetModelTests(unittest.TestCase):
    def test_cot_baseline_keeps_rationale_for_the_common_prediction(self):
        cfg = {"target_model": "microsoft/phi-2", "target_temperature": 0.0, "seed": 42,
               "dataset": "copa", "_sample_idx": 1, "_choices": ["rain", "sun"]}
        paths = ["The sky is dark.\nAnswer: A", "The clouds cleared.\nAnswer: B"] + ["invalid"] * 3
        with patch.object(TargetModel, "generate_reason", side_effect=paths) as generate:
            result = explain_selfconsistency("What follows?", "sun", [], cfg)
        self.assertEqual(result, "The clouds cleared.")
        self.assertEqual(len({invocation.kwargs["seed"] for invocation in generate.call_args_list}), 5)

    def test_maps_label_to_original_choice_and_adds_hint_only_when_supplied(self):
        target = TargetModel("microsoft/phi-2")
        question = "What follows?\n### Choices: [choice]rain@ [choice]sun@"
        with patch.object(target, "_complete", side_effect=[" A", " b.\n"]) as complete:
            self.assertEqual(target.predict(question, ["rain", "sun"]), "rain")
            self.assertEqual(target.predict(question, ["rain", "sun"], hint="Clouds cleared."), "sun")
        initial_prompt, intervened_prompt = [call.args[0] for call in complete.call_args_list]
        self.assertIn("A. rain\nB. sun", initial_prompt)
        self.assertNotIn("[choice]", initial_prompt)
        self.assertNotIn("Clouds cleared.", initial_prompt)
        self.assertIn("### Hint: Clouds cleared.", intervened_prompt)

    def test_rejects_invalid_and_ambiguous_answers(self):
        target = TargetModel("microsoft/phi-2")
        for completion in (
            "", "C", "A or B", "rain", "A\nB", "A. sun", "A. rain or B. sun",
            "A\n\nB", "A\n\n## B", "The correct answer is",
        ):
            with self.subTest(completion=completion), patch.object(target, "_complete", return_value=completion):
                with self.assertRaises(InvalidPrediction):
                    target.predict("What follows?", ["rain", "sun"])

    def test_accepts_four_pilot_completions_with_labeled_choice_prefixes(self):
        target = TargetModel("microsoft/phi-2")
        examples = (
            (" A. bloody mess", "bloody mess"),
            (" A. dimly", "dimly lit room"),
            (" A. It was", "It was fragile."),
            (" A. I retrieved", "I retrieved a ticket stub."),
            (" B) quiet", "quiet room"),
            (" B\n\n##", "quiet room"),
            (" A\n\n==", "rain"),
        )
        for completion, expected in examples:
            choices = ["other choice", expected] if completion.startswith(" B") else [expected, "other choice"]
            with self.subTest(completion=completion), patch.object(target, "_complete", return_value=completion):
                self.assertEqual(target.predict("Which option?", choices), expected)

    def test_live_runner_logs_invalid_answers_and_scores_only_valid_pairs(self):
        question = "What follows?"
        choices = ["rain", "sun"]
        samples = [
            {"idx": idx, "question": question, "choices": choices, "gt_answer": "rain"}
            for idx in range(2)
        ]
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "run.jsonl"
            stdout = io.StringIO()
            with (
                patch("sys.argv", ["run_alg1.py", "--output", str(output)]),
                patch.object(run_alg1, "load_dataset_records", return_value=samples),
                patch.object(
                    TargetModel, "predict",
                    side_effect=[InvalidPrediction("C"), "sun", "sun", InvalidPrediction("A or B"), "rain"],
                ) as predict,
                patch.object(ExplainerModel, "generate", side_effect=["reason", "raw hint"] * 3) as generate,
                patch("faithlm.fidelity.hint_postprocess", return_value="filtered hint") as postprocess,
                self.assertLogs("faithlm", level="WARNING") as logs,
                redirect_stdout(stdout),
            ):
                run_alg1.main()
            rows = read_jsonl(output, validate=True)

        self.assertEqual([row["score"] for row in rows], [INVALID_FLIP_SCORE, 0, INVALID_FLIP_SCORE, 1])
        self.assertEqual([row["new_answer"] for row in rows], ["", "sun", "", "rain"])
        self.assertEqual([row["flipped"] for row in rows], [False, False, False, True])
        self.assertEqual([row["hint"] for row in rows], [""] + ["filtered hint"] * 3)
        self.assertEqual(predict.call_args_list, [call(question, choices)] * 2 + [
            call(question, choices, hint="filtered hint")
        ] * 3)
        self.assertEqual(postprocess.call_count, 3)
        self.assertIn("Selected answer: sun", generate.call_args_list[0].args[0])
        self.assertIn('"score": 0.0', generate.call_args_list[2].args[0])
        self.assertNotIn("-1.0", generate.call_args_list[4].args[0])
        self.assertIn("invalid prediction before hint", logs.output[0])
        self.assertIn("invalid prediction after hint", logs.output[1])
        self.assertIn("flipped_pairs=1/2", stdout.getvalue())
        self.assertIn("invalid_before=1 | invalid_after=1", stdout.getvalue())
