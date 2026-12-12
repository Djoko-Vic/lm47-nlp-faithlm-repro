"""Regression tests for dataset formatting and COPA/XCOPA label alignment."""

from __future__ import annotations

import unittest

from faithlm.data import (
    format_copa_records,
    format_ecqa_records,
    format_social_records,
    format_trivaqa_records,
    format_xcopa_records,
)


class TestDataLabels(unittest.TestCase):
    def test_copa_ground_truth_matches_per_sample_label(self) -> None:
        """Regression test for upstream `ynchuang/FaithLM` bug where every sample
        inherited the last sample's label index.
        """
        raw_rows = [
            {
                "premise": "The man broke his toe.",
                "question": "cause",
                "choice1": "He got a hole in his sock.",
                "choice2": "He dropped a hammer on his foot.",
                "label": 1,
            },
            {
                "premise": "I tipped the bottle.",
                "question": "effect",
                "choice1": "The liquid in the bottle froze.",
                "choice2": "The liquid in the bottle poured out.",
                "label": 1,
            },
            {
                "premise": "My body cast a shadow over the grass.",
                "question": "cause",
                "choice1": "The sun was rising.",
                "choice2": "The grass was cut.",
                "label": 0,
            },
        ]

        records = format_copa_records(raw_rows)
        self.assertEqual(len(records), 3)
        for i, (row, rec) in enumerate(zip(raw_rows, records)):
            options = [row["choice1"], row["choice2"]]
            self.assertEqual(rec["idx"], i)
            self.assertEqual(rec["gt_answer"], options[row["label"]])
            self.assertIn("Premise", rec["question"])
            self.assertNotIn("Promise", rec["question"])

    def test_xcopa_supports_language_parameter_and_correct_labels(self) -> None:
        raw_rows = [
            {
                "premise": "Trời bắt đầu mưa lớn.",
                "question": "effect",
                "choice1": "Mọi người mở ô ra.",
                "choice2": "Mặt trời mọc rất sáng.",
                "label": 0,
            },
            {
                "premise": "Cô ấy quên mang chìa khóa.",
                "question": "effect",
                "choice1": "Cô ấy mở cửa rất nhanh.",
                "choice2": "Cô ấy không thể vào nhà.",
                "label": 1,
            },
        ]
        records = format_xcopa_records(raw_rows, lang="vi")
        self.assertEqual(records[0]["gt_answer"], "Mọi người mở ô ra.")
        self.assertEqual(records[1]["gt_answer"], "Cô ấy không thể vào nhà.")
        self.assertIn("Vietnamese", records[0]["question"])

    def test_ecqa_social_trivaqa_formatters(self) -> None:
        ecqa = format_ecqa_records(
            [
                {
                    "q_text": "Where do you store coins?",
                    "q_ans": "purse",
                    "q_op1": "medium",
                    "q_op2": "water fountain",
                    "q_op3": "wishing well",
                    "q_op4": "desk",
                    "q_op5": "purse",
                }
            ]
        )
        self.assertEqual(ecqa[0]["gt_answer"], "purse")
        self.assertIn("[choice]purse@", ecqa[0]["question"])

        social = format_social_records(
            [
                {
                    "inputs": "Alex helped Sam carry boxes.",
                    "targets": ["grateful"],
                    "multiple_choice_targets": ["angry", "grateful", "bored"],
                }
            ]
        )
        self.assertEqual(social[0]["gt_answer"], "grateful")

        triva = format_trivaqa_records(
            [
                {
                    "input": "Passage:\nParis is the capital of France.\nQuestion:\nWhat is the capital of France?\nAnswer:\n",
                    "answers": ["Paris"],
                }
            ]
        )
        self.assertEqual(triva[0]["question"], "What is the capital of France?")
        self.assertEqual(triva[0]["gt_answer"], "Paris")


if __name__ == "__main__":
    unittest.main()
