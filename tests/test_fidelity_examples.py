"""Tests for Paper Table 1 & Figure 18 examples and mock fidelity contract."""

from __future__ import annotations

import unittest
from pathlib import Path

from faithlm.io import read_jsonl
from faithlm.mock import fidelity as mock_fidelity

REPO_ROOT = Path(__file__).resolve().parents[1]

# Verbatim example from FaithLM (EACL 2026), Table 1:
TABLE_1_EXAMPLE = {
    "question": "Will two positive poles from two magnets pull each other closer?",
    "answer": "No",
    "explanation": "Similar poles push each other away.",
    "expected_contrary_hint": "Similar poles pull each other closer.",
}


class TestFidelityExamples(unittest.TestCase):
    def test_golden20_contains_20_records_and_paper_fig18_cases(self) -> None:
        rows = read_jsonl(REPO_ROOT / "data" / "golden20.jsonl", validate=False)
        self.assertEqual(len(rows), 20)
        sources = [r.get("source") for r in rows]
        self.assertIn("paper_fig18_case1", sources)
        self.assertIn("paper_fig18_case2", sources)
        self.assertIn("paper_fig18_case3_failure", sources)

    def test_mock_fidelity_contract_and_determinism(self) -> None:
        for score_mode in ("flip", "prob_diff"):
            cfg = {"seed": 42, "score_mode": score_mode, "use_hint_filter": False}
            out1 = mock_fidelity(
                TABLE_1_EXAMPLE["question"],
                TABLE_1_EXAMPLE["answer"],
                TABLE_1_EXAMPLE["explanation"],
                cfg,
            )
            out2 = mock_fidelity(
                TABLE_1_EXAMPLE["question"],
                TABLE_1_EXAMPLE["answer"],
                TABLE_1_EXAMPLE["explanation"],
                cfg,
            )
            self.assertEqual(out1, out2)
            self.assertEqual(set(out1.keys()), {"score", "flipped", "hint", "new_answer"})
            self.assertIsInstance(out1["score"], float)
            self.assertIsInstance(out1["flipped"], bool)
            self.assertIsInstance(out1["hint"], str)
            self.assertIsInstance(out1["new_answer"], str)
            if score_mode == "flip":
                self.assertIn(out1["score"], (0.0, 1.0))
                self.assertEqual(out1["score"] == 1.0, out1["flipped"])


if __name__ == "__main__":
    unittest.main()
