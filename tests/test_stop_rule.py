"""Unit tests for Algorithm 1 early-stopping rules (`paper`, `code`, `none`)."""

from __future__ import annotations

import unittest

from faithlm.fidelity import should_stop
from faithlm.optimize import carry_forward_scores


class TestStopRules(unittest.TestCase):
    def test_paper_rule_stops_immediately_on_flip(self) -> None:
        cfg = {"stop_rule": "paper"}
        self.assertFalse(should_stop(0, [0.0], [False], cfg))
        self.assertTrue(should_stop(1, [0.0, 1.0], [False, True], cfg))
        self.assertTrue(should_stop(3, [0.0, 0.0, 0.0, 0.8], [False, False, False, True], cfg))

    def test_code_rule_checks_only_every_5_steps(self) -> None:
        cfg = {"stop_rule": "code"}
        # Step 0 with nonzero sum stops immediately.
        self.assertTrue(should_stop(0, [1.0], [True], cfg))
        # Step 1..4 do NOT stop even after a flip / nonzero score.
        self.assertFalse(should_stop(1, [0.0, 1.0], [False, True], cfg))
        self.assertFalse(should_stop(4, [0.0, 1.0, 0.0, 0.0, 0.0], [False, True, False, False, False], cfg))
        # Step 5 stops because sum(scores) != 0.
        self.assertTrue(should_stop(5, [0.0, 1.0, 0.0, 0.0, 0.0, 0.0], [False, True, False, False, False, False], cfg))
        # Step 5 with zero total score does NOT stop.
        self.assertFalse(should_stop(5, [0.0] * 6, [False] * 6, cfg))

    def test_none_rule_never_stops_early(self) -> None:
        cfg = {"stop_rule": "none"}
        self.assertFalse(should_stop(0, [1.0], [True], cfg))
        self.assertFalse(should_stop(5, [1.0] * 6, [True] * 6, cfg))

    def test_invalid_rule_raises(self) -> None:
        with self.assertRaises(ValueError):
            should_stop(0, [0.0], [False], {"stop_rule": "unknown"})

    def test_carry_forward_scores(self) -> None:
        self.assertEqual(carry_forward_scores([0.0, 1.0], 5), [0.0, 1.0, 1.0, 1.0, 1.0])
        self.assertEqual(carry_forward_scores([], 3), [0.0, 0.0, 0.0])


if __name__ == "__main__":
    unittest.main()
