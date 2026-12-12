"""Tests for Section 7 interface contracts, YAML config, mock loop, and JSONL schema."""

from __future__ import annotations

import inspect
import tempfile
import unittest
from pathlib import Path
from unittest import mock as py_mock

from faithlm.config import compute_config_hash, load_config, validate_config
from faithlm.fidelity import fidelity as real_fidelity
from faithlm.fidelity import should_stop
from faithlm.hints import hint_postprocess
from faithlm.io import RESULT_SCHEMA_FIELDS, read_jsonl, validate_record
from faithlm.mock import explain as mock_explain
from faithlm.mock import fidelity as mock_fidelity
from faithlm.mock import load_mock_samples
from faithlm.optimize import explain as real_explain
from faithlm.optimize import run_algorithm_1

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestInterfaceContracts(unittest.TestCase):
    def test_function_signatures_match_contract(self) -> None:
        self.assertEqual(
            list(inspect.signature(real_explain).parameters.keys()),
            ["question", "answer", "history", "cfg"],
        )
        self.assertEqual(
            list(inspect.signature(mock_explain).parameters.keys()),
            ["question", "answer", "history", "cfg"],
        )
        self.assertEqual(
            list(inspect.signature(real_fidelity).parameters.keys()),
            ["question", "answer", "explanation", "cfg"],
        )
        self.assertEqual(
            list(inspect.signature(mock_fidelity).parameters.keys()),
            ["question", "answer", "explanation", "cfg"],
        )
        self.assertEqual(
            list(inspect.signature(hint_postprocess).parameters.keys()),
            ["explanation", "hint", "cfg"],
        )
        self.assertEqual(
            list(inspect.signature(should_stop).parameters.keys()),
            ["step", "scores", "flips", "cfg"],
        )

    def test_default_and_pilot_configs_load_cleanly(self) -> None:
        default_cfg = load_config(REPO_ROOT / "configs" / "default.yaml")
        pilot_cfg = load_config(REPO_ROOT / "configs" / "ecqa_pilot.yaml")
        self.assertEqual(default_cfg["steps"], 20)
        self.assertEqual(pilot_cfg["idx_end"], 50)
        self.assertNotEqual(compute_config_hash(default_cfg), compute_config_hash(pilot_cfg))
        self.assertEqual(compute_config_hash(default_cfg), compute_config_hash(dict(default_cfg)))

    def test_invalid_empty_slice_rejected(self) -> None:
        cfg = load_config(REPO_ROOT / "configs" / "default.yaml")
        cfg["idx_start"] = 40
        cfg["idx_end"] = 40
        with self.assertRaises(ValueError):
            validate_config(cfg)

    def test_hint_postprocess_hook_default_and_enabled(self) -> None:
        cfg_off = {"use_hint_filter": False}
        self.assertEqual(hint_postprocess("exp", "raw hint", cfg_off), "raw hint")

        cfg_on = {"use_hint_filter": True}
        with py_mock.patch(
            "faithlm.improvements.hint_filter.filter_hint",
            return_value="filtered hint",
        ) as patched:
            result = hint_postprocess("exp", "raw hint", cfg_on)
            self.assertEqual(result, "filtered hint")
            patched.assert_called_once_with(explanation="exp", hint="raw hint", cfg=cfg_on)

    def test_mock_algorithm_1_writes_valid_jsonl_and_resumes(self) -> None:
        cfg = load_config(REPO_ROOT / "configs" / "ecqa_pilot.yaml")
        samples = load_mock_samples("ecqa", 0, 5)
        self.assertEqual(len(samples), 5)

        with tempfile.TemporaryDirectory() as tmpdir:
            out_file = Path(tmpdir) / "mock_run.jsonl"
            records = run_algorithm_1(
                samples,
                cfg,
                explain_fn=mock_explain,
                fidelity_fn=mock_fidelity,
                output_path=out_file,
                run_id="test_run",
            )
            self.assertGreater(len(records), 0)

            loaded = read_jsonl(out_file, validate=True)
            self.assertEqual(len(loaded), len(records))
            for rec in loaded:
                self.assertEqual(set(rec.keys()), set(RESULT_SCHEMA_FIELDS.keys()))
                validate_record(rec)

            # Re-running with resume=True should skip all already-saved sample indices.
            resumed_records = run_algorithm_1(
                samples,
                cfg,
                explain_fn=mock_explain,
                fidelity_fn=mock_fidelity,
                output_path=out_file,
                run_id="test_run",
                resume=True,
            )
            self.assertEqual(resumed_records, [])

    def test_validate_record_rejects_missing_or_wrong_types(self) -> None:
        cfg = load_config(REPO_ROOT / "configs" / "ecqa_pilot.yaml")
        samples = load_mock_samples("ecqa", 0, 1)
        rec = run_algorithm_1(
            samples,
            cfg,
            explain_fn=mock_explain,
            fidelity_fn=mock_fidelity,
        )[0]

        broken_missing = dict(rec)
        del broken_missing["hint"]
        with self.assertRaises(ValueError):
            validate_record(broken_missing)

        broken_type = dict(rec)
        broken_type["idx"] = True  # bool must not pass as int
        with self.assertRaises(ValueError):
            validate_record(broken_type)


if __name__ == "__main__":
    unittest.main()
