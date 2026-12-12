"""JSONL schema definition, validation, and atomic per-sample persistence."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

from faithlm.config import VALID_DATASETS, VALID_SCORE_MODES, VALID_STOP_RULES

# Exact 19-field schema locked by AGENTS.md Section 7.
RESULT_SCHEMA_FIELDS: dict[str, type | tuple[type, ...]] = {
    "run_id": str,
    "dataset": str,
    "idx": int,
    "question": str,
    "gt_answer": str,
    "pred_answer": str,
    "step": int,
    "explanation": str,
    "hint": str,
    "new_answer": str,
    "score": (int, float),
    "flipped": bool,
    "score_mode": str,
    "stop_rule": str,
    "target_model": str,
    "explainer_model": str,
    "hint_model": str,
    "seed": int,
    "config_hash": str,
}


def validate_record(record: dict[str, Any]) -> dict[str, Any]:
    """Validate a single JSONL step record against the shared contract.

    Raises:
        ValueError: If fields are missing, unexpected, or have wrong types/values.
    """
    expected_keys = set(RESULT_SCHEMA_FIELDS.keys())
    actual_keys = set(record.keys())

    missing = sorted(expected_keys - actual_keys)
    if missing:
        raise ValueError(f"Record missing required fields: {', '.join(missing)}")

    extra = sorted(actual_keys - expected_keys)
    if extra:
        raise ValueError(f"Record contains unexpected fields: {', '.join(extra)}")

    for field, expected_type in RESULT_SCHEMA_FIELDS.items():
        value = record[field]
        # In Python, bool is a subclass of int; enforce strict distinction.
        if expected_type is int and isinstance(value, bool):
            raise ValueError(f"Field {field!r} must be int, not bool.")
        if expected_type == (int, float) and isinstance(value, bool):
            raise ValueError(f"Field {field!r} must be float/int, not bool.")
        if not isinstance(value, expected_type):
            raise ValueError(
                f"Field {field!r} expected {expected_type}, got {type(value).__name__}."
            )

    if record["dataset"] not in VALID_DATASETS:
        raise ValueError(f"Invalid dataset in record: {record['dataset']!r}")
    if record["score_mode"] not in VALID_SCORE_MODES:
        raise ValueError(f"Invalid score_mode in record: {record['score_mode']!r}")
    if record["stop_rule"] not in VALID_STOP_RULES:
        raise ValueError(f"Invalid stop_rule in record: {record['stop_rule']!r}")
    if record["idx"] < 0 or record["step"] < 0:
        raise ValueError("idx and step must be non-negative integers.")

    return record


def append_records(path: str | Path, records: Iterable[dict[str, Any]]) -> int:
    """Validate and append records as JSONL lines, flushing immediately."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with out_path.open("a", encoding="utf-8") as fh:
        for rec in records:
            validate_record(rec)
            normalized = dict(rec)
            normalized["score"] = float(normalized["score"])
            fh.write(json.dumps(normalized, ensure_ascii=False) + "\n")
            count += 1
        fh.flush()
    return count


def read_jsonl(path: str | Path, *, validate: bool = False) -> list[dict[str, Any]]:
    """Read a JSONL file into a list of dicts, optionally validating each record."""
    in_path = Path(path)
    records: list[dict[str, Any]] = []
    with in_path.open("r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                rec = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {lineno} of {in_path}: {exc}") from exc
            if validate:
                validate_record(rec)
            records.append(rec)
    return records


def load_completed_indices(path: str | Path) -> set[int]:
    """Return sample indices already saved in an existing JSONL output file."""
    out_path = Path(path)
    if not out_path.exists():
        return set()
    return {int(rec["idx"]) for rec in read_jsonl(out_path, validate=False) if "idx" in rec}
