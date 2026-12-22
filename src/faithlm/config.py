"""YAML configuration loading, validation, and deterministic hashing."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import yaml

VALID_DATASETS = frozenset({"ecqa", "copa", "trivaqa", "social", "xcopa", "medmcqa"})
VALID_STOP_RULES = frozenset({"paper", "code", "none"})
VALID_SCORE_MODES = frozenset({"prob_diff", "flip"})

REQUIRED_CONFIG_KEYS = (
    "dataset",
    "idx_start",
    "idx_end",
    "target_model",
    "explainer_model",
    "hint_model",
    "steps",
    "stop_rule",
    "score_mode",
    "target_temperature",
    "explainer_temperature",
    "explainer_top_p",
    "seed",
    "output_dir",
    "use_hint_filter",
    "separate_hint_model",
)


def validate_config(cfg: dict[str, Any]) -> dict[str, Any]:
    """Validate required config keys and invariants.

    Raises:
        ValueError: If any required key is missing or contains an invalid value.
    """
    missing = [key for key in REQUIRED_CONFIG_KEYS if key not in cfg]
    if missing:
        raise ValueError(f"Missing required config keys: {', '.join(missing)}")

    if cfg["dataset"] not in VALID_DATASETS:
        raise ValueError(
            f"Unsupported dataset {cfg['dataset']!r}. Expected one of {sorted(VALID_DATASETS)}."
        )

    idx_start = cfg["idx_start"]
    idx_end = cfg["idx_end"]
    if not isinstance(idx_start, int) or not isinstance(idx_end, int):
        raise ValueError("idx_start and idx_end must be integers.")
    if idx_start < 0 or idx_end <= idx_start:
        raise ValueError(
            f"Invalid sample slice [{idx_start}, {idx_end}): must satisfy 0 <= idx_start < idx_end."
        )

    if not isinstance(cfg["steps"], int) or cfg["steps"] <= 0:
        raise ValueError("steps must be a positive integer.")

    if cfg["stop_rule"] not in VALID_STOP_RULES:
        raise ValueError(
            f"Invalid stop_rule {cfg['stop_rule']!r}. Expected one of {sorted(VALID_STOP_RULES)}."
        )

    if cfg["score_mode"] not in VALID_SCORE_MODES:
        raise ValueError(
            f"Invalid score_mode {cfg['score_mode']!r}. Expected one of {sorted(VALID_SCORE_MODES)}."
        )

    for temp_key in ("target_temperature", "explainer_temperature", "explainer_top_p"):
        val = cfg[temp_key]
        if not isinstance(val, (int, float)) or isinstance(val, bool):
            raise ValueError(f"{temp_key} must be numeric, got {type(val).__name__}.")

    if not (0.0 <= float(cfg["explainer_top_p"]) <= 1.0):
        raise ValueError("explainer_top_p must be within [0.0, 1.0].")

    if not isinstance(cfg["seed"], int) or isinstance(cfg["seed"], bool):
        raise ValueError("seed must be an integer.")

    for flag_key in ("use_hint_filter", "separate_hint_model"):
        if not isinstance(cfg[flag_key], bool):
            raise ValueError(f"{flag_key} must be a boolean.")
    if not isinstance(cfg.get("target_load_in_4bit", False), bool):
        raise ValueError("target_load_in_4bit must be a boolean.")
    if not isinstance(cfg.get("disable_tf32", True), bool):
        raise ValueError("disable_tf32 must be a boolean.")
    if not isinstance(cfg.get("target_use_chat_template", False), bool):
        raise ValueError("target_use_chat_template must be a boolean.")

    if "hint_filter_threshold" in cfg:
        thr = cfg["hint_filter_threshold"]
        if not isinstance(thr, (int, float)) or isinstance(thr, bool):
            raise ValueError(f"hint_filter_threshold must be numeric, got {type(thr).__name__}.")
        if not (0.0 <= float(thr) <= 1.0):
            raise ValueError("hint_filter_threshold must be within [0.0, 1.0].")

    if "hint_filter_max_retries" in cfg:
        retries = cfg["hint_filter_max_retries"]
        if not isinstance(retries, int) or isinstance(retries, bool) or retries < 0:
            raise ValueError("hint_filter_max_retries must be a non-negative integer.")

    if "hint_filter_model" in cfg:
        model_name = cfg["hint_filter_model"]
        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError("hint_filter_model must be a non-empty string.")

    return cfg


def compute_config_hash(cfg: dict[str, Any]) -> str:
    """Return a deterministic 12-character SHA-256 hash of a config dictionary."""
    canonical = json.dumps(cfg, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]


def load_config(path: str | Path) -> dict[str, Any]:
    """Load and validate a YAML configuration file."""
    cfg_path = Path(path)
    with cfg_path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    if not isinstance(raw, dict):
        raise ValueError(f"Configuration file {cfg_path} must contain a YAML mapping.")
    return validate_config(raw)
