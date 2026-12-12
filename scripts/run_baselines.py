#!/usr/bin/env python3
"""Run SelfExp and Self-consistency baselines (scheduled for M5)."""

from __future__ import annotations

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(description="Run FaithLM baselines (M5).")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--method", choices=["selfexp", "selfconsistency"], required=True)
    _ = parser.parse_args()
    raise NotImplementedError("Baseline execution is scheduled for M5.")


if __name__ == "__main__":
    main()
