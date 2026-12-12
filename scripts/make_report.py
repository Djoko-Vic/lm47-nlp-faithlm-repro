#!/usr/bin/env python3
"""Aggregate multi-seed JSONL outputs into summary tables and figures (M4/M8)."""

from __future__ import annotations

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate FaithLM runs into report artifacts.")
    parser.add_argument("--input-dir", type=str, default="results/raw")
    parser.add_argument("--output-dir", type=str, default="results/figures")
    _ = parser.parse_args()
    raise NotImplementedError("Report aggregation and plotting are scheduled for M4/M8.")


if __name__ == "__main__":
    main()
