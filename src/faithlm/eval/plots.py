"""Plotting helpers for step-wise fidelity curves (Figure 3) and comparisons."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def plot_fidelity_curve(jsonl_paths: list[str | Path], output_path: str | Path, *, carry_forward: bool = True) -> None:
    """Plot mean ± std fidelity across optimization steps (5, 10, 15, 20)."""
    raise NotImplementedError("Plotting utilities will be implemented at M4/M6.")
