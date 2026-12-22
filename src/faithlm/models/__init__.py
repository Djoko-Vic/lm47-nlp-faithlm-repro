"""Target and explainer model abstractions."""

from __future__ import annotations


def configure_cuda_determinism(disable_tf32: bool = True) -> None:
    """Optionally disable TF32 on Ampere+ GPUs (e.g., A100) for FP32 parity with T4."""
    if not disable_tf32:
        return
    import torch

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
