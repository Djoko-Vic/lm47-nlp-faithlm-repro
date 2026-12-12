"""NLI-based contrary-hint filter hook (gated by `cfg['use_hint_filter']`).

Owned by the verification/improvement teammate. Currently a pass-through stub
so Gate G1 integration tests can verify hook dispatch cleanly.
"""

from __future__ import annotations

from typing import Any


def filter_hint(explanation: str, hint: str, cfg: dict[str, Any]) -> str:
    """Filter or regenerate a contrary hint that fails NLI contradiction check.

    TODO (verification/improvement teammate): replace pass-through with NLI check.
    """
    _ = (explanation, cfg)
    return hint
