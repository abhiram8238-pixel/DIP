"""Backwards-compatible wrapper re-exporting Module 9 scoring from modules.scoring."""

from modules.scoring import (
    FORENSIC_DISCLAIMER,
    analyze_morphing_suspicion,
    compute_heuristic_score,
)

__all__ = [
    "FORENSIC_DISCLAIMER",
    "analyze_morphing_suspicion",
    "compute_heuristic_score",
]
