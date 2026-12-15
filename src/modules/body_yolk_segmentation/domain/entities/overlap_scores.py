"""Dice and IoU of one binary region from pixel counts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class OverlapScores:
    """Overlap of a predicted and a reference binary mask.

    ``dice`` and ``iou`` are ``None`` when both masks are empty (undefined), so
    that averages never silently count an empty-vs-empty case as a perfect score.
    """

    true_positive: int
    false_positive: int
    false_negative: int

    @property
    def is_defined(self) -> bool:
        return (self.true_positive + self.false_positive + self.false_negative) > 0

    @property
    def dice(self) -> Optional[float]:
        if not self.is_defined:
            return None
        return 2.0 * self.true_positive / (2.0 * self.true_positive + self.false_positive + self.false_negative)

    @property
    def iou(self) -> Optional[float]:
        if not self.is_defined:
            return None
        return self.true_positive / (self.true_positive + self.false_positive + self.false_negative)

    def __add__(self, other: "OverlapScores") -> "OverlapScores":
        return OverlapScores(
            self.true_positive + other.true_positive,
            self.false_positive + other.false_positive,
            self.false_negative + other.false_negative,
        )
