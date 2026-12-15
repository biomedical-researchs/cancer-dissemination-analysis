"""A scored near-duplicate candidate pair from the dataset preparation step."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class NearDuplicatePair:
    """One row of ``duplicates.csv`` (notebook 03) plus an optional later human decision.

    ``verdict`` is one of ``duplicate``, ``uncertain``, ``not_duplicate``.
    ``decision`` is ``""``, ``duplicate`` or ``not_duplicate`` (from
    ``decisions/duplicate_decisions.csv``); a non-empty decision overrides the
    automatic verdict.
    """

    a: str
    b: str
    verdict: str
    cross_group: bool = False
    ncc_fish_region: float = float("nan")
    mask_iou: float = float("nan")
    decision: str = ""

    @property
    def effective_verdict(self) -> str:
        return self.decision or self.verdict
