"""Paired comparison of two models on the same images for one metric and one subgroup."""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class PairedComparison:
    """``diff`` is always candidate minus base, image by image (positive = candidate better).

    ``ci_low`` / ``ci_high``: percentile bootstrap interval of the mean difference.
    ``sign_test_p``: exact two-sided sign test on the non-tied images.
    Both are NaN when ``sufficient_n`` is False (descriptive means only).
    """

    subgroup: str
    metric: str
    n: int
    mean_base: float
    mean_candidate: float
    mean_diff: float
    median_diff: float
    ci_low: float
    ci_high: float
    n_better: int
    n_worse: int
    n_tied: int
    sign_test_p: float
    sufficient_n: bool
    note: str = ""

    def to_dict(self) -> dict:
        return asdict(self)
