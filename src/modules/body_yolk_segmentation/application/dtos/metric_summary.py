"""Descriptive statistics and a confidence interval of one metric in one subgroup."""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class MetricSummary:
    """``ci_low`` / ``ci_high``: percentile bootstrap interval of the mean;
    ``median_ci_*`` the same for the median (NaN when not computed).

    ``ci_method``: ``cluster_bootstrap`` (clusters, e.g. experiments, resampled
    with replacement), ``image_bootstrap`` (too few clusters: the interval
    ignores clustering and is probably too narrow) or ``none`` (too few images).
    """

    subgroup: str
    region: str
    metric: str
    n: int
    n_undefined: int
    n_clusters: int
    mean: float
    sd: float
    median: float
    q1: float
    q3: float
    minimum: float
    maximum: float
    ci_low: float
    ci_high: float
    median_ci_low: float
    median_ci_high: float
    ci_method: str
    note: str = ""

    def to_dict(self) -> dict:
        return asdict(self)
