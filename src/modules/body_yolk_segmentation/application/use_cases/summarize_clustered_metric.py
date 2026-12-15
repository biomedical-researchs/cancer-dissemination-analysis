"""Mean, median, SD and cluster-aware bootstrap intervals of a per-image metric."""

from __future__ import annotations

import math
import random
import statistics
from collections import defaultdict
from typing import Dict, List, Mapping, Optional

from src.modules.body_yolk_segmentation.application.dtos.metric_summary import MetricSummary
from src.modules.body_yolk_segmentation.domain.entities.body_yolk_segmentation_error import (
    BodyYolkSegmentationError,
)

NAN = float("nan")


def _defined(v: Optional[float]) -> bool:
    return v is not None and not (isinstance(v, float) and (math.isnan(v) or math.isinf(v)))


def _quantile(sorted_vals: List[float], q: float) -> float:
    """Linear interpolation between order statistics (numpy's default)."""
    if not sorted_vals:
        return NAN
    pos = (len(sorted_vals) - 1) * q
    lo, hi = int(math.floor(pos)), int(math.ceil(pos))
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (pos - lo)


class SummarizeClusteredMetricUseCase:
    """Images from the same experiment are not independent. The interval resamples
    whole clusters (e.g. experiments) with replacement, keeping every image of a
    drawn cluster, so between-experiment variation widens the interval.

    * ``min_clusters`` or more clusters -> cluster bootstrap;
    * fewer clusters -> image-level bootstrap, flagged as ignoring clustering;
    * fewer than ``min_n`` defined images -> descriptive statistics only.

    Undefined values (e.g. a distance when the prediction is empty) are excluded
    and counted in ``n_undefined``. The bootstrap is seeded (reproducible).
    """

    def __init__(self, n_bootstrap: int = 5000, confidence: float = 0.95, seed: int = 20261214,
                 min_n: int = 10, min_clusters: int = 5) -> None:
        if n_bootstrap < 100 or not 0 < confidence < 1 or min_n < 2 or min_clusters < 2:
            raise BodyYolkSegmentationError("need n_bootstrap >= 100, 0 < confidence < 1, min_n >= 2, min_clusters >= 2")
        self._n_boot, self._conf, self._seed = n_bootstrap, confidence, seed
        self._min_n, self._min_clusters = min_n, min_clusters

    def _interval(self, stats: List[float]) -> tuple:
        stats = sorted(stats)
        alpha = (1.0 - self._conf) / 2.0
        return _quantile(stats, alpha), _quantile(stats, 1.0 - alpha)

    def execute(self, values: Mapping[str, Optional[float]], clusters: Mapping[str, str], metric: str,
                region: str = "", subgroup: str = "all", median_ci: bool = False) -> MetricSummary:
        missing = [s for s in values if s not in clusters]
        if missing:
            raise BodyYolkSegmentationError(f"no cluster label for {missing[:5]}")
        stems = sorted(s for s in values if _defined(values[s]))
        n, n_undef = len(stems), len(values) - len(stems)
        by_cluster: Dict[str, List[float]] = defaultdict(list)
        for s in stems:
            by_cluster[str(clusters[s]) or f"__image__{s}"].append(float(values[s]))
        k = len(by_cluster)
        if n == 0:
            return MetricSummary(subgroup, region, metric, 0, n_undef, 0, *([NAN] * 11), "none",
                                 "no image with a defined value")
        vals = sorted(float(values[s]) for s in stems)
        mean = sum(vals) / n
        sd = statistics.stdev(vals) if n > 1 else NAN
        desc = (mean, sd, _quantile(vals, 0.5), _quantile(vals, 0.25), _quantile(vals, 0.75), vals[0], vals[-1])
        if n < self._min_n:
            return MetricSummary(subgroup, region, metric, n, n_undef, k, *desc, NAN, NAN, NAN, NAN, "none",
                                 f"n={n} < {self._min_n}: descriptive only")
        rng = random.Random(self._seed)
        means, medians = [], []
        if k >= self._min_clusters:
            method, note = "cluster_bootstrap", ""
            groups = list(by_cluster.values())
            sums, counts = [sum(g) for g in groups], [len(g) for g in groups]
            idx = range(k)
            for _ in range(self._n_boot):
                pick = rng.choices(idx, k=k)
                means.append(sum(sums[i] for i in pick) / sum(counts[i] for i in pick))
                if median_ci:
                    medians.append(statistics.median([v for i in pick for v in groups[i]]))
        else:
            method = "image_bootstrap"
            note = f"only {k} cluster(s) (< {self._min_clusters}): interval ignores clustering and is likely too narrow"
            for _ in range(self._n_boot):
                sample = rng.choices(vals, k=n)
                means.append(sum(sample) / n)
                if median_ci:
                    medians.append(statistics.median(sample))
        lo, hi = self._interval(means)
        mlo, mhi = self._interval(medians) if median_ci else (NAN, NAN)
        return MetricSummary(subgroup, region, metric, n, n_undef, k, *desc, lo, hi, mlo, mhi, method, note)
