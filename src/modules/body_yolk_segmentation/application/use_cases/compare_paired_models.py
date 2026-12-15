"""Image-by-image comparison of a base and a candidate model on identical validation images."""

from __future__ import annotations

import math
import random
import statistics
from typing import List, Mapping, Optional

from src.modules.body_yolk_segmentation.application.dtos.paired_comparison import PairedComparison
from src.modules.body_yolk_segmentation.domain.entities.body_yolk_segmentation_error import (
    BodyYolkSegmentationError,
)

NAN = float("nan")


def _defined(v: Optional[float]) -> bool:
    return v is not None and not (isinstance(v, float) and math.isnan(v))


class ComparePairedModelsUseCase:
    """Paired statistics of ``candidate - base`` per image.

    * Both models must have been evaluated on exactly the same image stems;
      otherwise the comparison is refused (it would not be paired).
    * Images where either value is undefined (e.g. Dice of an empty-vs-empty
      region) are dropped from that metric, never counted as perfect.
    * Below ``min_n`` images only descriptive means are returned.
    * The bootstrap is seeded, so repeated runs give identical intervals.

    These statistics describe the internal validation split only; they are not
    evidence of performance on other microscopes or labs.
    """

    def __init__(self, n_bootstrap: int = 5000, confidence: float = 0.95, seed: int = 20261214,
                 min_n: int = 5, tie_tolerance: float = 1e-9) -> None:
        if n_bootstrap < 100 or not 0 < confidence < 1 or min_n < 2:
            raise BodyYolkSegmentationError("need n_bootstrap >= 100, 0 < confidence < 1 and min_n >= 2")
        self._n_boot, self._conf, self._seed = n_bootstrap, confidence, seed
        self._min_n, self._tie = min_n, tie_tolerance

    @staticmethod
    def sign_test_p(n_better: int, n_worse: int) -> float:
        """Exact two-sided binomial sign test (p = 0.5) on the non-tied pairs."""
        m = n_better + n_worse
        if m == 0:
            return 1.0
        k = min(n_better, n_worse)
        return min(1.0, 2.0 * sum(math.comb(m, i) for i in range(k + 1)) / 2.0 ** m)

    def _bootstrap_ci(self, diffs: List[float]) -> tuple:
        rng = random.Random(self._seed)
        n = len(diffs)
        means = sorted(sum(rng.choices(diffs, k=n)) / n for _ in range(self._n_boot))
        alpha = (1.0 - self._conf) / 2.0
        lo = means[max(0, int(math.floor(alpha * self._n_boot)))]
        hi = means[min(self._n_boot - 1, int(math.ceil((1.0 - alpha) * self._n_boot)) - 1)]
        return lo, hi

    def execute(self, base: Mapping[str, Optional[float]], candidate: Mapping[str, Optional[float]],
                metric: str, subgroup: str = "all") -> PairedComparison:
        if set(base) != set(candidate):
            only_b, only_c = sorted(set(base) - set(candidate)), sorted(set(candidate) - set(base))
            raise BodyYolkSegmentationError(f"not a paired comparison for {metric}/{subgroup}: "
                                            f"only in base {only_b[:5]}, only in candidate {only_c[:5]}")
        stems = sorted(s for s in base if _defined(base[s]) and _defined(candidate[s]))
        n = len(stems)
        if n == 0:
            return PairedComparison(subgroup, metric, 0, NAN, NAN, NAN, NAN, NAN, NAN, 0, 0, 0, NAN, False,
                                    "no image with a defined value")
        b = [float(base[s]) for s in stems]
        c = [float(candidate[s]) for s in stems]
        diffs = [y - x for x, y in zip(b, c)]
        better = sum(d > self._tie for d in diffs)
        worse = sum(d < -self._tie for d in diffs)
        tied = n - better - worse
        sufficient = n >= self._min_n
        lo, hi = self._bootstrap_ci(diffs) if sufficient else (NAN, NAN)
        p = self.sign_test_p(better, worse) if sufficient else NAN
        note = "" if sufficient else f"n={n} < {self._min_n}: descriptive only"
        return PairedComparison(subgroup, metric, n, sum(b) / n, sum(c) / n, sum(diffs) / n,
                                statistics.median(diffs), lo, hi, better, worse, tied, p, sufficient, note)

    @staticmethod
    def prefer_candidate(base_value: float, candidate_value: float, min_improvement: float = 0.0) -> bool:
        """True only if the candidate beats the base by more than ``min_improvement`` (NaN -> False)."""
        if not (_defined(base_value) and _defined(candidate_value)):
            return False
        return float(candidate_value) > float(base_value) + float(min_improvement)
