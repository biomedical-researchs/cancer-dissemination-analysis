"""Pure domain service: remove vessel-channel bleed-through from the tumor channel.

Why this step exists:
    In many stacks (especially ones rebuilt from compressed RGB images such
    as XePhIR), bright vessels also leave a weak copy of themselves in the
    tumor channel. Without correction, every vessel segment becomes a row of
    tiny "disseminated cells" (on the XePhIR MDA-MB231 stacks: 470-620 foci
    instead of the 30-50 that are visible).

How it works (linear unmixing with a self-estimated coefficient):
    1. Take fish pixels where the vessel channel is clearly bright, both
       channels are below saturation, and the tumor channel is weaker than the
       vessel channel (so real red cells do not inflate the estimate).
    2. k = the `quantile` (default 90th percentile) of tumor / vessel there,
       clipped to [0, 1].
    3. corrected_tumor = max(0, tumor - k * vessel), in the input dtype.
    A real tumor cell on top of a vessel keeps most of its signal, because it
    is much brighter than k times the vessel.
"""

from __future__ import annotations

import numpy as np


class ChannelCrosstalkCorrector:
    """Estimate and subtract the vessel -> tumor bleed-through."""

    def __init__(
        self,
        quantile: float = 0.90,
        min_vessel_fraction: float = 0.25,
        min_pixels: int = 200,
    ) -> None:
        if not 0.0 < quantile < 1.0:
            raise ValueError("quantile must be in (0, 1).")
        self._q = float(quantile)
        self._min_vessel_fraction = float(min_vessel_fraction)
        self._min_pixels = int(min_pixels)

    @staticmethod
    def _saturation(channel: np.ndarray) -> float:
        """Clipped pixels carry no ratio information: the dtype maximum for integers."""
        arr = np.asarray(channel)
        if np.issubdtype(arr.dtype, np.integer):
            return float(np.iinfo(arr.dtype).max)
        return float("inf")

    def estimate(self, tumor: np.ndarray, vessel: np.ndarray, fish_mask: np.ndarray) -> float:
        """Return the bleed-through coefficient k in [0, 1] (0 when it cannot be estimated)."""
        t = np.asarray(tumor, dtype=np.float64)
        v = np.asarray(vessel, dtype=np.float64)
        fish = np.asarray(fish_mask, dtype=bool)
        if t.shape != v.shape or t.shape != fish.shape or not fish.any():
            return 0.0
        v_fish = v[fish]
        v_ref = float(np.percentile(v_fish, 99.9))
        if v_ref <= 0:
            return 0.0
        sel = (
            fish
            & (v >= self._min_vessel_fraction * v_ref)
            & (v < self._saturation(vessel))
            & (t < self._saturation(tumor))
            & (t < v)
        )
        if int(np.count_nonzero(sel)) < self._min_pixels:
            return 0.0
        ratio = t[sel] / v[sel]
        return float(np.clip(np.quantile(ratio, self._q), 0.0, 1.0))

    @staticmethod
    def correct(tumor: np.ndarray, vessel: np.ndarray, k: float) -> np.ndarray:
        """Return `max(0, tumor - k * vessel)` in the tumor's own dtype."""
        t = np.asarray(tumor)
        if k <= 0:
            return t.copy()
        out = np.clip(t.astype(np.float64) - k * np.asarray(vessel, dtype=np.float64), 0.0, None)
        if np.issubdtype(t.dtype, np.integer):
            return np.round(out).astype(t.dtype)
        return out.astype(t.dtype)
