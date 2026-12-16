"""Tumor segmenter tuned for small disseminated cancer cells.

Why a separate segmenter:
    Disseminated cells in the trunk and tail are tiny (about 4-15 px) and dim
    compared with the primary tumor. The shared `AdaptiveTumorSegmenter`
    (min 15 px, Otsu on bright pixels) is tuned for the tumor mass and drops
    many of them. This adapter keeps objects from 4 px and uses hysteresis so
    a faint cell rim stays attached to its bright core.

Bugs it prevents (seen in the earlier dissemination prototype):
    1. MAD = 0: when most fish pixels share one value, `median + k * MAD`
       collapsed to the median and every pixel 1 step brighter became "tumor".
       Here the spread has a floor (`MIN_SIGMA_8BIT`) and the threshold never
       drops below an absolute noise floor (`NOISE_FLOOR_8BIT`).
    2. Blank or constant images: a flat channel produced a full-frame false
       positive. Here a channel whose brightest fish pixel is not clearly above
       the fish median (`MIN_CONTRAST_8BIT`) returns an empty mask.

All thresholds are on an 8-bit scale; 16-bit and float channels are scaled to
that range first.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage

from src.shared.interfaces.tumor_segmenter import TumorSegmenterInterface

EIGHT_CONNECTED = np.ones((3, 3), dtype=bool)


class DisseminationTumorSegmenter(TumorSegmenterInterface):
    """Detect primary tumor and small disseminated cells inside the fish."""

    NOISE_FLOOR_8BIT: float = 25.0
    MIN_SIGMA_8BIT: float = 2.0
    MIN_CONTRAST_8BIT: float = 15.0

    def __init__(
        self,
        min_object_px: int = 4,
        high_k: float = 5.0,
        low_k: float = 3.0,
        smoothing_sigma: float = 0.6,
    ) -> None:
        if min_object_px < 1:
            raise ValueError("min_object_px must be >= 1.")
        if not 0 < low_k <= high_k:
            raise ValueError("Need 0 < low_k <= high_k.")
        if smoothing_sigma < 0:
            raise ValueError("smoothing_sigma must be >= 0.")
        self._min_object_px = int(min_object_px)
        self._high_k = float(high_k)
        self._low_k = float(low_k)
        self._sigma = float(smoothing_sigma)

    @staticmethod
    def to_8bit_scale(image: np.ndarray) -> np.ndarray:
        """Return a float32 copy on a 0-255 scale (flat float images become all zeros)."""
        arr = np.asarray(image)
        if arr.dtype == np.uint8:
            return arr.astype(np.float32)
        if np.issubdtype(arr.dtype, np.integer):
            info = np.iinfo(arr.dtype)
            return (arr.astype(np.float32) - info.min) / float(info.max - info.min) * 255.0
        arr_f = arr.astype(np.float32)
        finite = np.isfinite(arr_f)
        if not finite.any():
            return np.zeros_like(arr_f)
        lo, hi = float(arr_f[finite].min()), float(arr_f[finite].max())
        if hi <= lo:
            return np.zeros_like(arr_f)
        if lo >= 0.0 and hi <= 1.0:
            return np.where(finite, arr_f * 255.0, 0.0).astype(np.float32)
        return np.where(finite, (arr_f - lo) / (hi - lo) * 255.0, 0.0).astype(np.float32)

    def thresholds(self, values: np.ndarray) -> tuple[float, float] | None:
        """Return `(low, high)` hysteresis thresholds, or None when there is no signal."""
        if values.size == 0:
            return None
        med = float(np.median(values))
        mad = 1.4826 * float(np.median(np.abs(values - med)))
        spread = max(mad, self.MIN_SIGMA_8BIT)          # guard against MAD = 0
        peak = float(values.max())
        if peak - med < self.MIN_CONTRAST_8BIT:          # blank / constant channel
            return None
        high = max(self.NOISE_FLOOR_8BIT, med + self._high_k * spread)
        if peak < high:
            return None
        low = max(med + self._low_k * spread, 0.5 * high)
        return low, high

    def segment(self, tumor: np.ndarray, whole_fish_mask: np.ndarray) -> np.ndarray:
        fish = np.asarray(whole_fish_mask, dtype=bool)
        arr = np.asarray(tumor)
        if arr.ndim != 2 or arr.shape != fish.shape:
            raise ValueError(
                f"tumor shape {arr.shape} must match whole_fish_mask shape {fish.shape}."
            )
        empty = np.zeros_like(fish, dtype=bool)
        if not fish.any():
            return empty

        img = self.to_8bit_scale(arr)
        if self._sigma > 0:
            img = ndimage.gaussian_filter(img, sigma=self._sigma)

        limits = self.thresholds(img[fish])
        if limits is None:
            return empty
        low, high = limits

        candidates = (img >= low) & fish
        labels, n = ndimage.label(candidates, structure=EIGHT_CONNECTED)
        if n == 0:
            return empty
        index = np.arange(1, n + 1)
        peaks = ndimage.maximum(img, labels, index)
        sizes = np.bincount(labels.ravel())[1:]
        keep = (np.asarray(peaks) >= high) & (sizes >= self._min_object_px)
        if not keep.any():
            return empty
        return np.isin(labels, index[keep]) & fish
