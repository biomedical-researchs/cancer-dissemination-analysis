"""Adaptive tumor fluorescence segmenter inside `whole_fish_mask`.

Why this adapter exists:
    8-bit fluorescence images (especially compressed web stacks) often have a
    dim background noise floor around intensities `1..15` across the yolk sac.
    A naive threshold without a noise-floor guard would mistake dim yolk glow
    for cancer. This adapter estimates the fish's background noise floor using
    median + MAD statistics, enforces a safe 8-bit floor, and uses Otsu
    hysteresis thresholding to capture both bright tumor cores and their attached
    cellular rims inside `whole_fish_mask`.
"""

from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage
from skimage.filters import apply_hysteresis_threshold, threshold_otsu

from src.shared.interfaces.tumor_segmenter import TumorSegmenterInterface


class AdaptiveTumorSegmenter(TumorSegmenterInterface):
    """Segment fluorescent tumor masses inside `whole_fish_mask`.

    `min_object_px` sets the smallest tumor blob we keep. Each module can pick
    its own value (angiogenesis uses 15 px).
    """

    MIN_8BIT_NOISE_FLOOR: float = 25.0

    def __init__(self, min_object_px: int = 15) -> None:
        if min_object_px < 0:
            raise ValueError("min_object_px must be >= 0.")
        self._min_object_px = int(min_object_px)

    @staticmethod
    def _to_uint8(image: np.ndarray) -> np.ndarray:
        """Convert arbitrary numeric tumor channels safely to `[0, 255]` `uint8`."""
        arr = np.asarray(image)
        if arr.dtype == np.uint8:
            return arr
        arr_f = arr.astype(np.float32)
        lo = float(np.min(arr_f))
        hi = float(np.max(arr_f))
        if hi <= lo:
            return np.zeros_like(arr_f, dtype=np.uint8)
        scaled = np.clip((arr_f - lo) / (hi - lo) * 255.0, 0.0, 255.0)
        return np.round(scaled).astype(np.uint8)

    @staticmethod
    def _remove_small_objects(binary_mask: np.ndarray, min_size_px: int) -> np.ndarray:
        """Remove isolated fluorescent specks smaller than `min_size_px`."""
        if min_size_px <= 1 or not np.any(binary_mask):
            return binary_mask.astype(bool, copy=True)

        structure = np.ones((3, 3), dtype=np.int32)
        labeled, num_features = ndimage.label(binary_mask, structure=structure)
        if num_features == 0:
            return np.zeros_like(binary_mask, dtype=bool)

        sizes = np.bincount(labeled.ravel())
        keep = sizes >= int(min_size_px)
        keep[0] = False
        return keep[labeled].astype(bool)

    def segment(
        self,
        tumor: np.ndarray,
        whole_fish_mask: np.ndarray,
    ) -> np.ndarray:
        """Detect binary tumor regions strictly inside `whole_fish_mask`."""
        fish_mask = np.asarray(whole_fish_mask, dtype=bool)
        tumor_arr = np.asarray(tumor)
        if tumor_arr.ndim != 2 or tumor_arr.shape != fish_mask.shape:
            raise ValueError(
                f"tumor shape {tumor_arr.shape} must match whole_fish_mask shape {fish_mask.shape}."
            )
        if not np.any(fish_mask):
            return np.zeros_like(fish_mask, dtype=bool)

        tumor_u8 = self._to_uint8(tumor_arr)
        smoothed = cv2.GaussianBlur(tumor_u8, (3, 3), 0).astype(np.float32)

        fish_vals = smoothed[fish_mask]
        med = float(np.median(fish_vals))
        mad = float(np.median(np.abs(fish_vals - med))) * 1.4826
        noise_floor = max(self.MIN_8BIT_NOISE_FLOOR, med + 4.0 * max(mad, 2.0))

        if float(fish_vals.max()) < noise_floor:
            return np.zeros_like(fish_mask, dtype=bool)

        # Compute Otsu threshold on pixels that rise above the dark tissue background.
        above_bg = fish_vals[fish_vals > (med + 2.0 * max(mad, 1.0))]
        if above_bg.size >= 10 and np.unique(above_bg).size >= 2:
            otsu_val = float(threshold_otsu(above_bg))
            t_high = max(noise_floor, otsu_val)
        else:
            t_high = noise_floor

        t_low = max(noise_floor, 0.70 * t_high)
        masked_signal = np.where(fish_mask, smoothed, 0.0)
        raw_tumor = apply_hysteresis_threshold(masked_signal, low=t_low, high=t_high)
        raw_tumor = raw_tumor & fish_mask & (masked_signal >= t_low)

        cleaned = self._remove_small_objects(
            raw_tumor,
            min_size_px=self._min_object_px,
        )
        return (ndimage.binary_fill_holes(cleaned) & fish_mask).astype(bool)
