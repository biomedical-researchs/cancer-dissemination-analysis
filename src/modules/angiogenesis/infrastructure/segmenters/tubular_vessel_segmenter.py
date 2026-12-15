"""Tubular blood vessel segmenter inside `whole_fish_mask` (CLAHE + Sato/Meijering).

Why this adapter exists:
    Widefield zebrafish vessel images contain both very bright main trunk vessels
    and delicate, thin sprouting vessels over the yolk sac, plus occasional scale
    bars in the image corner.
    Running local contrast enhancement (CLAHE) and multi-scale tubular ridge
    filtering (Sato or Meijering) strictly inside `whole_fish_mask` highlights
    thin vessel tubes while ignoring corner scale bars and background camera
    noise. Filling tiny internal pinholes keeps thick bright vessels solid so
    skeletonization does not create fake loops.
"""

from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage
from skimage.filters import apply_hysteresis_threshold, meijering, sato, threshold_otsu

from src.modules.angiogenesis.application.interfaces.vessel_segmenter import (
    VesselSegmenterInterface,
)


class TubularVesselSegmenter(VesselSegmenterInterface):
    """Enhance and threshold tubular blood vessels strictly inside `whole_fish_mask`."""

    SUPPORTED_FILTERS = ("sato", "meijering")

    def __init__(
        self,
        filter_method: str = "sato",
        clahe_clip_limit: float = 2.0,
        sigmas: tuple[float, ...] = (1.0, 2.0, 3.0),
        min_object_px: int = 16,
        max_hole_area_px: int = 25,
    ) -> None:
        method = filter_method.strip().lower()
        if method not in self.SUPPORTED_FILTERS:
            raise ValueError(
                f"Unsupported filter_method '{filter_method}'. "
                f"Choose one of {self.SUPPORTED_FILTERS}."
            )
        if clahe_clip_limit <= 0.0:
            raise ValueError("clahe_clip_limit must be > 0.")
        if not sigmas or any(float(s) <= 0.0 for s in sigmas):
            raise ValueError("sigmas must be a non-empty tuple of positive values.")
        if min_object_px < 0:
            raise ValueError("min_object_px must be >= 0.")
        if max_hole_area_px < 0:
            raise ValueError("max_hole_area_px must be >= 0.")

        self._filter_method = method
        self._clahe_clip_limit = float(clahe_clip_limit)
        self._sigmas = tuple(float(s) for s in sigmas)
        self._min_object_px = int(min_object_px)
        self._max_hole_area_px = int(max_hole_area_px)

    @staticmethod
    def _to_uint8(image: np.ndarray) -> np.ndarray:
        """Convert arbitrary numeric microscopy arrays safely to `[0, 255]` `uint8`."""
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
    def _estimate_noise_floor(vessel_u8: np.ndarray, whole_fish_mask: np.ndarray) -> float:
        """Estimate 8-bit background noise floor from pixels outside the fish."""
        outside = vessel_u8[~whole_fish_mask].astype(np.float32)
        if outside.size == 0:
            cutoff = float(np.percentile(vessel_u8, 50.0))
            outside = vessel_u8[vessel_u8 <= cutoff].astype(np.float32)
        if outside.size == 0:
            return 15.0

        med = float(np.median(outside))
        mad = float(np.median(np.abs(outside - med))) * 1.4826
        spread = mad if mad > 0.0 else min(float(np.std(outside)), 15.0)
        return max(15.0, med + 3.0 * spread)

    @staticmethod
    def _remove_small_objects(binary_mask: np.ndarray, min_size_px: int) -> np.ndarray:
        """Drop tiny disconnected speckles smaller than `min_size_px`."""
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

    @staticmethod
    def _fill_small_holes(binary_mask: np.ndarray, max_hole_area_px: int) -> np.ndarray:
        """Fill internal background pinholes up to `max_hole_area_px` pixels.

        We label background components of `~binary_mask`, ignore any component
        that touches the outer image border, and fill only internal holes whose
        pixel area is `<= max_hole_area_px`. Larger spaces between real vessel
        branches stay open.
        """
        mask = np.asarray(binary_mask, dtype=bool)
        if max_hole_area_px <= 0 or not np.any(mask):
            return mask.copy()

        background = ~mask
        if not np.any(background):
            return mask.copy()

        structure = ndimage.generate_binary_structure(rank=2, connectivity=1)
        labeled_bg, num_bg = ndimage.label(background, structure=structure)
        if num_bg == 0:
            return mask.copy()

        border_labels = set(
            np.unique(
                np.concatenate(
                    [
                        labeled_bg[0, :],
                        labeled_bg[-1, :],
                        labeled_bg[:, 0],
                        labeled_bg[:, -1],
                    ]
                )
            )
        )
        border_labels.discard(0)

        sizes = np.bincount(labeled_bg.ravel())
        fill_labels = sizes <= int(max_hole_area_px)
        fill_labels[0] = False
        for border_id in border_labels:
            fill_labels[int(border_id)] = False

        return np.logical_or(mask, fill_labels[labeled_bg])

    def segment(
        self,
        vasculature: np.ndarray,
        whole_fish_mask: np.ndarray,
    ) -> np.ndarray:
        """Detect binary blood vessels inside `whole_fish_mask`."""
        fish_mask = np.asarray(whole_fish_mask, dtype=bool)
        vasc_arr = np.asarray(vasculature)
        if vasc_arr.ndim != 2 or vasc_arr.shape != fish_mask.shape:
            raise ValueError(
                f"vasculature shape {vasc_arr.shape} must match whole_fish_mask shape {fish_mask.shape}."
            )
        if not np.any(fish_mask):
            return np.zeros_like(fish_mask, dtype=bool)

        vessel_u8 = self._to_uint8(vasc_arr)
        noise_floor = self._estimate_noise_floor(vessel_u8, fish_mask)

        # Mask out external background and scale bars before contrast enhancement.
        masked_u8 = np.where(fish_mask, vessel_u8, 0).astype(np.uint8)
        clahe = cv2.createCLAHE(
            clipLimit=self._clahe_clip_limit,
            tileGridSize=(8, 8),
        )
        enhanced_u8 = clahe.apply(masked_u8)
        enhanced_f32 = enhanced_u8.astype(np.float32) / 255.0

        if self._filter_method == "sato":
            ridge_resp = sato(enhanced_f32, sigmas=self._sigmas, black_ridges=False)
        else:
            ridge_resp = meijering(enhanced_f32, sigmas=self._sigmas, black_ridges=False)

        ridge_resp = np.where(fish_mask, ridge_resp, 0.0).astype(np.float32)
        max_resp = float(ridge_resp.max())
        if max_resp <= 1e-8:
            return np.zeros_like(fish_mask, dtype=bool)

        resp_norm = ridge_resp / max_resp
        gated = np.where(
            fish_mask & (resp_norm > 0.05) & (vessel_u8.astype(np.float32) > noise_floor),
            resp_norm,
            0.0,
        )

        fish_samples = gated[fish_mask]
        positive_samples = fish_samples[fish_samples > 0.0]
        if positive_samples.size == 0:
            return np.zeros_like(fish_mask, dtype=bool)

        if np.unique(fish_samples).size >= 2:
            t_high = float(threshold_otsu(fish_samples))
        else:
            t_high = float(np.median(positive_samples))

        t_high = max(t_high, 0.05)
        t_low = max(0.45 * t_high, 0.05)
        raw_vessels = apply_hysteresis_threshold(gated, low=t_low, high=t_high)
        raw_vessels = raw_vessels & fish_mask & (gated > 0.0)

        cleaned = self._remove_small_objects(
            raw_vessels,
            min_size_px=self._min_object_px,
        )
        filled = self._fill_small_holes(
            cleaned,
            max_hole_area_px=self._max_hole_area_px,
        )
        return np.logical_and(filled, fish_mask)
