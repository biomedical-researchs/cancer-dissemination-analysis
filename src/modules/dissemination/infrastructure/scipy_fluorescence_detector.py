"""Background subtraction, thresholding and morphological filtering of red fluorescence."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import ndimage

from src.modules.dissemination.application.dtos.fluorescence_detection import FluorescenceDetection
from src.modules.dissemination.application.interfaces.fluorescence_detector import IFluorescenceDetector
from src.modules.dissemination.domain.entities.dissemination_error import DisseminationError
from src.modules.dissemination.domain.entities.fluorescence_detection_settings import FluorescenceDetectionSettings

EIGHT = np.ones((3, 3), dtype=bool)


class ScipyFluorescenceDetector(IFluorescenceDetector):
    """See ``FluorescenceDetectionSettings`` for the methods. Threshold statistics come from the
    larva's pixels (whole-body mask), so the dark area around the fish does not dominate them."""

    @staticmethod
    def otsu(values: np.ndarray, bins: int = 256) -> float:
        hist, edges = np.histogram(values, bins=bins)
        centers = (edges[:-1] + edges[1:]) / 2
        w0 = np.cumsum(hist).astype(np.float64)
        w1 = w0[-1] - w0
        m0 = np.cumsum(hist * centers)
        mu0 = np.divide(m0, w0, out=np.zeros_like(m0), where=w0 > 0)
        mu1 = np.divide(m0[-1] - m0, w1, out=np.zeros_like(m0), where=w1 > 0)
        between = w0 * w1 * (mu0 - mu1) ** 2
        return float(centers[int(np.argmax(between))])

    @staticmethod
    def remove_small_objects(mask: np.ndarray, min_px: int) -> np.ndarray:
        labels, n = ndimage.label(mask, structure=EIGHT)
        if n == 0:
            return mask
        sizes = np.bincount(labels.ravel())
        keep = sizes >= min_px
        keep[0] = False
        return keep[labels]

    def detect(self, fluorescence: Any, whole_body_mask: Any,
               settings: FluorescenceDetectionSettings) -> FluorescenceDetection:
        raw = np.asarray(fluorescence)
        body = np.asarray(whole_body_mask, dtype=bool)
        if raw.ndim != 2 or raw.shape != body.shape:
            raise DisseminationError(f"fluorescence {raw.shape} and body mask {body.shape} must be the same 2-D size")
        img = raw.astype(np.float64)
        s = settings
        if s.background == "outside_body_median":
            outside = img[~body]
            level = float(np.median(outside)) if outside.size else 0.0
            signal = img - level
        elif s.background == "tophat":
            size = 2 * s.background_radius_px + 1
            bg = ndimage.grey_opening(img, size=(size, size))
            level, signal = float(bg.mean()), img - bg
        elif s.background == "gaussian":
            bg = ndimage.gaussian_filter(img, sigma=s.background_radius_px)
            level, signal = float(bg.mean()), img - bg
        else:
            level, signal = 0.0, img

        values = signal[body] if body.any() else signal.ravel()
        if s.threshold == "robust":
            med = float(np.median(values))
            mad = 1.4826 * float(np.median(np.abs(values - med)))
            threshold = med + s.threshold_k * mad
        elif s.threshold == "otsu":
            threshold = self.otsu(values)
        else:
            threshold = float(s.fixed_threshold)
        threshold = max(threshold, float(s.min_threshold))

        mask = signal > threshold
        if s.opening_radius_px > 0:
            k = 2 * s.opening_radius_px + 1
            mask = ndimage.binary_opening(mask, structure=np.ones((k, k), dtype=bool))
        mask = self.remove_small_objects(mask, s.min_object_px)

        if np.issubdtype(raw.dtype, np.integer) and mask.any():
            saturated = float((raw[mask] >= np.iinfo(raw.dtype).max).mean())
        else:
            saturated = 0.0
        return FluorescenceDetection(mask=mask, signal=signal, threshold=float(threshold),
                                     background_level=level, saturated_fraction=saturated)
