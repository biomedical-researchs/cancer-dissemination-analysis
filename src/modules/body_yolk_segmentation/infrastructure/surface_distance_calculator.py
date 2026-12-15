"""Boundary-based distances between a predicted and a reference binary mask (HD95, mean surface distance)."""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

import numpy as np
from scipy import ndimage


class SurfaceDistanceCalculator:
    """Symmetric surface distances on a 2-D pixel grid.

    Boundary pixels are ``mask XOR erode(mask)`` with a 4-connected (cross)
    structuring element; pixels outside the image count as background, so a mask
    touching the image border has a boundary there. For every boundary pixel of
    one mask, the Euclidean distance to the nearest boundary pixel of the other
    mask is taken (exact distance transform). This is the definition of MONAI's
    ``compute_hausdorff_distance`` / ``compute_average_surface_distance``.

    * ``hd95``: max of the two directed 95th percentiles (non-directed HD95).
    * ``msd``: mean of all distances of both directions (average symmetric
      surface distance, ASSD).

    Units are those of ``spacing``: the default (1, 1) gives pixels. Distances are
    undefined (``None``) when either mask is empty; ``status`` says why, so
    missed structures are counted instead of silently dropped.
    """

    def __init__(self, spacing: Sequence[float] = (1.0, 1.0), percentile: float = 95.0) -> None:
        if len(spacing) != 2 or any(s <= 0 for s in spacing):
            raise ValueError(f"spacing must be two positive numbers, got {spacing}")
        if not 0 < percentile <= 100:
            raise ValueError(f"percentile must be in (0, 100], got {percentile}")
        self.spacing = tuple(float(s) for s in spacing)
        self.percentile = float(percentile)
        self._structure = ndimage.generate_binary_structure(2, 1)

    def boundary(self, mask: np.ndarray) -> np.ndarray:
        mask = np.asarray(mask, dtype=bool)
        return mask & ~ndimage.binary_erosion(mask, structure=self._structure, border_value=0)

    def directed(self, from_mask: np.ndarray, to_mask: np.ndarray) -> np.ndarray:
        """Distances from every boundary pixel of ``from_mask`` to the boundary of ``to_mask``."""
        to_edges = self.boundary(to_mask)
        dist = ndimage.distance_transform_edt(~to_edges, sampling=self.spacing)
        return dist[self.boundary(from_mask)]

    def compute(self, pred: np.ndarray, ref: np.ndarray) -> Tuple[Optional[float], Optional[float], str]:
        """Return ``(hd95, msd, status)``; status is ok / both_empty / pred_empty / ref_empty."""
        pred, ref = np.asarray(pred, dtype=bool), np.asarray(ref, dtype=bool)
        if pred.shape != ref.shape or pred.ndim != 2:
            raise ValueError(f"expected two 2-D masks of equal shape, got {pred.shape} and {ref.shape}")
        has_p, has_r = bool(pred.any()), bool(ref.any())
        if not (has_p or has_r):
            return None, None, "both_empty"
        if not has_p:
            return None, None, "pred_empty"
        if not has_r:
            return None, None, "ref_empty"
        d_pr, d_rp = self.directed(pred, ref), self.directed(ref, pred)
        hd = max(float(np.percentile(d_pr, self.percentile)), float(np.percentile(d_rp, self.percentile)))
        msd = float((d_pr.sum() + d_rp.sum()) / (d_pr.size + d_rp.size))
        return hd, msd, "ok"
