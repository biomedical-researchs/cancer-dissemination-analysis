"""Per-image overlap, detection and boundary metrics for the final held-out evaluation."""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import torch

from src.modules.body_yolk_segmentation.domain.entities.segmentation_class import SegmentationClass
from src.modules.body_yolk_segmentation.infrastructure.segmentation_metrics_calculator import (
    REGIONS,
    SegmentationMetricsCalculator,
)
from src.modules.body_yolk_segmentation.infrastructure.surface_distance_calculator import SurfaceDistanceCalculator


def _ratio(num: int, den: int) -> Optional[float]:
    return num / den if den > 0 else None


class FinalEvaluationMetricsCalculator:
    """Extends the training / validation metrics without changing them.

    Dice, IoU and the pixel counts come from ``SegmentationMetricsCalculator``
    (identical definitions to notebooks 04 and 05). Added per region:
        precision = TP / (TP + FP)   (undefined if nothing was predicted)
        recall    = TP / (TP + FN)   (undefined if the reference is empty)
        hd95, msd from ``SurfaceDistanceCalculator`` (+ ``<region>_distance_status``)
        ref_area_px, pred_area_px
    plus the 3 x 3 pixel confusion counts ``conf_<ref>_<pred>``.

    Inputs are label maps at the original resolution (0 background, 1 body, 2 yolk).
    """

    CLASS_NAMES = ("bg", "body", "yolk")

    def __init__(self, distance: Optional[SurfaceDistanceCalculator] = None) -> None:
        self._overlap = SegmentationMetricsCalculator(pad_divisor=1)
        self._distance = distance or SurfaceDistanceCalculator()

    @staticmethod
    def region_masks(label: np.ndarray) -> Dict[str, np.ndarray]:
        return {"body": label == int(SegmentationClass.BODY),
                "whole_body": label > int(SegmentationClass.BACKGROUND),
                "yolk": label == int(SegmentationClass.YOLK)}

    def per_image(self, pred: np.ndarray, ref: np.ndarray, stem: str) -> dict:
        pred, ref = np.asarray(pred), np.asarray(ref)
        if pred.shape != ref.shape or pred.ndim != 2:
            raise ValueError(f"{stem}: expected two (H, W) label maps of equal shape, got {pred.shape} / {ref.shape}")
        h, w = ref.shape
        row = self._overlap.per_image(torch.from_numpy(pred.astype(np.int64))[None],
                                      torch.from_numpy(ref.astype(np.int64))[None], [h], [w], [stem])[0]
        pm, rm = self.region_masks(pred), self.region_masks(ref)
        for region in REGIONS:
            tp, fp, fn = row[f"{region}_tp"], row[f"{region}_fp"], row[f"{region}_fn"]
            hd, msd, status = self._distance.compute(pm[region], rm[region])
            row.update({f"precision_{region}": _ratio(tp, tp + fp), f"recall_{region}": _ratio(tp, tp + fn),
                        f"hd95_{region}": hd, f"msd_{region}": msd, f"{region}_distance_status": status,
                        f"{region}_ref_area_px": int(rm[region].sum()), f"{region}_pred_area_px": int(pm[region].sum())})
        conf = np.bincount(ref.astype(np.int64).ravel() * 3 + pred.astype(np.int64).ravel(), minlength=9).reshape(3, 3)
        for i, a in enumerate(self.CLASS_NAMES):
            for j, b in enumerate(self.CLASS_NAMES):
                row[f"conf_{a}_{b}"] = int(conf[i, j])
        return row
