"""Per-image Dice / IoU for body, whole body and yolk at the original resolution."""

from __future__ import annotations

import math
from typing import Dict, Iterable, List, Sequence

import torch

from src.modules.body_yolk_segmentation.domain.entities.overlap_scores import OverlapScores
from src.modules.body_yolk_segmentation.domain.entities.padding_plan import PaddingPlan
from src.modules.body_yolk_segmentation.domain.entities.segmentation_class import SegmentationClass

REGIONS = ("body", "whole_body", "yolk")


class SegmentationMetricsCalculator:
    """Regions: ``body`` = class 1 (body excluding yolk), ``whole_body`` = label > 0
    (yolk included), ``yolk`` = class 2. Padding is cropped away before counting.

    Summary keys (prefix ``val_``):
        dice_<region>, iou_<region>          mean over images (undefined images skipped)
        dice_<region>_global, iou_..._global pooled pixel counts over all images
        fg_dice                              mean(dice_body, dice_yolk): model-selection metric
    """

    def __init__(self, pad_divisor: int) -> None:
        self._divisor = pad_divisor

    @staticmethod
    def _masks(labels: torch.Tensor) -> Dict[str, torch.Tensor]:
        return {"body": labels == int(SegmentationClass.BODY),
                "whole_body": labels > int(SegmentationClass.BACKGROUND),
                "yolk": labels == int(SegmentationClass.YOLK)}

    def per_image(self, pred: torch.Tensor, target: torch.Tensor, heights: Sequence[int],
                  widths: Sequence[int], stems: Sequence[str]) -> List[dict]:
        """``pred`` / ``target``: (B, H_pad, W_pad) integer label maps."""
        rows = []
        for i, stem in enumerate(stems):
            plan = PaddingPlan.for_shape(int(heights[i]), int(widths[i]), self._divisor)
            rs, cs = plan.crop_slices()
            p, t = self._masks(pred[i, rs, cs]), self._masks(target[i, rs, cs])
            row = {"stem": stem}
            for region in REGIONS:
                tp = int((p[region] & t[region]).sum())
                fp = int((p[region] & ~t[region]).sum())
                fn = int((~p[region] & t[region]).sum())
                s = OverlapScores(tp, fp, fn)
                row.update({f"{region}_tp": tp, f"{region}_fp": fp, f"{region}_fn": fn,
                            f"dice_{region}": s.dice, f"iou_{region}": s.iou})
            rows.append(row)
        return rows

    @staticmethod
    def summarize(rows: Iterable[dict], prefix: str = "val_") -> Dict[str, float]:
        rows = list(rows)
        out: Dict[str, float] = {f"{prefix}n_images": float(len(rows))}
        for region in REGIONS:
            for metric in ("dice", "iou"):
                vals = [r[f"{metric}_{region}"] for r in rows if r[f"{metric}_{region}"] is not None]
                out[f"{prefix}{metric}_{region}"] = sum(vals) / len(vals) if vals else math.nan
            pooled = OverlapScores(0, 0, 0)
            for r in rows:
                pooled = pooled + OverlapScores(r[f"{region}_tp"], r[f"{region}_fp"], r[f"{region}_fn"])
            out[f"{prefix}dice_{region}_global"] = pooled.dice if pooled.is_defined else math.nan
            out[f"{prefix}iou_{region}_global"] = pooled.iou if pooled.is_defined else math.nan
        out[f"{prefix}fg_dice"] = (out[f"{prefix}dice_body"] + out[f"{prefix}dice_yolk"]) / 2.0
        return out
