"""Compares candidate (e.g. CPU) inference with reference (e.g. GPU) inference against fixed tolerances."""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np

from src.modules.body_yolk_segmentation.application.dtos.parity_tolerances import ParityTolerances
from src.modules.body_yolk_segmentation.domain.entities.segmentation_class import SegmentationClass

_REGIONS = {
    "body": lambda m: m == int(SegmentationClass.BODY),
    "whole_body": lambda m: m > int(SegmentationClass.BACKGROUND),
    "yolk": lambda m: m == int(SegmentationClass.YOLK),
}


class InferenceParityChecker:
    """Per-image numerical agreement of two inference runs on the same validation images."""

    def __init__(self, tolerances: ParityTolerances = ParityTolerances()) -> None:
        self.tolerances = tolerances

    @staticmethod
    def _dice(a: np.ndarray, b: np.ndarray) -> float:
        denom = int(a.sum()) + int(b.sum())
        return 1.0 if denom == 0 else 2.0 * int(np.logical_and(a, b).sum()) / denom

    def compare_image(self, reference_label: np.ndarray, reference_prob: np.ndarray, candidate_label: np.ndarray,
                      candidate_prob: np.ndarray, annotation: Optional[np.ndarray] = None) -> Dict[str, float]:
        if reference_label.shape != candidate_label.shape or reference_prob.shape != candidate_prob.shape:
            raise ValueError("reference and candidate outputs differ in shape")
        row: Dict[str, float] = {
            "max_abs_probability_diff": float(np.abs(reference_prob.astype(np.float64)
                                                     - candidate_prob.astype(np.float64)).max()),
            "label_disagreement": float((reference_label != candidate_label).mean()),
        }
        for name, region in _REGIONS.items():
            row[f"dice_vs_reference_{name}"] = self._dice(region(reference_label), region(candidate_label))
            if annotation is not None:
                ref_gt = self._dice(region(reference_label), region(annotation))
                cand_gt = self._dice(region(candidate_label), region(annotation))
                row[f"reference_dice_{name}"] = ref_gt
                row[f"candidate_dice_{name}"] = cand_gt
                row[f"reference_dice_abs_diff_{name}"] = abs(ref_gt - cand_gt)
        return row

    def violations(self, row: Dict[str, float]) -> List[str]:
        t = self.tolerances
        out: List[str] = []
        if row["max_abs_probability_diff"] > t.max_abs_probability_diff:
            out.append(f"max |dp| {row['max_abs_probability_diff']:.3g} > {t.max_abs_probability_diff}")
        if row["label_disagreement"] > t.max_label_disagreement:
            out.append(f"label disagreement {row['label_disagreement']:.3g} > {t.max_label_disagreement}")
        for name in _REGIONS:
            d = row[f"dice_vs_reference_{name}"]
            if d < t.min_dice_vs_reference:
                out.append(f"{name} Dice vs reference {d:.6f} < {t.min_dice_vs_reference}")
            key = f"reference_dice_abs_diff_{name}"
            if key in row and row[key] > t.max_reference_dice_abs_diff:
                out.append(f"{name} |dDice vs annotation| {row[key]:.3g} > {t.max_reference_dice_abs_diff}")
        return out
