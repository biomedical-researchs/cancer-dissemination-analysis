"""Quality-control flags computed from the masks and the softmax output (read-only)."""

from __future__ import annotations

from typing import Any, List

import numpy as np
from scipy import ndimage

from src.modules.body_yolk_segmentation.application.dtos.segmentation_result import SegmentationResult
from src.modules.body_yolk_segmentation.application.interfaces.mask_quality_inspector import IMaskQualityInspector
from src.modules.body_yolk_segmentation.domain.entities.mask_quality_thresholds import MaskQualityThresholds
from src.shared.contracts.quality_warning import QualityWarning

_EIGHT_CONNECTED = np.ones((3, 3), dtype=bool)


class NumpyMaskQualityInspector(IMaskQualityInspector):
    """Flags gross failures; the masks themselves are never altered.

    Codes: WHOLE_BODY_EMPTY (critical), WHOLE_BODY_AREA_ATYPICAL, WHOLE_BODY_MULTIPLE_COMPONENTS,
    YOLK_EMPTY, YOLK_MULTIPLE_COMPONENTS, YOLK_FRACTION_ATYPICAL, LOW_CONFIDENCE (warning);
    SMALL_FRAGMENTS, WHOLE_BODY_TOUCHES_BORDER, RGB_INPUT_NOT_GRAY (info).
    Components use 8-connectivity; areas are in pixels.
    """

    needs_probabilities = True

    def __init__(self, thresholds: MaskQualityThresholds = MaskQualityThresholds()) -> None:
        self._t = thresholds

    def _component_sizes(self, mask: np.ndarray) -> np.ndarray:
        labels, n = ndimage.label(mask, structure=_EIGHT_CONNECTED)
        return np.bincount(labels.ravel())[1:] if n else np.zeros(0, dtype=np.int64)

    def inspect(self, image: Any, result: SegmentationResult) -> List[QualityWarning]:
        t = self._t
        out: List[QualityWarning] = []
        whole = np.asarray(result.whole_body_mask, dtype=bool)
        yolk = np.asarray(result.yolk_mask, dtype=bool)

        img = np.asarray(image)
        if img.ndim == 3:
            ch = img.astype(np.int16)
            diff = int(max(np.abs(ch[..., 0] - ch[..., 1]).max(), np.abs(ch[..., 1] - ch[..., 2]).max()))
            if diff > t.max_rgb_channel_difference:
                out.append(QualityWarning("RGB_INPUT_NOT_GRAY", "info",
                                          f"RGB input is not gray (max channel difference {diff}); converted with the "
                                          "BT.601 luma transform used for training", float(diff)))

        area = int(whole.sum())
        if area == 0:
            out.append(QualityWarning("WHOLE_BODY_EMPTY", "critical", "no larva was segmented in this image", 0.0))
            return out

        frac = area / whole.size
        lo, hi = t.whole_body_area_fraction
        if not lo <= frac <= hi:
            out.append(QualityWarning("WHOLE_BODY_AREA_ATYPICAL", "warning",
                                      f"whole body covers {frac:.1%} of the image (expected {lo:.0%}-{hi:.0%})", frac))

        n_small = 0
        sizes = self._component_sizes(whole)
        n_big = int((sizes >= t.min_component_px).sum())
        n_small += int((sizes < t.min_component_px).sum())
        if n_big > 1:
            out.append(QualityWarning("WHOLE_BODY_MULTIPLE_COMPONENTS", "warning",
                                      f"whole body consists of {n_big} separate regions of >= {t.min_component_px} px "
                                      "(several larvae, or a broken mask)", float(n_big)))

        yolk_area = int(yolk.sum())
        if yolk_area == 0:
            out.append(QualityWarning("YOLK_EMPTY", "warning", "no yolk sac was segmented", 0.0))
        else:
            ysizes = self._component_sizes(yolk)
            ny_big = int((ysizes >= t.min_component_px).sum())
            n_small += int((ysizes < t.min_component_px).sum())
            if ny_big > 1:
                out.append(QualityWarning("YOLK_MULTIPLE_COMPONENTS", "warning",
                                          f"yolk sac consists of {ny_big} separate regions of >= {t.min_component_px} px",
                                          float(ny_big)))
            yfrac = yolk_area / area
            ylo, yhi = t.yolk_to_whole_body_fraction
            if not ylo <= yfrac <= yhi:
                out.append(QualityWarning("YOLK_FRACTION_ATYPICAL", "warning",
                                          f"yolk sac is {yfrac:.1%} of the whole body (expected {ylo:.0%}-{yhi:.0%})",
                                          yfrac))
        if n_small:
            out.append(QualityWarning("SMALL_FRAGMENTS", "info",
                                      f"{n_small} mask fragment(s) smaller than {t.min_component_px} px "
                                      "(kept: no post-processing)", float(n_small)))

        edges = [name for name, row in (("top", whole[0]), ("bottom", whole[-1]), ("left", whole[:, 0]),
                                        ("right", whole[:, -1])) if row.any()]
        if edges:
            out.append(QualityWarning("WHOLE_BODY_TOUCHES_BORDER", "info",
                                      f"whole body touches the {', '.join(edges)} image border (larva may be cut off)",
                                      float(len(edges))))

        if result.probabilities is not None:
            pmax = np.asarray(result.probabilities).max(axis=0)
            uncertain = float((pmax[whole] < t.low_confidence_probability).mean())
            if uncertain > t.max_uncertain_foreground_fraction:
                out.append(QualityWarning("LOW_CONFIDENCE", "warning",
                                          f"{uncertain:.1%} of the larva's pixels have a maximum class probability "
                                          f"below {t.low_confidence_probability}", uncertain))
        return out
