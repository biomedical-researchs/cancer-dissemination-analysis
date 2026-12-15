"""Splits detected fluorescence by anatomy and computes the dissemination measurements."""

from __future__ import annotations

from typing import Any, List

import numpy as np
from scipy import ndimage

from src.modules.dissemination.application.dtos.dissemination_analysis import DisseminationAnalysis
from src.modules.dissemination.application.dtos.dissemination_measurement import DisseminationMeasurement
from src.modules.dissemination.application.dtos.fluorescence_detection import FluorescenceDetection
from src.modules.dissemination.application.interfaces.dissemination_quantifier import IDisseminationQuantifier
from src.modules.dissemination.domain.entities.fluorescence_detection_settings import FluorescenceDetectionSettings
from src.shared.contracts.anatomical_segmentation import AnatomicalSegmentation
from src.shared.contracts.quality_warning import QualityWarning

EIGHT = np.ones((3, 3), dtype=bool)


def _count(mask: np.ndarray) -> int:
    return int(ndimage.label(mask, structure=EIGHT)[1]) if mask.any() else 0


class ScipyDisseminationQuantifier(IDisseminationQuantifier):
    """Fluorescence outside the whole-body mask is excluded (and reported as a count)."""

    def quantify(self, fluorescence: Any, detection: FluorescenceDetection, anatomy: AnatomicalSegmentation,
                 settings: FluorescenceDetectionSettings, brightfield_path: str = "",
                 fluorescence_path: str = "") -> DisseminationAnalysis:
        whole = np.asarray(anatomy.whole_body_mask, dtype=bool)
        yolk = np.asarray(anatomy.yolk_mask, dtype=bool)
        body_ex = np.asarray(anatomy.body_excluding_yolk_mask, dtype=bool)
        detected = np.asarray(detection.mask, dtype=bool)

        in_body = detected & whole
        yolk_f = in_body & yolk
        diss_f = in_body & body_ex
        total, n_yolk, n_diss = int(in_body.sum()), int(yolk_f.sum()), int(diss_f.sum())
        outside = int((detected & ~whole).sum())

        if yolk.any():
            distance = ndimage.distance_transform_edt(~yolk)
        else:
            distance = np.full(yolk.shape, np.nan)
        d = distance[diss_f] if (n_diss and yolk.any()) else np.zeros(0)

        m = DisseminationMeasurement(
            total_fluorescent_area_px=total, yolk_fluorescent_area_px=n_yolk, disseminated_fluorescent_area_px=n_diss,
            dissemination_percent=(100.0 * n_diss / total) if total else None,
            distance_to_yolk_mean_px=float(d.mean()) if d.size else None,
            distance_to_yolk_median_px=float(np.median(d)) if d.size else None,
            distance_to_yolk_max_px=float(d.max()) if d.size else None,
            cluster_count=_count(in_body), yolk_cluster_count=_count(yolk_f), disseminated_cluster_count=_count(diss_f),
            excluded_outside_body_px=outside, whole_body_area_px=int(whole.sum()), yolk_area_px=int(yolk.sum()),
            threshold=detection.threshold, background_level=detection.background_level,
            pixel_size_um=settings.pixel_size_um)

        warnings: List[QualityWarning] = list(anatomy.warnings)
        if total == 0:
            warnings.append(QualityWarning("NO_FLUORESCENCE_IN_BODY", "info",
                                           "no fluorescence detected inside the larva with these settings", 0.0))
        if outside and outside > total:
            warnings.append(QualityWarning("FLUORESCENCE_MOSTLY_OUTSIDE_BODY", "warning",
                                           f"{outside} detected px lie outside the larva vs {total} inside: check "
                                           "alignment of the two images and the background settings", float(outside)))
        if not yolk.any():
            warnings.append(QualityWarning("NO_YOLK_FOR_DISTANCES", "warning",
                                           "no yolk-sac mask: distances to the yolk sac are undefined", None))
        if detection.saturated_fraction > 0.01:
            warnings.append(QualityWarning("SATURATED_FLUORESCENCE", "warning",
                                           f"{detection.saturated_fraction:.1%} of detected pixels are saturated",
                                           detection.saturated_fraction))
        return DisseminationAnalysis(
            brightfield_path=brightfield_path, fluorescence_path=fluorescence_path, fluorescence=fluorescence,
            anatomy=anatomy, detection=detection, fluorescence_in_body=in_body, yolk_fluorescence=yolk_f,
            disseminated_fluorescence=diss_f, distance_to_yolk=distance, measurement=m, warnings=tuple(warnings))
