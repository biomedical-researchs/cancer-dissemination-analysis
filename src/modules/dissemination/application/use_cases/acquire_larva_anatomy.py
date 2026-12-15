"""Use case: obtain and check the anatomical masks of one larva before any dissemination analysis."""

from __future__ import annotations

from src.modules.dissemination.domain.entities.dissemination_error import DisseminationError
from src.shared.contracts.anatomical_label import AnatomicalLabel
from src.shared.contracts.anatomical_segmentation import AnatomicalSegmentation
from src.shared.contracts.anatomical_segmentation_provider import IAnatomicalSegmentationProvider


class AcquireLarvaAnatomyUseCase:
    """Receives whole body, yolk sac and body excluding yolk through the shared port.

    The provider is injected by the composition root; this module never imports the
    segmentation module. Checks performed on what is received:
        * the three binary masks are exactly the regions of the 3-class label map
          (so whole body = body excluding yolk + yolk, and they do not overlap);
        * the result names the expected producing model;
        * images with a critical QC warning (e.g. no larva found) are refused by default.
    Fluorescence detection and dissemination metrics are not part of this phase.
    """

    def __init__(self, provider: IAnatomicalSegmentationProvider,
                 expected_model_name: str = "body_yolk_segmentation", refuse_critical: bool = True) -> None:
        self._provider = provider
        self._expected_model_name = expected_model_name
        self._refuse_critical = refuse_critical

    def execute(self, brightfield_path: str) -> AnatomicalSegmentation:
        seg = self._provider.segment_file(brightfield_path)
        if seg.provenance.model_name != self._expected_model_name:
            raise DisseminationError(f"anatomy produced by {seg.provenance.model_name!r}, "
                                     f"expected {self._expected_model_name!r}")
        label = seg.label_map
        expected = {
            "whole_body_mask": label > int(AnatomicalLabel.BACKGROUND),
            "yolk_mask": label == int(AnatomicalLabel.YOLK),
            "body_excluding_yolk_mask": label == int(AnatomicalLabel.BODY_EXCLUDING_YOLK),
        }
        for name, region in expected.items():
            if not bool((getattr(seg, name) == region).all()):
                raise DisseminationError(f"{brightfield_path}: {name} is not consistent with the label map")
        if self._refuse_critical and seg.has_critical_warning:
            codes = ", ".join(w.code for w in seg.warnings if w.severity == "critical")
            raise DisseminationError(f"{brightfield_path}: anatomy unusable ({codes})")
        return seg
