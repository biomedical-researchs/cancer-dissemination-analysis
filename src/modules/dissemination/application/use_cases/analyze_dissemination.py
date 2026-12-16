"""Main orchestration use case: `AnalyzeDisseminationUseCase`.

Steps:
    1. Load aligned channels (only in `execute`).
    2. Run Model 1 for body and yolk (only in `execute`).
    3. Build the primary zone: dilate(yolk, +15%) & whole fish.
    4. Remove vessel bleed-through (if a vessel channel exists), then segment
       red tumor pixels inside the whole fish.
    5. Split primary / disseminated and compute the four metrics.
    6. Export the CSV row and QA overlay, return the response.

Two entry points:
    - `execute(request)`: standalone run (steps 1-6).
    - `execute_prepared(request, specimen)`: steps 3-6 on a fish that is
      already loaded and segmented, so a unified pipeline runs Model 1 once.
"""

from __future__ import annotations

import dataclasses

import numpy as np

from src.modules.dissemination.application.dtos import (
    AnalyzeDisseminationRequest,
    AnalyzeDisseminationResponse,
    DisseminationExportBundleDTO,
    DisseminationMetricsDTO,
)
from src.modules.dissemination.application.interfaces.result_exporter import (
    DisseminationResultExporterInterface,
)
from src.modules.dissemination.domain.crosstalk import ChannelCrosstalkCorrector
from src.modules.dissemination.domain.dissemination_calculator import (
    DisseminationCalculator,
)
from src.modules.dissemination.domain.primary_zone_expander import PrimaryZoneExpander
from src.shared.domain.models import PreparedSpecimen
from src.shared.interfaces.anatomy_segmenter import AnatomySegmenterInterface
from src.shared.interfaces.image_loader import ImageLoaderInterface
from src.shared.interfaces.tumor_segmenter import TumorSegmenterInterface


class AnalyzeDisseminationUseCase:
    """Run end-to-end zebrafish dissemination analysis."""

    def __init__(
        self,
        image_loader: ImageLoaderInterface,
        anatomy_segmenter: AnatomySegmenterInterface,
        tumor_segmenter: TumorSegmenterInterface,
        result_exporter: DisseminationResultExporterInterface,
        zone_expander: PrimaryZoneExpander | None = None,
        calculator: DisseminationCalculator | None = None,
        crosstalk_corrector: ChannelCrosstalkCorrector | None = None,
    ) -> None:
        self._image_loader = image_loader
        self._anatomy_segmenter = anatomy_segmenter
        self._tumor_segmenter = tumor_segmenter
        self._result_exporter = result_exporter
        self._zone_expander = zone_expander or PrimaryZoneExpander()
        self._calculator = calculator or DisseminationCalculator()
        self._crosstalk = crosstalk_corrector or ChannelCrosstalkCorrector()

    def execute(self, request: AnalyzeDisseminationRequest) -> AnalyzeDisseminationResponse:
        """Load one fish, run Model 1, then run the dissemination steps."""
        fish_image = self._image_loader.load(
            request.image_source, pixel_size_um=request.config.pixel_size_um
        )
        anatomy = self._anatomy_segmenter.segment(fish_image.brightfield)
        return self.execute_prepared(
            request, PreparedSpecimen(fish_image=fish_image, anatomy=anatomy)
        )

    def execute_prepared(
        self,
        request: AnalyzeDisseminationRequest,
        specimen: PreparedSpecimen,
    ) -> AnalyzeDisseminationResponse:
        """Run steps 3-6. Never calls the image loader or the anatomy segmenter."""
        fish_image = specimen.fish_image
        anatomy = specimen.anatomy
        if fish_image.tumor is None:
            raise ValueError(
                f"Dissemination needs a tumor channel, but specimen '{request.fish_id}' has none."
            )
        cfg = request.config
        warnings: list[str] = []

        if anatomy.whole_fish_area_px == 0:
            warnings.append("Anatomy segmenter returned an empty whole-fish mask.")
        if anatomy.yolk_area_px == 0:
            warnings.append("Anatomy segmenter found 0 yolk pixels; the primary zone is empty.")

        # Step 3: primary zone.
        zone = self._zone_expander.expand(
            anatomy=anatomy,
            expansion_ratio=cfg.primary_zone_expansion_ratio,
            clip_to_body=cfg.clip_primary_zone_to_body,
        )

        # Step 4: remove vessel bleed-through, then find tumor pixels inside the fish.
        whole_fish = anatomy.whole_fish_mask
        tumor_channel = fish_image.tumor
        k = 0.0
        if cfg.correct_vessel_crosstalk and fish_image.vasculature is not None:
            k = self._crosstalk.estimate(tumor_channel, fish_image.vasculature, whole_fish)
            tumor_channel = self._crosstalk.correct(tumor_channel, fish_image.vasculature, k)
        elif cfg.correct_vessel_crosstalk:
            # Without the vessel channel the bleed-through cannot be removed. On stacks
            # where vessels leak into the tumor channel this inflates the foci count
            # (XePhIR MDA-MB231 2 dpi: 47 foci with the vessel channel, 621 without).
            warnings.append(
                "No vessel channel: vessel bleed-through could not be removed from the tumor "
                "channel. If the stack has a vessel channel, map it to get a correct foci count."
            )
        tumor_mask = np.asarray(
            self._tumor_segmenter.segment(tumor=tumor_channel, whole_fish_mask=whole_fish),
            dtype=bool,
        ) & whole_fish

        # Step 5: the four metrics.
        result = self._calculator.calculate(
            tumor_mask=tumor_mask,
            primary_zone=zone,
            min_focus_px=cfg.min_focus_px,
            cell_threshold=cfg.dissemination_cell_threshold,
            pixel_size_um=cfg.pixel_size_um,
        )
        warnings.extend(result.warnings)
        metrics_dto = DisseminationMetricsDTO(**dataclasses.asdict(result.metrics))

        # Step 6: export.
        warning_tuple = tuple(warnings)
        artifacts = self._result_exporter.export(
            DisseminationExportBundleDTO(
                request=request,
                fish_image=fish_image,
                anatomy=anatomy,
                primary_zone=zone,
                tumor_mask=tumor_mask,
                result=result,
                metrics=metrics_dto,
                crosstalk_coefficient=k,
                warnings=warning_tuple,
            )
        )

        return AnalyzeDisseminationResponse(
            fish_id=request.fish_id,
            image_shape=fish_image.shape,
            whole_fish_area_px=anatomy.whole_fish_area_px,
            yolk_area_px=anatomy.yolk_area_px,
            primary_zone_area_px=zone.area_px,
            primary_zone_dilation_radius_px=zone.dilation_radius_px,
            tumor_area_px=int(np.count_nonzero(tumor_mask)),
            injection_center_rc=result.injection_center_rc,
            metrics=metrics_dto,
            crosstalk_coefficient=k,
            warnings=warning_tuple,
            artifacts=artifacts,
        )
