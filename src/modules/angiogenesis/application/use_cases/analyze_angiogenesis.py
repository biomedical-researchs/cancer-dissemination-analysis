"""Main orchestration use case: `AnalyzeAngiogenesisUseCase`.

Why this file exists:
    This class runs the 7 steps of an angiogenesis analysis in a fixed order.
    It does not know how images are read, which neural network finds the fish,
    or which library measures vessel skeletons. Every outside tool comes in
    through an abstract interface, so we can test the whole flow in memory.

Two entry points:
    - `execute(request)`: standalone run. Loads the image, runs Model 1, then
      calls `execute_prepared(...)`.
    - `execute_prepared(request, specimen)`: runs steps 2b to 7 on a specimen
      that is already loaded and segmented. A unified specimen pipeline uses
      this so Model 1 runs only once per fish.
"""

from __future__ import annotations

from src.modules.angiogenesis.application.dtos import (
    AnalysisExportBundleDTO,
    AnalyzeAngiogenesisRequest,
    AnalyzeAngiogenesisResponse,
    AngiogenesisMetricsDTO,
)
from src.modules.angiogenesis.application.interfaces.result_exporter import (
    ResultExporterInterface,
)
from src.modules.angiogenesis.application.interfaces.vessel_metric_engine import (
    VesselMetricEngineInterface,
)
from src.modules.angiogenesis.application.interfaces.vessel_segmenter import (
    VesselSegmenterInterface,
)
from src.modules.angiogenesis.domain.models import (
    AngiogenesisMetrics,
    VesselMask,
)
from src.modules.angiogenesis.domain.roi_expander import YolkRoiExpander
from src.modules.angiogenesis.domain.tumor_contact import TumorVesselContactCalculator
from src.shared.domain.models import PreparedSpecimen, TumorMask
from src.shared.interfaces.anatomy_segmenter import AnatomySegmenterInterface
from src.shared.interfaces.image_loader import ImageLoaderInterface
from src.shared.interfaces.tumor_segmenter import TumorSegmenterInterface


class AnalyzeAngiogenesisUseCase:
    """Run end-to-end zebrafish angiogenesis analysis in 7 clear steps."""

    def __init__(
        self,
        image_loader: ImageLoaderInterface,
        anatomy_segmenter: AnatomySegmenterInterface,
        vessel_segmenter: VesselSegmenterInterface,
        tumor_segmenter: TumorSegmenterInterface,
        vessel_metric_engine: VesselMetricEngineInterface,
        result_exporter: ResultExporterInterface,
        roi_expander: YolkRoiExpander | None = None,
        contact_calculator: TumorVesselContactCalculator | None = None,
    ) -> None:
        self._image_loader = image_loader
        self._anatomy_segmenter = anatomy_segmenter
        self._vessel_segmenter = vessel_segmenter
        self._tumor_segmenter = tumor_segmenter
        self._vessel_metric_engine = vessel_metric_engine
        self._result_exporter = result_exporter
        self._roi_expander = roi_expander or YolkRoiExpander()
        self._contact_calculator = contact_calculator or TumorVesselContactCalculator()

    def execute(
        self,
        request: AnalyzeAngiogenesisRequest,
    ) -> AnalyzeAngiogenesisResponse:
        """Load one fish, run Model 1 on it, then run the angiogenesis steps."""
        # Step 1: Load aligned 2D channels.
        fish_image = self._image_loader.load(
            request.image_source, pixel_size_um=request.config.pixel_size_um
        )
        # Step 2: Segment body and yolk sac from brightfield (Model 1).
        anatomy = self._anatomy_segmenter.segment(fish_image.brightfield)
        return self.execute_prepared(
            request, PreparedSpecimen(fish_image=fish_image, anatomy=anatomy)
        )

    def execute_prepared(
        self,
        request: AnalyzeAngiogenesisRequest,
        specimen: PreparedSpecimen,
    ) -> AnalyzeAngiogenesisResponse:
        """Run steps 2b to 7 on a fish that is already loaded and segmented.

        This method never calls the image loader or the anatomy segmenter.
        """
        fish_image = specimen.fish_image
        anatomy = specimen.anatomy
        if fish_image.vasculature is None:
            raise ValueError(
                f"Angiogenesis needs a vasculature channel, but specimen "
                f"'{request.fish_id}' has none."
            )

        warnings: list[str] = []
        cfg = request.config

        # Step 2b: Warn when Model 1 found no fish or no yolk.
        if anatomy.whole_fish_area_px == 0:
            warnings.append("Anatomy segmenter returned an empty whole-fish mask.")
        if anatomy.yolk_area_px == 0:
            warnings.append(
                "Anatomy segmenter found 0 yolk pixels; expanded ROI will be empty."
            )

        # Step 3: Expand the yolk mask into the angiogenesis AnalysisRoi.
        roi = self._roi_expander.expand(
            anatomy=anatomy,
            yolk_expansion_ratio=cfg.yolk_expansion_ratio,
            clip_roi_to_body=cfg.clip_roi_to_body,
        )

        # Step 4: Segment vessels inside whole_fish_mask, then clip to AnalysisRoi.
        raw_vessel_mask = self._vessel_segmenter.segment(
            vasculature=fish_image.vasculature,
            whole_fish_mask=anatomy.whole_fish_mask,
        )
        vessels = VesselMask.from_whole_fish_mask(
            whole_fish_vessels=raw_vessel_mask,
            whole_fish_mask=anatomy.whole_fish_mask,
            roi_mask=roi.mask,
        )

        # Step 5: If a tumor channel is present, segment tumor inside
        # whole_fish_mask and clip to AnalysisRoi. Skip for healthy control fish.
        tumor_mask: TumorMask | None = None
        if fish_image.tumor is not None:
            raw_tumor_mask = self._tumor_segmenter.segment(
                tumor=fish_image.tumor,
                whole_fish_mask=anatomy.whole_fish_mask,
            )
            tumor_mask = TumorMask.from_whole_fish_mask(
                whole_fish_tumor=raw_tumor_mask,
                whole_fish_mask=anatomy.whole_fish_mask,
                roi_mask=roi.mask,
            )

        # Step 6: Metrics 1-3 come from VesselMetricEngineInterface.
        # Metric 4 comes from the pure domain TumorVesselContactCalculator.
        topology = self._vessel_metric_engine.compute_metrics(
            vessel_roi_mask=vessels.roi_vessel_mask,
            roi_mask=roi.mask,
            tumor_mask=tumor_mask,
            config=cfg,
        )

        tumor_contact = self._contact_calculator.calculate(
            vessel_roi_mask=vessels.roi_vessel_mask,
            tumor_roi_mask=tumor_mask.roi_tumor_mask if tumor_mask is not None else None,
            contact_margin_px=cfg.contact_margin_px,
            roi_mask=roi.mask,
        )
        if tumor_contact.warning:
            warnings.append(tumor_contact.warning)

        # Check all 4 metrics together through the domain value object first.
        domain_metrics = AngiogenesisMetrics(
            vessel_density=topology.vessel_density,
            total_vessel_length_px=topology.total_vessel_length_px,
            total_vessel_length_um=topology.total_vessel_length_um,
            branch_point_count=topology.branch_point_count,
            sprout_endpoint_count=topology.sprout_endpoint_count,
            tumor_directed_sprout_count=topology.tumor_directed_sprout_count,
            tumor_vessel_contact_ratio=tumor_contact.contact_ratio,
        )
        metrics_dto = AngiogenesisMetricsDTO(
            vessel_density=domain_metrics.vessel_density,
            total_vessel_length_px=domain_metrics.total_vessel_length_px,
            total_vessel_length_um=domain_metrics.total_vessel_length_um,
            branch_point_count=domain_metrics.branch_point_count,
            sprout_endpoint_count=domain_metrics.sprout_endpoint_count,
            tumor_directed_sprout_count=domain_metrics.tumor_directed_sprout_count,
            tumor_vessel_contact_ratio=domain_metrics.tumor_vessel_contact_ratio,
        )

        # Step 7: Export CSV / overlay files and return the response DTO.
        warning_tuple = tuple(warnings)
        export_bundle = AnalysisExportBundleDTO(
            request=request,
            fish_image=fish_image,
            anatomy=anatomy,
            roi=roi,
            vessels=vessels,
            tumor=tumor_mask,
            topology=topology,
            tumor_contact=tumor_contact,
            metrics=metrics_dto,
            warnings=warning_tuple,
        )
        artifacts = self._result_exporter.export(export_bundle)

        return AnalyzeAngiogenesisResponse(
            fish_id=request.fish_id,
            has_tumor_channel=fish_image.has_tumor,
            image_shape=fish_image.shape,
            whole_fish_area_px=anatomy.whole_fish_area_px,
            body_area_px=anatomy.body_area_px,
            yolk_area_px=anatomy.yolk_area_px,
            roi_area_px=roi.area_px,
            equivalent_yolk_radius_px=roi.equivalent_yolk_radius_px,
            roi_dilation_radius_px=roi.dilation_radius_px,
            vessel_roi_area_px=vessels.roi_area_px,
            tumor_roi_area_px=tumor_mask.roi_area_px if tumor_mask is not None else None,
            metrics=metrics_dto,
            warnings=warning_tuple,
            artifacts=artifacts,
        )
