"""In-memory unit tests for `AnalyzeAngiogenesisUseCase`.

Why this test file matters:
    Clean Architecture guarantees that our core business orchestration can run
    100% in memory using tiny Fake implementations of the 6 interfaces — with
    zero disk reads, zero disk writes, and zero PyTorch / MONAI / OpenCV calls.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from src.modules.angiogenesis.application.dtos import (
    AnalysisConfigDTO,
    AnalysisExportBundleDTO,
    AnalyzeAngiogenesisRequest,
    ExportArtifactsDTO,
    ImageSourceDTO,
)
from src.modules.angiogenesis.application.interfaces.anatomy_segmenter import (
    AnatomySegmenterInterface,
)
from src.modules.angiogenesis.application.interfaces.image_loader import (
    ImageLoaderInterface,
)
from src.modules.angiogenesis.application.interfaces.result_exporter import (
    ResultExporterInterface,
)
from src.modules.angiogenesis.application.interfaces.tumor_segmenter import (
    TumorSegmenterInterface,
)
from src.modules.angiogenesis.application.interfaces.vessel_metric_engine import (
    VesselMetricEngineInterface,
)
from src.modules.angiogenesis.application.interfaces.vessel_segmenter import (
    VesselSegmenterInterface,
)
from src.modules.angiogenesis.application.use_cases.analyze_angiogenesis import (
    AnalyzeAngiogenesisUseCase,
)
from src.modules.angiogenesis.domain.models import (
    AnatomyMask,
    MultichannelFishImage,
    TumorMask,
    VesselTopologyResult,
)


class FakeImageLoader(ImageLoaderInterface):
    """Return synthetic 2D arrays purely from memory."""

    def load(
        self,
        source: ImageSourceDTO,
        pixel_size_um: float | None = None,
    ) -> MultichannelFishImage:
        bf = np.full((60, 80), 180, dtype=np.uint8)
        vasc = np.zeros((60, 80), dtype=np.uint8)
        tumor = np.zeros((60, 80), dtype=np.uint8) if source.expects_tumor else None
        return MultichannelFishImage(
            brightfield=bf,
            vasculature=vasc,
            tumor=tumor,
            pixel_size_um=pixel_size_um,
        )


class FakeAnatomySegmenter(AnatomySegmenterInterface):
    """Return a fixed rectangular fish body and central yolk sac."""

    def segment(self, brightfield: np.ndarray) -> AnatomyMask:
        h, w = brightfield.shape
        whole = np.zeros((h, w), dtype=bool)
        whole[10:50, 10:70] = True
        yolk = np.zeros((h, w), dtype=bool)
        yolk[22:38, 25:45] = True
        body = whole & (~yolk)
        return AnatomyMask(body_mask=body, yolk_mask=yolk)


class FakeVesselSegmenter(VesselSegmenterInterface):
    """Return synthetic vessels plus a fake scale bar outside the fish."""

    def segment(
        self,
        vasculature: np.ndarray,
        whole_fish_mask: np.ndarray,
    ) -> np.ndarray:
        _ = whole_fish_mask
        mask = np.zeros_like(vasculature, dtype=bool)
        # Real vessel inside the yolk / expanded ROI.
        mask[25:35, 30:35] = True
        # Noise / scale bar outside the fish (row 2..5) to verify Use Case clips it out.
        mask[2:5, 2:15] = True
        return mask


class FakeTumorSegmenter(TumorSegmenterInterface):
    """Return a synthetic tumor mass (or empty mask) and count calls."""

    def __init__(self, empty: bool = False) -> None:
        self.empty = empty
        self.call_count = 0

    def segment(
        self,
        tumor: np.ndarray,
        whole_fish_mask: np.ndarray,
    ) -> np.ndarray:
        _ = whole_fish_mask
        self.call_count += 1
        mask = np.zeros_like(tumor, dtype=bool)
        if not self.empty:
            # 10x5 = 50 px tumor overlapping the 10x5 vessel at [25:35, 30:35].
            mask[25:35, 30:35] = True
        return mask


class FakeVesselMetricEngine(VesselMetricEngineInterface):
    """Compute simple deterministic metrics in memory without external libraries."""

    def compute_metrics(
        self,
        vessel_roi_mask: np.ndarray,
        roi_mask: np.ndarray,
        tumor_mask: TumorMask | None,
        config: AnalysisConfigDTO,
    ) -> VesselTopologyResult:
        roi_px = int(np.count_nonzero(roi_mask))
        ves_px = int(np.count_nonzero(vessel_roi_mask))
        density = float(ves_px) / float(roi_px) if roi_px > 0 else 0.0
        length_px = 14.0
        length_um = (
            length_px * config.pixel_size_um
            if config.pixel_size_um is not None
            else None
        )
        directed = 2 if tumor_mask is not None else None
        empty_pts = np.empty((0, 2), dtype=np.float32)
        return VesselTopologyResult(
            vessel_density=density,
            total_vessel_length_px=length_px,
            total_vessel_length_um=length_um,
            branch_point_count=1,
            sprout_endpoint_count=3,
            tumor_directed_sprout_count=directed,
            skeleton_mask=vessel_roi_mask.copy(),
            branch_point_coords=empty_pts,
            sprout_endpoint_coords=empty_pts,
            tumor_directed_endpoint_coords=empty_pts,
        )


class FakeResultExporter(ResultExporterInterface):
    """Capture the exported bundle in memory with zero disk I/O."""

    def __init__(self) -> None:
        self.exported_bundles: list[AnalysisExportBundleDTO] = []

    def export(self, bundle: AnalysisExportBundleDTO) -> ExportArtifactsDTO:
        self.exported_bundles.append(bundle)
        return ExportArtifactsDTO(csv_path=None, overlay_png_path=None)


def test_use_case_with_tumor_channel_computes_all_four_metrics(
    tmp_path: Path,
) -> None:
    """With a tumor channel, all 4 metrics are populated and zero files hit disk."""
    tumor_seg = FakeTumorSegmenter(empty=False)
    exporter = FakeResultExporter()

    use_case = AnalyzeAngiogenesisUseCase(
        image_loader=FakeImageLoader(),
        anatomy_segmenter=FakeAnatomySegmenter(),
        vessel_segmenter=FakeVesselSegmenter(),
        tumor_segmenter=tumor_seg,
        vessel_metric_engine=FakeVesselMetricEngine(),
        result_exporter=exporter,
    )

    request = AnalyzeAngiogenesisRequest(
        fish_id="fake_tumor_fish",
        image_source=ImageSourceDTO(
            stack_path="in_memory_only.tif",
            brightfield_channel=0,
            vasculature_channel=1,
            tumor_channel=2,
        ),
        config=AnalysisConfigDTO(pixel_size_um=1.5, contact_margin_px=0),
        output_dir=tmp_path,
    )

    response = use_case.execute(request)

    assert tumor_seg.call_count == 1
    assert response.has_tumor_channel is True
    assert response.vessel_roi_area_px == 50
    assert response.tumor_roi_area_px == 50
    assert response.metrics.vessel_density > 0.0
    assert response.metrics.total_vessel_length_px == 14.0
    assert response.metrics.total_vessel_length_um == 21.0
    assert response.metrics.branch_point_count == 1
    assert response.metrics.sprout_endpoint_count == 3
    assert response.metrics.tumor_directed_sprout_count == 2
    assert response.metrics.tumor_vessel_contact_ratio == 1.0
    assert response.warnings == ()

    # Verify outside-fish scale bar pixels were stripped out of whole_fish_vessel_mask.
    saved_bundle = exporter.exported_bundles[0]
    assert not np.any(saved_bundle.vessels.whole_fish_vessel_mask[2:5, 2:15])

    # Confirm zero files were written to tmp_path.
    assert list(tmp_path.iterdir()) == []


def test_use_case_healthy_control_mode_skips_tumor_and_sets_none(
    tmp_path: Path,
) -> None:
    """Without a tumor channel, tumor segmentation is skipped and tumor metrics are None."""
    tumor_seg = FakeTumorSegmenter(empty=False)
    exporter = FakeResultExporter()

    use_case = AnalyzeAngiogenesisUseCase(
        image_loader=FakeImageLoader(),
        anatomy_segmenter=FakeAnatomySegmenter(),
        vessel_segmenter=FakeVesselSegmenter(),
        tumor_segmenter=tumor_seg,
        vessel_metric_engine=FakeVesselMetricEngine(),
        result_exporter=exporter,
    )

    request = AnalyzeAngiogenesisRequest(
        fish_id="fake_healthy_fish",
        image_source=ImageSourceDTO(
            stack_path="in_memory_healthy.tif",
            brightfield_channel=0,
            vasculature_channel=1,
            tumor_channel=None,
        ),
        output_dir=tmp_path,
    )

    response = use_case.execute(request)

    assert tumor_seg.call_count == 0
    assert response.has_tumor_channel is False
    assert response.tumor_roi_area_px is None
    assert response.metrics.vessel_density > 0.0
    assert response.metrics.total_vessel_length_px == 14.0
    assert response.metrics.branch_point_count == 1
    assert response.metrics.sprout_endpoint_count == 3
    assert response.metrics.tumor_directed_sprout_count is None
    assert response.metrics.tumor_vessel_contact_ratio is None
    assert response.warnings == ()
    assert list(tmp_path.iterdir()) == []


def test_use_case_warns_when_tumor_channel_has_zero_roi_pixels() -> None:
    """If tumor channel is present but empty inside ROI, contact ratio is None with a warning."""
    use_case = AnalyzeAngiogenesisUseCase(
        image_loader=FakeImageLoader(),
        anatomy_segmenter=FakeAnatomySegmenter(),
        vessel_segmenter=FakeVesselSegmenter(),
        tumor_segmenter=FakeTumorSegmenter(empty=True),
        vessel_metric_engine=FakeVesselMetricEngine(),
        result_exporter=FakeResultExporter(),
    )

    request = AnalyzeAngiogenesisRequest(
        fish_id="empty_tumor_fish",
        image_source=ImageSourceDTO(
            stack_path="in_memory_empty_tumor.tif",
            tumor_channel=2,
        ),
    )

    response = use_case.execute(request)

    assert response.has_tumor_channel is True
    assert response.tumor_roi_area_px == 0
    assert response.metrics.tumor_vessel_contact_ratio is None
    assert len(response.warnings) == 1
    assert "0 pixels" in response.warnings[0]
