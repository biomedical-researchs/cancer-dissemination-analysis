"""In-memory tests for `AnalyzeDisseminationUseCase` with fake adapters."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest

from src.modules.dissemination.application.dtos import (
    AnalyzeDisseminationRequest,
    DisseminationConfigDTO,
    DisseminationExportBundleDTO,
    ExportArtifactsDTO,
    ImageSourceDTO,
)
from src.modules.dissemination.application.interfaces.result_exporter import (
    DisseminationResultExporterInterface,
)
from src.modules.dissemination.application.use_cases.analyze_dissemination import (
    AnalyzeDisseminationUseCase,
)
from src.modules.dissemination.infrastructure.exporters.csv_overlay_exporter import (
    CsvOverlayExporter,
)
from src.shared.domain.models import AnatomyMask, MultichannelFishImage, PreparedSpecimen
from src.shared.interfaces.anatomy_segmenter import AnatomySegmenterInterface
from src.shared.interfaces.image_loader import ImageLoaderInterface
from src.shared.interfaces.tumor_segmenter import TumorSegmenterInterface

H, W = 80, 300


def _image(with_vessels: bool = False) -> MultichannelFishImage:
    tumor = np.zeros((H, W), np.uint8)
    tumor[35:45, 45:55] = 200                  # primary tumor inside the yolk
    for i in range(12):
        tumor[20:22, 120 + i * 14:122 + i * 14] = 180   # 12 disseminated cells
    return MultichannelFishImage(
        brightfield=np.full((H, W), 128, np.uint8),
        vasculature=np.zeros((H, W), np.uint8) if with_vessels else None,
        tumor=tumor,
    )


class FakeLoader(ImageLoaderInterface):
    def __init__(self, with_vessels: bool = False) -> None:
        self.calls = 0
        self.with_vessels = with_vessels

    def load(self, source, pixel_size_um=None):
        self.calls += 1
        return _image(self.with_vessels)


class FakeAnatomy(AnatomySegmenterInterface):
    def __init__(self) -> None:
        self.calls = 0

    def segment(self, brightfield):
        self.calls += 1
        body = np.zeros((H, W), bool); body[10:70, 5:295] = True
        yolk = np.zeros((H, W), bool); yolk[30:50, 40:60] = True
        return AnatomyMask(body_mask=body & ~yolk, yolk_mask=yolk)


class ThresholdSegmenter(TumorSegmenterInterface):
    def segment(self, tumor, whole_fish_mask):
        return (np.asarray(tumor) > 100) & whole_fish_mask


class SpyExporter(DisseminationResultExporterInterface):
    def __init__(self) -> None:
        self.bundles: list[DisseminationExportBundleDTO] = []

    def export(self, bundle):
        self.bundles.append(bundle)
        return ExportArtifactsDTO()


def _request(output_dir=None, **cfg) -> AnalyzeDisseminationRequest:
    return AnalyzeDisseminationRequest(
        fish_id="fake_fish",
        image_source=ImageSourceDTO(stack_path="memory.tif", vasculature_channel=None),
        config=DisseminationConfigDTO(**cfg),
        output_dir=output_dir,
    )


def _use_case(exporter=None, loader=None, anatomy=None):
    return AnalyzeDisseminationUseCase(
        image_loader=loader or FakeLoader(),
        anatomy_segmenter=anatomy or FakeAnatomy(),
        tumor_segmenter=ThresholdSegmenter(),
        result_exporter=exporter or SpyExporter(),
    )


def test_execute_runs_all_steps_in_memory():
    spy = SpyExporter()
    resp = _use_case(spy).execute(_request())
    m = resp.metrics
    assert m.disseminated_cell_count == 12
    assert m.dissemination_status == "disseminated"
    assert m.primary_tumor_area_px == 100
    assert m.disseminated_area_px == 12 * 4
    assert m.disseminated_to_primary_ratio == pytest.approx(0.48)
    assert resp.injection_center_rc == pytest.approx((39.5, 49.5))
    assert resp.crosstalk_coefficient == 0.0      # no vessel channel
    assert len(spy.bundles) == 1 and resp.artifacts.csv_path is None


def test_execute_prepared_never_calls_loader_or_model1():
    loader, anatomy = FakeLoader(), FakeAnatomy()
    uc = _use_case(loader=loader, anatomy=anatomy)
    specimen = PreparedSpecimen(fish_image=_image(), anatomy=FakeAnatomy().segment(None))
    resp = uc.execute_prepared(_request(), specimen)
    assert loader.calls == 0 and anatomy.calls == 0
    assert resp.metrics.disseminated_cell_count == 12


def test_threshold_and_min_focus_come_from_the_config():
    resp = _use_case().execute(_request(dissemination_cell_threshold=13, min_focus_px=5))
    assert resp.metrics.disseminated_cell_count == 0      # 4 px cells < 5 px
    assert resp.metrics.dissemination_status == "not_disseminated"


def test_missing_tumor_channel_raises():
    img = MultichannelFishImage(brightfield=np.zeros((H, W)), vasculature=np.zeros((H, W)))
    specimen = PreparedSpecimen(fish_image=img, anatomy=FakeAnatomy().segment(None))
    with pytest.raises(ValueError, match="tumor channel"):
        _use_case().execute_prepared(_request(), specimen)


def test_crosstalk_correction_runs_only_with_a_vessel_channel():
    resp = _use_case(loader=FakeLoader(with_vessels=True)).execute(_request())
    assert resp.crosstalk_coefficient == 0.0      # blank vessel channel -> nothing to remove
    assert resp.metrics.disseminated_cell_count == 12


def test_csv_overlay_exporter_writes_row_and_png(tmp_path: Path):
    resp = _use_case(CsvOverlayExporter()).execute(_request(output_dir=tmp_path))
    assert resp.artifacts.overlay_png_path.is_file()
    with resp.artifacts.csv_path.open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert rows[0]["fish_id"] == "fake_fish"
    assert rows[0]["disseminated_cell_count"] == "12"
    assert rows[0]["dissemination_status"] == "disseminated"
    # Re-running the same fish updates the row instead of adding one.
    _use_case(CsvOverlayExporter()).execute(_request(output_dir=tmp_path))
    with resp.artifacts.csv_path.open(encoding="utf-8") as fh:
        assert len(list(csv.DictReader(fh))) == 1


def test_missing_vessel_channel_adds_a_bleed_through_warning():
    """Without a vessel channel the correction cannot run; the result must say so."""
    resp = _use_case().execute(_request())
    assert any("No vessel channel" in w for w in resp.warnings)
    off = _use_case().execute(_request(correct_vessel_crosstalk=False))
    assert not any("No vessel channel" in w for w in off.warnings)
    with_vessels = _use_case(loader=FakeLoader(with_vessels=True)).execute(_request())
    assert not any("No vessel channel" in w for w in with_vessels.warnings)
