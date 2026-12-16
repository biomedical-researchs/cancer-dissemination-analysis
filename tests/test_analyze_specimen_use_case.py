"""`AnalyzeSpecimenUseCase`: load once, Model 1 once, modules chosen by mode and channels."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest

from src.application.dtos import AnalyzeSpecimenRequest
from src.application.use_cases.analyze_specimen import AnalyzeSpecimenUseCase
from src.infrastructure.specimen_summary_csv_exporter import SpecimenSummaryCsvExporter
from src.modules.angiogenesis.application.use_cases.analyze_angiogenesis import (
    AnalyzeAngiogenesisUseCase,
)
from src.modules.dissemination.application.use_cases.analyze_dissemination import (
    AnalyzeDisseminationUseCase,
)
from src.shared.domain.models import AnatomyMask, MultichannelFishImage
from src.shared.dtos import ImageSourceDTO
from src.shared.interfaces.anatomy_segmenter import AnatomySegmenterInterface
from src.shared.interfaces.image_loader import ImageLoaderInterface
from tests.angiogenesis.test_analyze_angiogenesis_use_case import (
    FakeResultExporter,
    FakeTumorSegmenter,
    FakeVesselMetricEngine,
    FakeVesselSegmenter,
)
from tests.dissemination.test_analyze_dissemination_use_case import SpyExporter, ThresholdSegmenter

H, W = 60, 80


class CountingLoader(ImageLoaderInterface):
    def __init__(self) -> None:
        self.calls = 0

    def load(self, source, pixel_size_um=None):
        self.calls += 1
        tumor = None
        if source.tumor_channel is not None:
            tumor = np.zeros((H, W), np.uint8); tumor[25:35, 30:40] = 200; tumor[10:12, 70:72] = 200
        vessels = None if source.vasculature_channel is None else np.zeros((H, W), np.uint8)
        return MultichannelFishImage(brightfield=np.zeros((H, W), np.uint8), vasculature=vessels,
                                     tumor=tumor, pixel_size_um=pixel_size_um)


class CountingModel1(AnatomySegmenterInterface):
    def __init__(self) -> None:
        self.calls = 0

    def segment(self, brightfield):
        self.calls += 1
        body = np.zeros((H, W), bool); body[5:55, 5:75] = True
        yolk = np.zeros((H, W), bool); yolk[20:40, 25:45] = True
        return AnatomyMask(body_mask=body & ~yolk, yolk_mask=yolk)


class NeverCalled(ImageLoaderInterface, AnatomySegmenterInterface):
    """Module-level loader/Model 1: the orchestrator must never use them."""

    def load(self, source, pixel_size_um=None):
        raise AssertionError("module loader must not be called")

    def segment(self, brightfield):
        raise AssertionError("module Model 1 must not be called")


def _build(summary=None):
    loader, model1 = CountingLoader(), CountingModel1()
    never = NeverCalled()
    angio_exporter, dissem_exporter = FakeResultExporter(), SpyExporter()
    angio = AnalyzeAngiogenesisUseCase(
        image_loader=never, anatomy_segmenter=never, vessel_segmenter=FakeVesselSegmenter(),
        tumor_segmenter=FakeTumorSegmenter(), vessel_metric_engine=FakeVesselMetricEngine(),
        result_exporter=angio_exporter,
    )
    dissem = AnalyzeDisseminationUseCase(
        image_loader=never, anatomy_segmenter=never, tumor_segmenter=ThresholdSegmenter(),
        result_exporter=dissem_exporter,
    )
    uc = AnalyzeSpecimenUseCase(loader, model1, angio, dissem, summary)
    return uc, loader, model1, angio_exporter, dissem_exporter


def _req(mode="both", vessel=1, tumor=2, output_dir=None):
    return AnalyzeSpecimenRequest(
        fish_id="fish", mode=mode, output_dir=output_dir,
        image_source=ImageSourceDTO(stack_path="m.tif", vasculature_channel=vessel, tumor_channel=tumor),
    )


def test_both_modules_share_one_load_and_one_model1_call():
    uc, loader, model1, ae, de = _build()
    resp = uc.execute(_req())
    assert loader.calls == 1 and model1.calls == 1
    assert resp.modules_run == ("angiogenesis", "dissemination")
    assert len(ae.exported_bundles) == 1 and len(de.bundles) == 1
    # Both modules saw the very same anatomy object.
    assert ae.exported_bundles[0].anatomy is de.bundles[0].anatomy


def test_healthy_control_runs_only_angiogenesis():
    uc, *_ = _build()
    resp = uc.execute(_req(tumor=None))
    assert resp.modules_run == ("angiogenesis",)
    assert resp.dissemination is None
    assert any("healthy control" in n for n in resp.notes)


def test_no_vessel_channel_runs_only_dissemination():
    uc, *_ = _build()
    resp = uc.execute(_req(vessel=None))
    assert resp.modules_run == ("dissemination",)
    assert resp.angiogenesis is None


@pytest.mark.parametrize("mode, kwargs", [("angiogenesis", {"vessel": None}), ("dissemination", {"tumor": None})])
def test_explicit_mode_without_its_channel_is_an_error(mode, kwargs):
    uc, *_ = _build()
    with pytest.raises(ValueError):
        uc.execute(_req(mode=mode, **kwargs))


def test_single_mode_runs_one_module():
    uc, *_ = _build()
    assert uc.execute(_req(mode="dissemination")).modules_run == ("dissemination",)
    assert uc.execute(_req(mode="angiogenesis")).modules_run == ("angiogenesis",)


def test_summary_csv_has_one_row_per_fish(tmp_path: Path):
    uc, *_ = _build(SpecimenSummaryCsvExporter())
    resp = uc.execute(_req(output_dir=tmp_path))
    uc.execute(_req(output_dir=tmp_path))                     # same fish again -> row updated
    with resp.summary_csv_path.open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 1
    assert rows[0]["modules_run"] == "angiogenesis+dissemination"
    assert rows[0]["vessel_density"] != "" and rows[0]["disseminated_cell_count"] != ""


def test_invalid_mode_is_rejected():
    with pytest.raises(ValueError):
        _req(mode="everything")
