"""Tests for the web UI exporters (`UiLayerExporter`, `CompositeExporter`)."""

from __future__ import annotations

import json
from pathlib import Path

import cv2

from src.modules.angiogenesis.application.dtos import (
    AnalysisConfigDTO,
    AnalyzeAngiogenesisRequest,
    ImageSourceDTO,
)
from src.modules.angiogenesis.application.use_cases.analyze_angiogenesis import (
    AnalyzeAngiogenesisUseCase,
)
from src.modules.angiogenesis.infrastructure.exporters.composite_exporter import (
    CompositeExporter,
)
from src.modules.angiogenesis.infrastructure.exporters.ui_layer_exporter import (
    UiLayerExporter,
)
from tests.angiogenesis.test_analyze_angiogenesis_use_case import (
    FakeAnatomySegmenter,
    FakeImageLoader,
    FakeResultExporter,
    FakeTumorSegmenter,
    FakeVesselMetricEngine,
    FakeVesselSegmenter,
)


def _use_case(exporter) -> AnalyzeAngiogenesisUseCase:
    return AnalyzeAngiogenesisUseCase(
        image_loader=FakeImageLoader(),
        anatomy_segmenter=FakeAnatomySegmenter(),
        vessel_segmenter=FakeVesselSegmenter(),
        tumor_segmenter=FakeTumorSegmenter(empty=False),
        vessel_metric_engine=FakeVesselMetricEngine(),
        result_exporter=exporter,
    )


def _request(output_dir: Path | None) -> AnalyzeAngiogenesisRequest:
    return AnalyzeAngiogenesisRequest(
        fish_id="ui fish/01",
        image_source=ImageSourceDTO(stack_path="in_memory_only.tif"),
        config=AnalysisConfigDTO(contact_margin_px=0),
        output_dir=output_dir,
    )


def test_ui_layer_exporter_writes_mask_pngs_and_points(tmp_path: Path) -> None:
    """Every mask becomes a same-size 0/255 PNG, and key points go to points.json."""
    spy = FakeResultExporter()
    response = _use_case(CompositeExporter([spy, UiLayerExporter()])).execute(_request(tmp_path))
    layers = response.artifacts.layer_paths
    topology = spy.exported_bundles[0].topology

    expected = {"body", "yolk", "roi", "vessels_whole", "vessels_roi", "skeleton",
                "tumor_whole", "tumor_roi", "points"}
    assert expected <= set(layers)
    # Fish IDs with spaces or slashes are made safe for folder names.
    assert layers["body"].parent.name == "ui_fish_01_layers"

    for name in expected - {"points"}:
        img = cv2.imread(str(layers[name]), cv2.IMREAD_GRAYSCALE)
        assert img is not None and img.shape == response.image_shape
        assert set(map(int, set(img.flatten()))) <= {0, 255}

    roi = cv2.imread(str(layers["vessels_roi"]), cv2.IMREAD_GRAYSCALE)
    assert int((roi > 0).sum()) == response.vessel_roi_area_px

    points = json.loads(layers["points"].read_text(encoding="utf-8"))
    assert set(points) == {"branch_points", "sprout_tips", "tumor_directed_tips"}
    assert len(points["sprout_tips"]) == len(topology.sprout_endpoint_coords)
    assert len(points["branch_points"]) == len(topology.branch_point_coords)


def test_ui_layer_exporter_without_output_dir_touches_no_disk(tmp_path: Path) -> None:
    response = _use_case(UiLayerExporter()).execute(_request(None))
    assert response.artifacts.layer_paths == {}
    assert list(tmp_path.iterdir()) == []


def test_composite_exporter_calls_all_and_merges_paths(tmp_path: Path) -> None:
    fake = FakeResultExporter()
    response = _use_case(CompositeExporter([fake, UiLayerExporter()])).execute(
        _request(tmp_path)
    )
    assert len(fake.exported_bundles) == 1
    assert "skeleton" in response.artifacts.layer_paths
    assert response.artifacts.csv_path is None
