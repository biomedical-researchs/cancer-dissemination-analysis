"""
Domain katmanı birim testleri.

Domain dış kütüphanelere bağımlı olmadığı için bu testler numpy, OpenCV veya
model olmadan çalışır. Çalıştırmak için proje kök dizininde: pytest
"""

import pytest

from src.domain.entities import (
    AnalysisResult,
    Cell,
    MeasurementSettings,
    ObjectClass,
    ensure_same_dimensions,
)
from src.domain.exceptions import (
    CellVisionBaseError,
    DimensionMismatchError,
    DomainRuleViolationError,
    InvalidImageError,
    NoCellDetectedError,
)

WIDTH, HEIGHT = 100, 80


def make_cell(
    id=1,
    object_class=ObjectClass.CELL,
    confidence=0.9,
    bounding_box=(10, 10, 20, 20),
    pixel_area=100.0,
):
    return Cell(
        id=id,
        object_class=object_class,
        confidence=confidence,
        bounding_box=bounding_box,
        pixel_area=pixel_area,
    )


@pytest.fixture
def settings():
    return MeasurementSettings(pixel_to_um_ratio=2.0, confidence_threshold=0.70)


@pytest.fixture
def result():
    return AnalysisResult(image_width=WIDTH, image_height=HEIGHT)


# --------------------------------------------------------------------------
# Hata hiyerarşisi
# --------------------------------------------------------------------------

@pytest.mark.parametrize(
    "error",
    [InvalidImageError, NoCellDetectedError, DimensionMismatchError, DomainRuleViolationError],
)
def test_all_errors_inherit_from_base(error):
    assert issubclass(error, CellVisionBaseError)


# --------------------------------------------------------------------------
# ObjectClass
# --------------------------------------------------------------------------

def test_object_class_values_match_yolo_indices():
    assert ObjectClass(0) is ObjectClass.EMBRYO
    assert ObjectClass(1) is ObjectClass.CELL


def test_object_class_label_is_lowercase_name():
    assert ObjectClass.EMBRYO.label == "embryo"
    assert ObjectClass.CELL.label == "cell"


# --------------------------------------------------------------------------
# MeasurementSettings (Kural 1, Kural 2)
# --------------------------------------------------------------------------

def test_default_confidence_threshold_is_070():
    assert MeasurementSettings(pixel_to_um_ratio=1.0).confidence_threshold == 0.70


@pytest.mark.parametrize("ratio", [0, -0.5])
def test_settings_rejects_non_positive_ratio(ratio):
    with pytest.raises(DomainRuleViolationError):
        MeasurementSettings(pixel_to_um_ratio=ratio)


@pytest.mark.parametrize("threshold", [0.0, -0.1, 1.01])
def test_settings_rejects_threshold_out_of_range(threshold):
    with pytest.raises(DomainRuleViolationError):
        MeasurementSettings(pixel_to_um_ratio=1.0, confidence_threshold=threshold)


def test_settings_is_immutable(settings):
    with pytest.raises(AttributeError):
        settings.pixel_to_um_ratio = 5.0


@pytest.mark.parametrize(
    "confidence, accepted",
    [(0.69, False), (0.70, True), (0.95, True)],
)
def test_settings_accepts_at_or_above_threshold(settings, confidence, accepted):
    assert settings.accepts(confidence) is accepted


# --------------------------------------------------------------------------
# Cell
# --------------------------------------------------------------------------

@pytest.mark.parametrize("area", [0, -10])
def test_cell_rejects_non_positive_area(area):
    with pytest.raises(DomainRuleViolationError):
        make_cell(pixel_area=area)


@pytest.mark.parametrize("confidence", [-0.1, 1.1])
def test_cell_rejects_confidence_out_of_range(confidence):
    with pytest.raises(DomainRuleViolationError):
        make_cell(confidence=confidence)


def test_cell_rejects_inverted_bounding_box():
    with pytest.raises(DomainRuleViolationError):
        make_cell(bounding_box=(20, 10, 10, 20))


def test_physical_area_uses_square_of_ratio(settings):
    # 100 px² * (2 µm/px)² = 400 µm²
    assert make_cell(pixel_area=100).get_physical_area(settings) == pytest.approx(400.0)


# --------------------------------------------------------------------------
# Kural 4 (Edge Clipping)
# --------------------------------------------------------------------------

@pytest.mark.parametrize(
    "bbox",
    [
        (0, 10, 20, 20),                    # sol kenar
        (10, 0, 20, 20),                    # üst kenar
        (10, 10, WIDTH - 1, 20),            # sağ kenar
        (10, 10, 20, HEIGHT - 1),           # alt kenar
        (0, 0, WIDTH - 1, HEIGHT - 1),      # tüm görseli kaplıyor
    ],
)
def test_cell_touching_edge(bbox):
    assert make_cell(bounding_box=bbox).is_touching_edge(WIDTH, HEIGHT)


@pytest.mark.parametrize(
    "bbox",
    [
        (1, 1, WIDTH - 2, HEIGHT - 2),      # sınırın bir piksel içinde
        (10, 10, 20, 20),                   # ortada
    ],
)
def test_cell_not_touching_edge(bbox):
    assert not make_cell(bounding_box=bbox).is_touching_edge(WIDTH, HEIGHT)


# --------------------------------------------------------------------------
# AnalysisResult
# --------------------------------------------------------------------------

@pytest.mark.parametrize("w, h", [(0, 80), (100, 0), (-1, 80)])
def test_result_rejects_invalid_image_size(w, h):
    with pytest.raises(DomainRuleViolationError):
        AnalysisResult(image_width=w, image_height=h)


def test_add_cell_accepts_above_threshold(result, settings):
    assert result.add_cell(make_cell(confidence=0.9), settings) is True
    assert len(result.cells) == 1


def test_add_cell_rejects_below_threshold(result, settings):
    assert result.add_cell(make_cell(confidence=0.5), settings) is False
    assert result.cells == []


def test_valid_and_edge_cells_are_separated(result, settings):
    inner = make_cell(id=1, bounding_box=(10, 10, 20, 20))
    edge = make_cell(id=2, bounding_box=(0, 10, 20, 20))
    result.add_cell(inner, settings)
    result.add_cell(edge, settings)

    assert result.valid_cells == [inner]
    assert result.edge_cells == [edge]
    assert result.is_edge(edge) and not result.is_edge(inner)


def test_cells_of_filters_by_class_and_excludes_edge(result, settings):
    embryo = make_cell(id=1, object_class=ObjectClass.EMBRYO)
    cell = make_cell(id=2, object_class=ObjectClass.CELL)
    edge_cell = make_cell(id=3, object_class=ObjectClass.CELL, bounding_box=(0, 0, 5, 5))
    for c in (embryo, cell, edge_cell):
        result.add_cell(c, settings)

    assert result.cells_of(ObjectClass.EMBRYO) == [embryo]
    assert result.cells_of(ObjectClass.CELL) == [cell]


def test_average_area_uses_only_valid_cells(result, settings):
    result.add_cell(make_cell(id=1, pixel_area=100), settings)  # 400 µm²
    result.add_cell(make_cell(id=2, pixel_area=300), settings)  # 1200 µm²
    result.add_cell(make_cell(id=3, pixel_area=9999, bounding_box=(0, 0, 5, 5)), settings)  # kenar

    assert result.calculate_average_area(settings) == pytest.approx(800.0)


def test_average_area_per_class(result, settings):
    result.add_cell(make_cell(id=1, object_class=ObjectClass.EMBRYO, pixel_area=1000), settings)
    result.add_cell(make_cell(id=2, object_class=ObjectClass.CELL, pixel_area=100), settings)

    assert result.calculate_average_area(settings, ObjectClass.EMBRYO) == pytest.approx(4000.0)
    assert result.calculate_average_area(settings, ObjectClass.CELL) == pytest.approx(400.0)


def test_average_area_is_zero_without_valid_cells(result, settings):
    assert result.calculate_average_area(settings) == 0.0
    result.add_cell(make_cell(bounding_box=(0, 0, 5, 5)), settings)
    assert result.calculate_average_area(settings) == 0.0


# --------------------------------------------------------------------------
# Kural 3 (Boyut Uyumu)
# --------------------------------------------------------------------------

def test_same_dimensions_pass():
    ensure_same_dimensions(WIDTH, HEIGHT, WIDTH, HEIGHT)


@pytest.mark.parametrize("mask_w, mask_h", [(WIDTH + 1, HEIGHT), (WIDTH, HEIGHT - 1), (HEIGHT, WIDTH)])
def test_different_dimensions_raise(mask_w, mask_h):
    with pytest.raises(DimensionMismatchError):
        ensure_same_dimensions(mask_w, mask_h, WIDTH, HEIGHT)
