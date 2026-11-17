"""
AnalyzeMicroscopeImageUseCase birim testleri.

Gerçek servisler (YOLO, OpenCV) yerine sahte (fake) servisler kullanılır.
Bu sayede iş akışı model ve görüntü kütüphaneleri olmadan test edilir.
Sahte servislerde "maske" olarak doğrudan piksel sayısı (int) taşınır.
"""

import logging
from pathlib import Path
from typing import List

import pytest

from src.application.dtos import (
    AnalysisOutputDTO,
    Detection,
    LoadedImage,
    OverlayItem,
    SavedPaths,
)
from src.application.interfaces import (
    IImageLoader,
    IMeasurementService,
    IResultStorage,
    ISegmentationService,
    IVisualizationService,
)
from src.application.use_cases import AnalyzeMicroscopeImageUseCase
from src.domain.exceptions import (
    DimensionMismatchError,
    DomainRuleViolationError,
    InvalidImageError,
    NoCellDetectedError,
)

WIDTH, HEIGHT = 100, 80
MAX_BYTES = 15 * 1024 * 1024
EMBRYO, CELL = 0, 1


# --------------------------------------------------------------------------
# Sahte servisler
# --------------------------------------------------------------------------

class FakeLoader(IImageLoader):
    def __init__(self):
        self.called = False

    def load(self, data: bytes) -> LoadedImage:
        self.called = True
        return LoadedImage(array="IMAGE", width=WIDTH, height=HEIGHT)


class FakeSegmenter(ISegmentationService):
    def __init__(self, detections: List[Detection]):
        self.detections = detections
        self.received_image = None

    def segment(self, image):
        self.received_image = image
        return self.detections


class FakeMeasurer(IMeasurementService):
    """Maske yerine doğrudan piksel sayısı taşındığı için onu geri döner."""

    def __init__(self):
        self.calls = 0

    def count_pixels(self, mask, image_width, image_height) -> int:
        self.calls += 1
        return mask


class FakeVisualizer(IVisualizationService):
    def __init__(self):
        self.items: List[OverlayItem] = []

    def draw(self, image, items):
        self.items = items
        return "ANNOTATED"


class FakeStorage(IResultStorage):
    def __init__(self):
        self.saved = None

    def save(self, source_name, annotated_image, metrics):
        self.saved = (source_name, annotated_image, metrics)
        return SavedPaths(Path("results/out.png"), Path("results/out.csv"))


class Services:
    """Bir testteki tüm sahte servisleri bir arada tutar."""

    def __init__(self, detections):
        self.loader = FakeLoader()
        self.segmenter = FakeSegmenter(detections)
        self.measurer = FakeMeasurer()
        self.visualizer = FakeVisualizer()
        self.storage = FakeStorage()

    def use_case(self):
        return AnalyzeMicroscopeImageUseCase(
            image_loader=self.loader,
            segmentation_service=self.segmenter,
            measurement_service=self.measurer,
            visualization_service=self.visualizer,
            result_storage=self.storage,
            allowed_extensions=frozenset({".jpg", ".jpeg", ".png"}),
            max_file_size_bytes=MAX_BYTES,
            confidence_threshold=0.70,
        )


def det(class_id=CELL, confidence=0.9, bbox=(10, 10, 20, 20), pixels=100):
    return Detection(class_id=class_id, confidence=confidence, bounding_box=bbox, mask=pixels)


def run(detections, file_name="sample.png", data=b"img", ratio=2.0) -> AnalysisOutputDTO:
    return Services(detections).use_case().execute(file_name, data, ratio)


# --------------------------------------------------------------------------
# Dosya doğrulama (Application kuralları)
# --------------------------------------------------------------------------

@pytest.mark.parametrize("name", ["a.jpg", "a.jpeg", "a.png", "A.PNG", "a.JpG"])
def test_accepts_allowed_extensions(name):
    assert run([det()], file_name=name).counts["cell"] == 1


@pytest.mark.parametrize("name", ["a.gif", "a.tiff", "a.bmp", "noextension", "a.png.exe"])
def test_rejects_other_extensions(name):
    with pytest.raises(InvalidImageError):
        run([det()], file_name=name)


def test_rejects_empty_file():
    with pytest.raises(InvalidImageError):
        run([det()], data=b"")


def test_accepts_file_at_size_limit():
    assert run([det()], data=b"x" * MAX_BYTES).counts["cell"] == 1


def test_rejects_file_over_size_limit():
    with pytest.raises(InvalidImageError):
        run([det()], data=b"x" * (MAX_BYTES + 1))


def test_invalid_file_never_reaches_loader():
    services = Services([det()])
    with pytest.raises(InvalidImageError):
        services.use_case().execute("a.gif", b"img", 2.0)
    assert services.loader.called is False


@pytest.mark.parametrize("ratio", [0, -1])
def test_rejects_non_positive_ratio(ratio):
    with pytest.raises(DomainRuleViolationError):
        run([det()], ratio=ratio)


# --------------------------------------------------------------------------
# Ana akış
# --------------------------------------------------------------------------

def test_full_flow_with_mixed_detections():
    detections = [
        det(CELL, 0.95, (10, 10, 20, 20), 100),     # geçerli hücre
        det(CELL, 0.80, (0, 5, 15, 15), 50),        # kenara değen hücre
        det(EMBRYO, 0.90, (30, 20, 60, 50), 1000),  # geçerli embriyo
        det(CELL, 0.60, (40, 40, 50, 50), 70),      # eşik altı
    ]
    out = run(detections, ratio=2.0)

    assert out.counts == {"embryo": 1, "cell": 1}
    assert out.edge_count == 1
    assert out.average_area_um2 == {"embryo": pytest.approx(4000.0), "cell": pytest.approx(400.0)}
    assert out.pixel_to_um_ratio == 2.0
    assert out.annotated_image == "ANNOTATED"
    assert out.saved_image_path == Path("results/out.png")
    assert out.saved_metrics_path == Path("results/out.csv")
    assert out.inference_time_ms >= 0
    assert [o.id for o in out.objects] == [1, 2, 3]


def test_edge_cell_has_no_area_in_metrics():
    out = run([det(bbox=(10, 10, 20, 20)), det(bbox=(0, 0, 5, 5))])
    inner, edge = out.objects
    assert inner.is_edge is False and inner.area_um2 == pytest.approx(400.0)
    assert edge.is_edge is True and edge.area_um2 is None


def test_below_threshold_detection_is_not_measured():
    services = Services([det(confidence=0.95), det(confidence=0.5)])
    services.use_case().execute("a.png", b"img", 2.0)
    assert services.measurer.calls == 1


def test_unknown_class_is_skipped():
    out = run([det(class_id=7), det(class_id=CELL)])
    assert len(out.objects) == 1
    assert out.objects[0].object_class == "cell"


def test_empty_mask_is_skipped():
    out = run([det(pixels=0), det(pixels=100)])
    assert len(out.objects) == 1


def test_loaded_image_is_passed_to_segmenter():
    services = Services([det()])
    services.use_case().execute("a.png", b"img", 2.0)
    assert services.segmenter.received_image == "IMAGE"


def test_visualizer_receives_colors_and_labels():
    services = Services([det(CELL, 0.91, (10, 10, 20, 20)), det(EMBRYO, 0.88, (0, 0, 30, 30))])
    services.use_case().execute("a.png", b"img", 2.0)

    first, second = services.visualizer.items
    assert first.label == "cell #1 (0.91)" and first.is_edge is False
    assert second.label == "embryo #2 (0.88)" and second.is_edge is True


def test_storage_receives_file_name_image_and_metrics():
    services = Services([det()])
    out = services.use_case().execute("sample.png", b"img", 2.0)

    name, image, metrics = services.storage.saved
    assert name == "sample.png"
    assert image == "ANNOTATED"
    assert metrics == out.objects


# --------------------------------------------------------------------------
# Boş sonuç ve kenar durumları
# --------------------------------------------------------------------------

def test_no_detections_raises():
    with pytest.raises(NoCellDetectedError):
        run([])


def test_all_below_threshold_raises():
    with pytest.raises(NoCellDetectedError):
        run([det(confidence=0.5), det(confidence=0.69)])


def test_all_edge_cells_do_not_raise_and_log_warning(caplog):
    with caplog.at_level(logging.WARNING):
        out = run([det(bbox=(0, 0, 5, 5)), det(bbox=(90, 70, WIDTH - 1, HEIGHT - 1))])

    assert out.edge_count == 2
    assert out.counts == {"embryo": 0, "cell": 0}
    assert out.average_area_um2 == {"embryo": 0.0, "cell": 0.0}
    assert "Tüm nesneler kenara değiyor" in caplog.text


def test_below_threshold_logs_warning(caplog):
    with caplog.at_level(logging.WARNING):
        run([det(confidence=0.95), det(confidence=0.5)])
    assert "eşiğin altında" in caplog.text


def test_dimension_error_from_measurer_propagates():
    class FailingMeasurer(FakeMeasurer):
        def count_pixels(self, mask, image_width, image_height):
            raise DimensionMismatchError("ölçekleme başarısız")

    services = Services([det()])
    services.measurer = FailingMeasurer()
    with pytest.raises(DimensionMismatchError):
        services.use_case().execute("a.png", b"img", 2.0)
