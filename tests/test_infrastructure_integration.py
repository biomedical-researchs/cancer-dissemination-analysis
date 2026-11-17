"""
Infrastructure katmanı entegrasyon testleri.

Birim testlerinden farkı: burada sahte servis yok. Gerçek OpenCV, gerçek NumPy
ve gerçek dosya sistemi (pytest'in geçici klasörü) kullanılır. Görseller test
sırasında üretilir, böylece testler dış bir dosyaya bağımlı değildir.

YOLO testleri iki gruptur:
  - Sahte model: Ultralytics'in sonuç yapısını taklit eden bir model ile
    YoloSegmentationService'in dönüşüm mantığı test edilir. Ultralytics kurulu
    olmasa da çalışır.
  - Gerçek model: Ultralytics kuruluysa ve weights/best_model.pt varsa çalışır,
    yoksa atlanır (skip).

Çalıştırmak için proje kök dizininde: pytest tests/test_infrastructure_integration.py -v
"""

import csv
import importlib.util
import logging
import struct
import sys
import types
import zlib
from pathlib import Path

import cv2
import numpy as np
import pytest

from src.application.dtos import Detection, OverlayItem
from src.application.use_cases import AnalyzeMicroscopeImageUseCase
from src.application.interfaces import ISegmentationService
from src.domain.entities import ObjectClass
from src.domain.exceptions import (
    DimensionMismatchError,
    InvalidImageError,
    NoCellDetectedError,
)
from src.infrastructure.cv2_service import (
    EDGE_COLOR,
    VALID_COLOR,
    FileResultStorage,
    OpenCVImageLoader,
    OpenCVMeasurementService,
    OpenCVVisualizationService,
)

ROOT = Path(__file__).resolve().parents[1]
YOLO_MODULE_PATH = ROOT / "src" / "infrastructure" / "yolo_service.py"
WEIGHTS_PATH = ROOT / "weights" / "best_model.pt"
SAMPLE_DIR = ROOT / "data" / "sample_images"

WIDTH, HEIGHT = 300, 200
BACKGROUND = 90  # Gri arka plan


# --------------------------------------------------------------------------
# Yardımcılar
# --------------------------------------------------------------------------

def encode(image: np.ndarray, ext: str = ".png") -> bytes:
    ok, buffer = cv2.imencode(ext, image)
    assert ok
    return buffer.tobytes()


def gray_alpha_png(width: int, height: int, gray: int, alpha: int) -> bytes:
    """OpenCV 2 kanallı PNG yazamadığı için gri + alfa PNG standart kütüphaneyle üretilir."""

    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    rows = b"".join(b"\x00" + bytes([gray, alpha] * width) for _ in range(height))
    header = struct.pack(">IIBBBBB", width, height, 8, 4, 0, 0, 0)  # color type 4: gri + alfa
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(rows))
        + chunk(b"IEND", b"")
    )


def square_mask(x_min, y_min, x_max, y_max, width=WIDTH, height=HEIGHT) -> np.ndarray:
    mask = np.zeros((height, width), dtype=bool)
    mask[y_min : y_max + 1, x_min : x_max + 1] = True
    return mask


def circle_mask(cx, cy, r, width=WIDTH, height=HEIGHT) -> np.ndarray:
    canvas = np.zeros((height, width), dtype=np.uint8)
    cv2.circle(canvas, (cx, cy), r, 1, -1)
    return canvas.astype(bool)


def bbox_of(mask: np.ndarray):
    ys, xs = np.nonzero(mask)
    return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())


def gray_image() -> np.ndarray:
    return np.full((HEIGHT, WIDTH, 3), BACKGROUND, dtype=np.uint8)


@pytest.fixture
def loader():
    return OpenCVImageLoader()


@pytest.fixture
def measurer():
    return OpenCVMeasurementService()


@pytest.fixture
def visualizer():
    return OpenCVVisualizationService()


@pytest.fixture
def storage(tmp_path):
    return FileResultStorage(tmp_path / "test_results")


# --------------------------------------------------------------------------
# OpenCVImageLoader
# --------------------------------------------------------------------------

class TestImageLoader:
    def test_png_bgr_is_converted_to_rgb(self, loader):
        bgr = np.zeros((10, 20, 3), dtype=np.uint8)
        bgr[:] = (255, 0, 0)  # OpenCV'de mavi
        image = loader.load(encode(bgr))

        assert (image.width, image.height) == (20, 10)
        assert image.array.shape == (10, 20, 3)
        assert image.array.dtype == np.uint8
        assert tuple(image.array[0, 0]) == (0, 0, 255)  # RGB'de mavi

    def test_jpg_is_loaded(self, loader):
        image = loader.load(encode(gray_image(), ".jpg"))
        assert image.array.shape == (HEIGHT, WIDTH, 3)

    def test_grayscale_becomes_three_equal_channels(self, loader):
        gray = np.full((HEIGHT, WIDTH), 120, dtype=np.uint8)
        image = loader.load(encode(gray))

        assert image.array.shape == (HEIGHT, WIDTH, 3)
        assert np.all(image.array == 120)

    def test_gray_alpha_drops_alpha(self, loader):
        image = loader.load(gray_alpha_png(8, 6, gray=100, alpha=128))

        assert image.array.shape == (6, 8, 3)
        assert np.all(image.array == 100)

    def test_rgba_drops_alpha_and_keeps_color(self, loader):
        bgra = np.zeros((10, 10, 4), dtype=np.uint8)
        bgra[:] = (0, 0, 255, 50)  # Yarı saydam kırmızı
        image = loader.load(encode(bgra))

        assert image.array.shape == (10, 10, 3)
        assert tuple(image.array[0, 0]) == (255, 0, 0)

    def test_16bit_image_is_normalized_to_full_8bit_range(self, loader):
        gray16 = np.zeros((10, 10), dtype=np.uint16)
        gray16[:, :5] = 1000
        gray16[:, 5:] = 4000  # 12 bit mikroskop görüntüsü gibi
        image = loader.load(encode(gray16))

        assert image.array.dtype == np.uint8
        assert image.array.min() == 0
        assert image.array.max() == 255

    @pytest.mark.parametrize(
        "data",
        [b"this is not an image", b"\x89PNG\r\n\x1a\n" + b"\x00" * 20, b"\xff\xd8\xff"],
        ids=["text", "broken_png_header", "truncated_jpeg"],
    )
    def test_undecodable_bytes_raise(self, loader, data):
        with pytest.raises(InvalidImageError):
            loader.load(data)


# --------------------------------------------------------------------------
# OpenCVMeasurementService
# --------------------------------------------------------------------------

class TestMeasurementService:
    @pytest.mark.parametrize(
        "mask",
        [
            square_mask(10, 10, 19, 19),
            square_mask(10, 10, 19, 19).astype(np.uint8) * 255,
            square_mask(10, 10, 19, 19).astype(np.float32),
            square_mask(10, 10, 19, 19)[np.newaxis, ...],  # (1, H, W)
        ],
        ids=["bool", "uint8_255", "float", "3d_single_channel"],
    )
    def test_counts_pixels_for_mask_types(self, measurer, mask):
        assert measurer.count_pixels(mask, WIDTH, HEIGHT) == 100

    def test_circle_area_matches_numpy_count(self, measurer):
        mask = circle_mask(150, 100, 30)
        assert measurer.count_pixels(mask, WIDTH, HEIGHT) == int(mask.sum())

    def test_empty_mask_is_zero(self, measurer):
        assert measurer.count_pixels(np.zeros((HEIGHT, WIDTH), bool), WIDTH, HEIGHT) == 0

    def test_smaller_mask_is_scaled_to_image(self, measurer):
        # 100x100 maskede 50x50 kare -> 200x200 görselde 100x100 = 10000 piksel
        mask = square_mask(0, 0, 49, 49, width=100, height=100)
        assert measurer.count_pixels(mask, 200, 200) == 10_000

    def test_scaling_is_nearest_neighbor(self):
        # En yakın komşu: hedefteki her piksel kaynaktaki floor(i * kaynak / hedef) pikselini alır.
        # Tam olmayan oranlarda (gerçek kullanım: 640 -> 1920x1080) doğrusal ölçekleme
        # kenar piksellerini farklı yuvarlar ve alanı değiştirir; bu test onu yakalar.
        from src.infrastructure.cv2_service import fit_mask

        mask = circle_mask(25, 25, 10, width=50, height=50)
        rows = np.floor(np.arange(75) * 50 / 75).astype(int)
        cols = np.floor(np.arange(75) * 50 / 75).astype(int)
        expected = mask[rows][:, cols]
        assert np.array_equal(fit_mask(mask, 75, 75), expected)

    @pytest.mark.parametrize("shape", [(5,), (2, 2, 2, 2), (3, 10, 10)])
    def test_invalid_mask_shape_raises(self, measurer, shape):
        with pytest.raises(DimensionMismatchError):
            measurer.count_pixels(np.ones(shape), WIDTH, HEIGHT)


# --------------------------------------------------------------------------
# OpenCVVisualizationService
# --------------------------------------------------------------------------

class TestVisualizationService:
    def test_does_not_modify_original(self, visualizer):
        image = gray_image()
        before = image.copy()
        visualizer.draw(image, [OverlayItem(square_mask(50, 50, 99, 99), (50, 50, 99, 99), "#1", False)])
        assert np.array_equal(image, before)

    def test_no_items_returns_identical_copy(self, visualizer):
        image = gray_image()
        result = visualizer.draw(image, [])
        assert np.array_equal(result, image)
        assert result is not image

    def test_valid_object_is_tinted_green(self, visualizer):
        result = visualizer.draw(
            gray_image(), [OverlayItem(square_mask(100, 80, 179, 159), (100, 80, 179, 159), "#1", False)]
        )
        r, g, b = result[120, 140].astype(int)  # Maskenin ortası
        assert g > r and g > b

    def test_edge_object_is_tinted_red(self, visualizer):
        result = visualizer.draw(
            gray_image(), [OverlayItem(square_mask(0, 80, 79, 159), (0, 80, 79, 159), "#1", True)]
        )
        r, g, b = result[120, 40].astype(int)
        assert r > g and r > b

    def test_contour_uses_class_colors(self, visualizer):
        result = visualizer.draw(
            gray_image(),
            [
                OverlayItem(square_mask(100, 80, 179, 159), (100, 80, 179, 159), "#1", False),
                OverlayItem(square_mask(0, 80, 49, 159), (0, 80, 49, 159), "#2", True),
            ],
        )
        assert tuple(result[120, 100]) == VALID_COLOR  # Yeşil konturun sol kenarı
        assert tuple(result[120, 49]) == EDGE_COLOR  # Kırmızı konturun sağ kenarı

    def test_pixels_far_from_objects_are_untouched(self, visualizer):
        result = visualizer.draw(
            gray_image(), [OverlayItem(square_mask(100, 80, 179, 159), (100, 80, 179, 159), "#1", False)]
        )
        assert tuple(result[HEIGHT - 5, WIDTH - 5]) == (BACKGROUND,) * 3

    def test_mask_of_different_size_is_scaled(self, visualizer):
        small_mask = square_mask(0, 0, 49, 49, width=150, height=100)  # Görselin yarı çözünürlüğü
        result = visualizer.draw(gray_image(), [OverlayItem(small_mask, (0, 0, 99, 99), "#1", True)])
        assert result.shape == (HEIGHT, WIDTH, 3)
        r, g, b = result[60, 60].astype(int)  # Ölçeklenmiş maskenin içi
        assert r > g

    def test_label_is_drawn_inside_image_for_object_at_top_edge(self, visualizer):
        result = visualizer.draw(
            gray_image(), [OverlayItem(square_mask(120, 0, 160, 20), (120, 0, 160, 20), "#12", True)]
        )
        # Üstte yer olmadığı için etiket nesnenin altına yazılır (siyah arka plan)
        below = result[22:45, 118:170]
        assert (below.sum(axis=2) == 0).any()


# --------------------------------------------------------------------------
# FileResultStorage
# --------------------------------------------------------------------------

class TestResultStorage:
    @staticmethod
    def _metrics():
        from src.application.dtos import ObjectMetricDTO

        return [
            ObjectMetricDTO(1, "cell", 0.93, 400.0, 100.0, False),
            ObjectMetricDTO(2, "embryo", 0.81, 900.0, None, True),
        ]

    def test_creates_output_dir_and_files(self, tmp_path):
        out_dir = tmp_path / "nested" / "test_results"
        paths = FileResultStorage(out_dir).save("sample.png", gray_image(), self._metrics())

        assert out_dir.is_dir()
        assert paths.image_path.is_file() and paths.image_path.suffix == ".png"
        assert paths.metrics_path.is_file() and paths.metrics_path.suffix == ".csv"
        assert paths.image_path.parent == out_dir

    def test_saved_image_round_trips_as_rgb(self, storage, loader):
        image = gray_image()
        image[10:20, 10:20] = (255, 0, 0)  # RGB kırmızı
        paths = storage.save("sample.png", image, self._metrics())

        reloaded = loader.load(paths.image_path.read_bytes())
        assert np.array_equal(reloaded.array, image)

    def test_csv_contains_header_and_rows(self, storage):
        paths = storage.save("sample.png", gray_image(), self._metrics())

        with paths.metrics_path.open(encoding="utf-8") as file:
            rows = list(csv.DictReader(file))

        assert list(rows[0].keys()) == ["id", "object_class", "confidence", "pixel_area", "area_um2", "is_edge"]
        assert rows[0]["object_class"] == "cell" and rows[0]["area_um2"] == "100.0"
        assert rows[1]["area_um2"] == ""  # Kenara değen nesne: alan yok
        assert rows[1]["is_edge"] == "True"

    def test_consecutive_saves_do_not_overwrite(self, storage):
        first = storage.save("sample.png", gray_image(), self._metrics())
        second = storage.save("sample.png", gray_image(), self._metrics())
        assert first.image_path != second.image_path
        assert first.image_path.exists() and second.image_path.exists()

    @pytest.mark.parametrize(
        "name, expected_prefix",
        [
            ("hücre örnek 1.png", "hücre_örnek_1_"),
            ("../../etc/passwd.png", "passwd_"),
            ("a b/c?d*.jpg", "c_d_"),
            (".png", "png_"),
        ],
    )
    def test_file_names_are_sanitized(self, storage, name, expected_prefix):
        paths = storage.save(name, gray_image(), self._metrics())
        assert paths.image_path.name.startswith(expected_prefix)
        assert paths.image_path.parent == storage._output_dir


# --------------------------------------------------------------------------
# YoloSegmentationService (sahte model)
# --------------------------------------------------------------------------

class FakeTensor:
    """torch.Tensor'un kullandığımız kısmını taklit eder: .cpu().numpy()"""

    def __init__(self, values):
        self._values = np.asarray(values)

    def cpu(self):
        return self

    def numpy(self):
        return self._values


class FakeBoxes(types.SimpleNamespace):
    def __len__(self):
        return len(self.cls.numpy())


def fake_result(classes, confidences, boxes, masks):
    if not len(classes):
        return types.SimpleNamespace(boxes=FakeBoxes(cls=FakeTensor([]), conf=FakeTensor([]), xyxy=FakeTensor([])), masks=None)
    return types.SimpleNamespace(
        boxes=FakeBoxes(cls=FakeTensor(classes), conf=FakeTensor(confidences), xyxy=FakeTensor(boxes)),
        masks=types.SimpleNamespace(data=FakeTensor(np.stack(masks).astype(np.float32))),
    )


class FakeYOLO:
    """Ultralytics YOLO sınıfının predict ve names davranışını taklit eder."""

    names = {0: "embryo", 1: "cell"}
    next_result = None

    def __init__(self, weights):
        self.weights = weights
        self.calls = []

    def predict(self, **kwargs):
        self.calls.append(kwargs)
        return [FakeYOLO.next_result]


@pytest.fixture
def yolo_module(monkeypatch):
    """
    yolo_service.py modülünü sahte ultralytics ile yükler.
    Gerçek ultralytics kuruluysa bile ona dokunulmaz; modül ayrı bir adla yüklenir
    ve test bitince sys.modules eski hâline döner.
    """
    monkeypatch.setitem(sys.modules, "ultralytics", types.SimpleNamespace(YOLO=FakeYOLO))
    spec = importlib.util.spec_from_file_location("yolo_service_under_test", YOLO_MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def weights_file(tmp_path):
    path = tmp_path / "best_model.pt"
    path.write_bytes(b"fake weights")
    return path


class TestYoloServiceWithFakeModel:
    def test_missing_weights_raise(self, yolo_module, tmp_path):
        with pytest.raises(FileNotFoundError):
            yolo_module.YoloSegmentationService(tmp_path / "yok.pt")

    def test_predict_receives_bgr_image_and_settings(self, yolo_module, weights_file):
        FakeYOLO.next_result = fake_result([], [], [], [])
        service = yolo_module.YoloSegmentationService(weights_file, min_confidence=0.3, image_size=512, device="cpu")

        rgb = gray_image()
        rgb[0, 0] = (255, 0, 0)
        service.segment(rgb)

        call = service._model.calls[0]
        assert tuple(call["source"][0, 0]) == (0, 0, 255)  # RGB -> BGR
        assert call["retina_masks"] is True
        assert call["conf"] == 0.3 and call["imgsz"] == 512 and call["device"] == "cpu"

    def test_no_detections_returns_empty_list(self, yolo_module, weights_file):
        FakeYOLO.next_result = fake_result([], [], [], [])
        assert yolo_module.YoloSegmentationService(weights_file).segment(gray_image()) == []

    def test_detections_are_converted(self, yolo_module, weights_file):
        mask = square_mask(20, 20, 39, 39).astype(np.float32) * 0.9
        FakeYOLO.next_result = fake_result([1], [0.87], [[20.4, 19.6, 39.2, 39.5]], [mask])
        detections = yolo_module.YoloSegmentationService(weights_file).segment(gray_image())

        assert len(detections) == 1
        detection = detections[0]
        assert isinstance(detection, Detection)
        assert detection.class_id == 1
        assert detection.confidence == pytest.approx(0.87)
        assert detection.bounding_box == (20, 20, 39, 40)
        assert detection.mask.dtype == bool and detection.mask.sum() == 400

    def test_boxes_are_clipped_to_image(self, yolo_module, weights_file):
        mask = square_mask(0, 0, 10, 10)
        FakeYOLO.next_result = fake_result([0], [0.9], [[-3.2, -0.6, WIDTH + 5, HEIGHT + 2.7]], [mask])
        detection = yolo_module.YoloSegmentationService(weights_file).segment(gray_image())[0]
        assert detection.bounding_box == (0, 0, WIDTH - 1, HEIGHT - 1)

    def test_class_name_mismatch_logs_warning(self, yolo_module, weights_file, monkeypatch, caplog):
        monkeypatch.setattr(FakeYOLO, "names", {0: "person", 1: "car"})
        with caplog.at_level(logging.WARNING):
            yolo_module.YoloSegmentationService(weights_file)
        assert "uyuşmuyor" in caplog.text

    def test_matching_class_names_do_not_warn(self, yolo_module, weights_file, caplog):
        with caplog.at_level(logging.WARNING):
            yolo_module.YoloSegmentationService(weights_file)
        assert "uyuşmuyor" not in caplog.text


# --------------------------------------------------------------------------
# Uçtan uca: gerçek OpenCV servisleri + use case
# --------------------------------------------------------------------------

class KnownMasksSegmenter(ISegmentationService):
    """Görseldeki şekillerin maskelerini önceden bilen segmenter (model yerine)."""

    def __init__(self, detections):
        self.detections = detections

    def segment(self, image):
        assert image.shape == (HEIGHT, WIDTH, 3)
        return self.detections


def build_use_case(segmenter, storage):
    return AnalyzeMicroscopeImageUseCase(
        image_loader=OpenCVImageLoader(),
        segmentation_service=segmenter,
        measurement_service=OpenCVMeasurementService(),
        visualization_service=OpenCVVisualizationService(),
        result_storage=storage,
        allowed_extensions=frozenset({".jpg", ".jpeg", ".png"}),
        max_file_size_bytes=15 * 1024 * 1024,
        confidence_threshold=0.70,
    )


class TestEndToEndPipeline:
    def setup_method(self):
        self.cell_mask = circle_mask(150, 100, 25)  # Ortada hücre
        self.embryo_mask = circle_mask(240, 60, 40)  # Sağ üstte embriyo (kenara değmiyor)
        self.edge_mask = circle_mask(5, 150, 20)  # Sol kenarda kesik hücre
        self.detections = [
            Detection(ObjectClass.CELL.value, 0.92, bbox_of(self.cell_mask), self.cell_mask),
            Detection(ObjectClass.EMBRYO.value, 0.88, bbox_of(self.embryo_mask), self.embryo_mask),
            Detection(ObjectClass.CELL.value, 0.81, bbox_of(self.edge_mask), self.edge_mask),
            Detection(ObjectClass.CELL.value, 0.40, (60, 60, 70, 70), square_mask(60, 60, 70, 70)),
        ]

    def test_full_pipeline_with_real_services(self, storage):
        use_case = build_use_case(KnownMasksSegmenter(self.detections), storage)
        output = use_case.execute("embryo sample.png", encode(gray_image()), pixel_to_um_ratio=0.5)

        ratio_sq = 0.5 ** 2
        assert output.counts == {"embryo": 1, "cell": 1}
        assert output.edge_count == 1
        assert output.average_area_um2["cell"] == pytest.approx(self.cell_mask.sum() * ratio_sq)
        assert output.average_area_um2["embryo"] == pytest.approx(self.embryo_mask.sum() * ratio_sq)

        cell, embryo, edge = output.objects
        assert cell.pixel_area == self.cell_mask.sum()
        assert edge.is_edge and edge.area_um2 is None

        # Çizim: hücre yeşil, kenardaki kırmızı, arka plan dokunulmamış
        r, g, b = output.annotated_image[100, 150].astype(int)
        assert g > r and g > b
        r, g, b = output.annotated_image[150, 5].astype(int)
        assert r > g and r > b
        assert tuple(output.annotated_image[HEIGHT - 3, WIDTH // 2]) == (BACKGROUND,) * 3

        # Kayıt: dosyalar diskte, CSV 3 satır (eşik altı nesne yok)
        assert output.saved_image_path.is_file()
        with output.saved_metrics_path.open(encoding="utf-8") as file:
            assert len(list(csv.DictReader(file))) == 3

    def test_pipeline_accepts_grayscale_jpeg(self, storage):
        gray = np.full((HEIGHT, WIDTH), BACKGROUND, dtype=np.uint8)
        use_case = build_use_case(KnownMasksSegmenter(self.detections[:1]), storage)
        output = use_case.execute("gray.jpg", encode(gray, ".jpg"), pixel_to_um_ratio=1.0)
        assert output.annotated_image.shape == (HEIGHT, WIDTH, 3)

    def test_corrupted_file_stops_before_segmentation(self, storage):
        class MustNotRun(ISegmentationService):
            def segment(self, image):
                raise AssertionError("Segmentasyon çağrılmamalıydı")

        with pytest.raises(InvalidImageError):
            build_use_case(MustNotRun(), storage).execute("broken.png", b"not an image", 1.0)
        assert not storage._output_dir.exists()

    def test_no_object_above_threshold_writes_nothing(self, storage):
        weak = [Detection(1, 0.5, bbox_of(self.cell_mask), self.cell_mask)]
        with pytest.raises(NoCellDetectedError):
            build_use_case(KnownMasksSegmenter(weak), storage).execute("x.png", encode(gray_image()), 1.0)
        assert not storage._output_dir.exists()

    def test_full_stack_with_yolo_service_and_fake_model(self, yolo_module, weights_file, storage):
        FakeYOLO.next_result = fake_result(
            [1, 0],
            [0.95, 0.90],
            [bbox_of(self.cell_mask), bbox_of(self.embryo_mask)],
            [self.cell_mask, self.embryo_mask],
        )
        segmenter = yolo_module.YoloSegmentationService(weights_file)
        output = build_use_case(segmenter, storage).execute("x.png", encode(gray_image()), 1.0)

        assert output.counts == {"embryo": 1, "cell": 1}
        assert output.objects[0].pixel_area == self.cell_mask.sum()


# --------------------------------------------------------------------------
# Gerçek model (sadece ağırlık dosyası ve Ultralytics varsa)
# --------------------------------------------------------------------------

ultralytics_missing = importlib.util.find_spec("ultralytics") is None


@pytest.mark.skipif(ultralytics_missing, reason="ultralytics kurulu değil")
@pytest.mark.skipif(not WEIGHTS_PATH.is_file(), reason="weights/best_model.pt bulunamadı")
class TestYoloServiceWithRealModel:
    @staticmethod
    def _sample_image():
        samples = sorted(
            p for p in SAMPLE_DIR.glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
        )
        if samples:
            return OpenCVImageLoader().load(samples[0].read_bytes()).array
        return gray_image()

    def test_model_output_matches_contract(self):
        from src.infrastructure.yolo_service import YoloSegmentationService

        image = self._sample_image()
        height, width = image.shape[:2]
        detections = YoloSegmentationService(WEIGHTS_PATH).segment(image)

        valid_ids = {oc.value for oc in ObjectClass}
        for detection in detections:
            assert detection.class_id in valid_ids
            assert 0.0 <= detection.confidence <= 1.0
            x_min, y_min, x_max, y_max = detection.bounding_box
            assert 0 <= x_min <= x_max <= width - 1
            assert 0 <= y_min <= y_max <= height - 1
            assert detection.mask.shape == (height, width)  # retina_masks
            assert detection.mask.dtype == bool
