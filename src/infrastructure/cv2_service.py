"""
OpenCV ve NumPy tabanlı servis implementasyonları.

    OpenCVImageLoader         -> IImageLoader
    OpenCVMeasurementService  -> IMeasurementService
    OpenCVVisualizationService-> IVisualizationService
    FileResultStorage         -> IResultStorage

Görüntüler katmanlar arasında RGB sırasıyla taşınır. OpenCV kendi içinde BGR
kullandığı için dönüşüm yalnızca okuma ve yazma noktalarında yapılır.
"""

import csv
import logging
import re
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import List, Tuple
import uuid

import cv2
import numpy as np

from src.application.dtos import ImageArray, LoadedImage, MaskArray, ObjectMetricDTO, OverlayItem, SavedPaths
from src.application.interfaces import (
    IImageLoader,
    IMeasurementService,
    IResultStorage,
    IVisualizationService,
)
from src.domain.entities import ensure_same_dimensions
from src.domain.exceptions import DimensionMismatchError, InvalidImageError

logger = logging.getLogger(__name__)

# Çizim renkleri (RGB)
VALID_COLOR = (0, 200, 0)  # Yeşil: ölçülen nesneler
EDGE_COLOR = (230, 30, 30)  # Kırmızı: kenara değen, ölçülmeyen nesneler
FILL_ALPHA = 0.35  # Maske dolgusunun saydamlığı


def fit_mask(mask: MaskArray, width: int, height: int) -> np.ndarray:
    """
    Maskeyi (height, width) boyutunda bool matrise çevirir.

    Boyut farklıysa en yakın komşu (INTER_NEAREST) ile ölçeklenir; bu yöntem
    maskeye ara değerler eklemediği için piksel sayımını bozmaz.
    Kural 3: Ölçekleme başarısız olursa DimensionMismatchError fırlatılır.
    """
    mask = np.asarray(mask)
    if mask.ndim == 3:
        mask = mask.squeeze()
    if mask.ndim != 2:
        raise DimensionMismatchError(f"Maske 2 boyutlu olmalı, gelen şekil: {mask.shape}")

    binary = (mask.astype(np.float32) > 0.5).astype(np.uint8)

    if binary.shape != (height, width):
        try:
            binary = cv2.resize(binary, (width, height), interpolation=cv2.INTER_NEAREST)
        except cv2.error as exc:
            raise DimensionMismatchError(f"Maske ölçeklenemedi: {exc}") from exc
        logger.info("Maske %s boyutundan %dx%d boyutuna ölçeklendi.", mask.shape[::-1], width, height)

    ensure_same_dimensions(binary.shape[1], binary.shape[0], width, height)
    return binary.astype(bool)


class OpenCVImageLoader(IImageLoader):
    """Ham baytları decode eder ve her durumda 3 kanallı uint8 RGB görüntü döner."""

    def load(self, data: bytes) -> LoadedImage:
        buffer = np.frombuffer(data, dtype=np.uint8)
        image = cv2.imdecode(buffer, cv2.IMREAD_UNCHANGED)
        if image is None:
            raise InvalidImageError("Dosya bir görüntü olarak okunamadı (bozuk veya desteklenmeyen içerik).")

        image = self._to_uint8(image)
        rgb = self._to_rgb(image)
        height, width = rgb.shape[:2]
        return LoadedImage(array=rgb, width=width, height=height)

    @staticmethod
    def _to_uint8(image: np.ndarray) -> np.ndarray:
        """
        16 bit veya float görüntüleri (mikroskoplarda yaygın) 0-255 aralığına normalize eder.
        """
        if image.dtype == np.uint8:
            return image
        logger.info("%s türündeki görüntü 8 bite normalize ediliyor.", image.dtype)
        return cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    @staticmethod
    def _to_rgb(image: np.ndarray) -> np.ndarray:
        """1, 2, 3 veya 4 kanallı görüntüyü 3 kanallı RGB'ye çevirir. Alfa kanalı atılır."""
        if image.ndim == 2:
            channels = 1
        elif image.ndim == 3:
            channels = image.shape[2]
        else:
            raise InvalidImageError(f"Beklenmeyen görüntü şekli: {image.shape}")

        if channels == 1:
            gray = image if image.ndim == 2 else image[:, :, 0]
            converted = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
        elif channels == 2:  # Gri + alfa
            converted = cv2.cvtColor(np.ascontiguousarray(image[:, :, 0]), cv2.COLOR_GRAY2RGB)
        elif channels == 3:
            converted = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        elif channels == 4:
            converted = cv2.cvtColor(image, cv2.COLOR_BGRA2RGB)
        else:
            raise InvalidImageError(f"Desteklenmeyen kanal sayısı: {channels}")

        if channels != 3:
            logger.info("%d kanallı görüntü 3 kanala (RGB) dönüştürüldü.", channels)
        return converted


class OpenCVMeasurementService(IMeasurementService):
    """Maskenin içindeki piksel sayısını hesaplar. µm² dönüşümü domain'dedir."""

    def count_pixels(self, mask: MaskArray, image_width: int, image_height: int) -> int:
        binary = fit_mask(mask, image_width, image_height)
        return int(np.count_nonzero(binary))


class OpenCVVisualizationService(IVisualizationService):
    """
    Nesneleri orijinal görselin bir kopyası üzerine çizer:
    yarı saydam dolgu + kontur + etiket. Ölçülenler yeşil, kenara değenler kırmızı.
    """

    def draw(self, image: ImageArray, items: List[OverlayItem]) -> ImageArray:
        canvas = np.array(image, dtype=np.uint8, copy=True)
        height, width = canvas.shape[:2]
        font_scale, thickness = self._text_style(width, height)

        # Önce tüm dolgular, sonra konturlar ve etiketler: yazılar dolguların altında kalmasın.
        prepared = []
        for item in items:
            binary = fit_mask(item.mask, width, height)
            color = EDGE_COLOR if item.is_edge else VALID_COLOR
            self._fill(canvas, binary, color)
            prepared.append((item, binary, color))

        for item, binary, color in prepared:
            contours = cv2.findContours(
                binary.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )[-2]  # OpenCV 3/4/5 dönüş değeri farklarına karşı
            cv2.drawContours(canvas, contours, -1, color, thickness)
            self._put_label(canvas, item.label, item.bounding_box, color, font_scale, thickness)

        return canvas

    @staticmethod
    def _fill(canvas: np.ndarray, binary: np.ndarray, color: Tuple[int, int, int]) -> None:
        overlay = np.array(color, dtype=np.float32)
        region = canvas[binary].astype(np.float32)
        canvas[binary] = (region * (1 - FILL_ALPHA) + overlay * FILL_ALPHA).astype(np.uint8)

    @staticmethod
    def _text_style(width: int, height: int) -> Tuple[float, int]:
        """Yazı boyutunu görsel çözünürlüğüne göre ölçekler."""
        base = min(width, height)
        font_scale = max(0.35, base / 1600)
        thickness = max(1, int(round(base / 600)))
        return font_scale, thickness

    @staticmethod
    def _put_label(
        canvas: np.ndarray,
        text: str,
        bounding_box: Tuple[int, int, int, int],
        color: Tuple[int, int, int],
        font_scale: float,
        thickness: int,
    ) -> None:
        font = cv2.FONT_HERSHEY_SIMPLEX
        (text_w, text_h), baseline = cv2.getTextSize(text, font, font_scale, thickness)
        x_min, y_min, _, y_max = bounding_box
        height, width = canvas.shape[:2]

        # Etiket kutunun üstüne, yer yoksa altına yazılır; nesneyi örtmez, görsel dışına taşmaz.
        x = int(min(max(x_min, 0), max(width - text_w - 2, 0)))
        if y_min - text_h - 4 >= 0:
            y = y_min - 4
        else:
            y = y_max + text_h + 4
        y = int(min(max(y, text_h + 2), height - baseline - 2))

        cv2.rectangle(canvas, (x, y - text_h - 2), (x + text_w + 2, y + baseline), (0, 0, 0), -1)
        cv2.putText(canvas, text, (x + 1, y), font, font_scale, color, thickness, cv2.LINE_AA)


class FileResultStorage(IResultStorage):
    """
    İşlenmiş görseli PNG, metrikleri CSV olarak kaydeder.
    Dosya adları kaynak görselin adı ve zaman damgasıyla oluşturulur, böylece
    önceki analizlerin üzerine yazılmaz.
    """

    def __init__(self, output_dir: Path):
        self._output_dir = Path(output_dir)

    def save(
        self,
        source_name: str,
        annotated_image: ImageArray,
        metrics: List[ObjectMetricDTO],
    ) -> SavedPaths:
        self._output_dir.mkdir(parents=True, exist_ok=True)
        unique_id = uuid.uuid4().hex[:6]
        base = f"{self._safe_stem(source_name)}_{unique_id}"
        image_path = self._output_dir / f"{base}_annotated.png"
        metrics_path = self._output_dir / f"{base}_metrics.csv"

        # cv2.imwrite Windows'ta Türkçe karakterli yollarda başarısız olabildiği için
        # görsel önce belleğe encode edilip Python ile yazılır.
        bgr = cv2.cvtColor(np.asarray(annotated_image, dtype=np.uint8), cv2.COLOR_RGB2BGR)
        ok, encoded = cv2.imencode(".png", bgr)
        if not ok:
            raise OSError("İşlenmiş görsel PNG olarak encode edilemedi.")
        image_path.write_bytes(encoded.tobytes())

        fields = list(ObjectMetricDTO.__dataclass_fields__)
        with metrics_path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=fields)
            writer.writeheader()
            for metric in metrics:
                writer.writerow(asdict(metric))

        return SavedPaths(image_path=image_path, metrics_path=metrics_path)

    @staticmethod
    def _safe_stem(source_name: str) -> str:
        """Dosya adındaki boşluk ve özel karakterleri alt çizgiye çevirir."""
        stem = Path(source_name).stem or "image"
        return re.sub(r"[^\w\-]+", "_", stem).strip("_") or "image"
