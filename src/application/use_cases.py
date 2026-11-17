"""
Sistemin tek iş akışı: AnalyzeMicroscopeImageUseCase.

Bu sınıf hiçbir teknolojiye (numpy, cv2, ultralytics, streamlit) bağımlı değildir.
Sadece arayüzleri kullanır; hangi implementasyonun verileceğine main.py karar verir.
"""

import logging
import time
from pathlib import Path
from typing import Dict, FrozenSet, List

from src.application.dtos import AnalysisOutputDTO, ObjectMetricDTO, OverlayItem
from src.application.interfaces import (
    IImageLoader,
    IMeasurementService,
    IResultStorage,
    ISegmentationService,
    IVisualizationService,
)
from src.domain.entities import AnalysisResult, Cell, MeasurementSettings, ObjectClass
from src.domain.exceptions import InvalidImageError, NoCellDetectedError

logger = logging.getLogger(__name__)


class AnalyzeMicroscopeImageUseCase:
    """Yüklenen tek bir mikroskop görselini analiz eder ve sonuçları paketler."""

    def __init__(
        self,
        image_loader: IImageLoader,
        segmentation_service: ISegmentationService,
        measurement_service: IMeasurementService,
        visualization_service: IVisualizationService,
        result_storage: IResultStorage,
        allowed_extensions: FrozenSet[str],
        max_file_size_bytes: int,
        confidence_threshold: float,
    ):
        self._loader = image_loader
        self._segmenter = segmentation_service
        self._measurer = measurement_service
        self._visualizer = visualization_service
        self._storage = result_storage
        self._allowed_extensions = frozenset(ext.lower() for ext in allowed_extensions)
        self._max_file_size_bytes = max_file_size_bytes
        self._confidence_threshold = confidence_threshold

    def execute(
        self, file_name: str, file_bytes: bytes, pixel_to_um_ratio: float
    ) -> AnalysisOutputDTO:
        # 1. Dosya kontrolleri (teknoloji gerektirmez, Application kuralı)
        self._validate_file(file_name, file_bytes)

        # Ayarlar Value Object'i: Kural 1 ve Kural 2 burada doğrulanır
        settings = MeasurementSettings(
            pixel_to_um_ratio=pixel_to_um_ratio,
            confidence_threshold=self._confidence_threshold,
        )

        # 2. Decode + kanal dönüşümü
        image = self._loader.load(file_bytes)
        logger.info("Görsel yüklendi: %s (%dx%d)", file_name, image.width, image.height)

        # 3. Segmentasyon
        started = time.perf_counter()
        detections = self._segmenter.segment(image.array)
        inference_time_ms = (time.perf_counter() - started) * 1000
        logger.info("Model %d tespit döndü (%.0f ms).", len(detections), inference_time_ms)

        # 4-5. Ölçüm ve domain'e ekleme
        result = AnalysisResult(image_width=image.width, image_height=image.height)
        masks: Dict[int, object] = {}

        for detection in detections:
            if not settings.accepts(detection.confidence):
                logger.warning(
                    "Güven skoru eşiğin altında, nesne elendi (%.2f < %.2f).",
                    detection.confidence,
                    settings.confidence_threshold,
                )
                continue

            try:
                object_class = ObjectClass(detection.class_id)
            except ValueError:
                logger.warning("Bilinmeyen sınıf indeksi atlandı: %s", detection.class_id)
                continue

            pixel_area = self._measurer.count_pixels(detection.mask, image.width, image.height)
            if pixel_area <= 0:
                logger.warning("Boş maske atlandı (sınıf: %s).", object_class.label)
                continue

            cell = Cell(
                id=len(result.cells) + 1,
                object_class=object_class,
                confidence=detection.confidence,
                bounding_box=detection.bounding_box,
                pixel_area=float(pixel_area),
            )
            if result.add_cell(cell, settings):
                masks[cell.id] = detection.mask

        if not result.cells:
            logger.error("Eşik sonrası hiçbir nesne kalmadı.")
            raise NoCellDetectedError("Görselde güven eşiğini geçen nesne bulunamadı.")

        for cell in result.edge_cells:
            logger.warning("Kenara değen nesne ölçüme katılmadı: %s #%d", cell.object_class.label, cell.id)
        if not result.valid_cells:
            logger.warning("Tüm nesneler kenara değiyor; metrik hesaplanmadı.")

        # 6. Görselleştirme
        overlay_items = [
            OverlayItem(
                mask=masks[cell.id],
                bounding_box=cell.bounding_box,
                label=f"#{cell.id}",  # Ayrıntılar (sınıf, skor, alan) arayüzdeki tabloda
                is_edge=result.is_edge(cell),
            )
            for cell in result.cells
        ]
        annotated = self._visualizer.draw(image.array, overlay_items)

        # 7. Metrikler, kayıt ve paketleme
        metrics = self._build_metrics(result, settings)
        saved = self._storage.save(file_name, annotated, metrics)
        logger.info("Sonuçlar kaydedildi: %s", saved.image_path)

        return AnalysisOutputDTO(
            annotated_image=annotated,
            objects=metrics,
            counts={oc.label: len(result.cells_of(oc)) for oc in ObjectClass},
            edge_count=len(result.edge_cells),
            average_area_um2={
                oc.label: result.calculate_average_area(settings, oc) for oc in ObjectClass
            },
            pixel_to_um_ratio=settings.pixel_to_um_ratio,
            saved_image_path=saved.image_path,
            saved_metrics_path=saved.metrics_path,
            inference_time_ms=inference_time_ms,
        )

    def _validate_file(self, file_name: str, file_bytes: bytes) -> None:
        extension = Path(file_name).suffix.lower()
        if extension not in self._allowed_extensions:
            allowed = ", ".join(sorted(self._allowed_extensions))
            raise InvalidImageError(
                f"Desteklenmeyen dosya uzantısı: '{extension or '(yok)'}'. İzin verilenler: {allowed}"
            )
        if not file_bytes:
            raise InvalidImageError("Dosya boş.")
        if len(file_bytes) > self._max_file_size_bytes:
            limit_mb = self._max_file_size_bytes / (1024 * 1024)
            raise InvalidImageError(f"Dosya boyutu {limit_mb:.0f} MB sınırını aşıyor.")

    @staticmethod
    def _build_metrics(
        result: AnalysisResult, settings: MeasurementSettings
    ) -> List[ObjectMetricDTO]:
        metrics = []
        for cell in result.cells:
            is_edge = result.is_edge(cell)
            metrics.append(
                ObjectMetricDTO(
                    id=cell.id,
                    object_class=cell.object_class.label,
                    confidence=round(cell.confidence, 4),
                    pixel_area=cell.pixel_area,
                    area_um2=None if is_edge else round(cell.get_physical_area(settings), 2),
                    is_edge=is_edge,
                )
            )
        return metrics
