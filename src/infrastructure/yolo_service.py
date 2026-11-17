"""
YOLOv8-seg (Ultralytics) tabanlı segmentasyon servisi.

    YoloSegmentationService -> ISegmentationService

Model, nesne başına sınıf, güven skoru, bounding box ve maske üretir.
Güven eşiği (%70) burada uygulanmaz: o bir domain kuralıdır. Model, eşiğin
altındaki tespitleri de döndürür ki use case bunları loglayabilsin.
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from ultralytics import YOLO

from src.application.dtos import Detection, ImageArray
from src.application.interfaces import ISegmentationService
from src.domain.entities import ObjectClass

logger = logging.getLogger(__name__)


class YoloSegmentationService(ISegmentationService):
    def __init__(
        self,
        weights_path: Path,
        min_confidence: float = 0.25,
        image_size: int = 640,
        device: Optional[str] = None,
    ):
        """
        weights_path   : Eğitilmiş .pt dosyası (config.WEIGHTS_PATH)
        min_confidence : Modelin döndüreceği en düşük skor. Domain eşiğinden (0.70)
                         düşük tutulur; aradaki tespitler use case'te loglanıp elenir.
        image_size     : Inference çözünürlüğü (eğitimdeki imgsz ile aynı olmalı)
        device         : None ise Ultralytics seçer; "cpu", "mps" (Apple Silicon), "0" (CUDA)
        """
        weights_path = Path(weights_path)
        if not weights_path.is_file():
            raise FileNotFoundError(
                f"Model ağırlık dosyası bulunamadı: {weights_path}. "
                "Eğitilmiş best_model.pt dosyasını weights/ klasörüne koyun."
            )

        self._model = YOLO(str(weights_path))
        self._min_confidence = min_confidence
        self._image_size = image_size
        self._device = device
        self._check_class_names(self._model.names)
        logger.info("YOLO modeli yüklendi: %s", weights_path.name)

    def segment(self, image: ImageArray) -> List[Detection]:
        height, width = image.shape[:2]

        # Katmanlar arası görüntü RGB'dir; Ultralytics numpy girdisini BGR bekler.
        bgr = cv2.cvtColor(np.asarray(image, dtype=np.uint8), cv2.COLOR_RGB2BGR)

        results = self._model.predict(
            source=bgr,
            conf=self._min_confidence,
            imgsz=self._image_size,
            retina_masks=True,  # Maskeler doğrudan orijinal çözünürlükte gelir (Kural 3)
            device=self._device,
            verbose=False,
        )
        result = results[0]

        if result.boxes is None or result.masks is None or len(result.boxes) == 0:
            return []

        classes = result.boxes.cls.cpu().numpy().astype(int)
        confidences = result.boxes.conf.cpu().numpy().astype(float)
        boxes = result.boxes.xyxy.cpu().numpy()
        masks = result.masks.data.cpu().numpy()

        detections = []
        for class_id, confidence, box, mask in zip(classes, confidences, boxes, masks):
            detections.append(
                Detection(
                    class_id=int(class_id),
                    confidence=float(confidence),
                    bounding_box=self._to_pixel_box(box, width, height),
                    mask=mask > 0.5,
                )
            )
        return detections

    @staticmethod
    def _to_pixel_box(box: np.ndarray, width: int, height: int) -> Tuple[int, int, int, int]:
        """Ondalıklı xyxy kutuyu görsel sınırları içinde kalan tam sayı piksellere çevirir."""
        x_min, y_min, x_max, y_max = (int(round(float(v))) for v in box)
        x_min = min(max(x_min, 0), width - 1)
        x_max = min(max(x_max, 0), width - 1)
        y_min = min(max(y_min, 0), height - 1)
        y_max = min(max(y_max, 0), height - 1)
        return x_min, y_min, max(x_min, x_max), max(y_min, y_max)

    @staticmethod
    def _check_class_names(names: Dict[int, str]) -> None:
        """Modelin sınıf adları ObjectClass ile uyuşmuyorsa uyarır (yanlış ağırlık dosyası vb.)."""
        expected = {oc.value: oc.label for oc in ObjectClass}
        actual = {int(k): str(v).lower() for k, v in dict(names).items()}
        if actual != expected:
            logger.warning(
                "Modelin sınıfları beklenenle uyuşmuyor. Beklenen: %s, modeldeki: %s",
                expected,
                actual,
            )
