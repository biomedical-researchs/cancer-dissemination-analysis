"""
Application katmanının ihtiyaç duyduğu servislerin arayüzleri.

Application katmanı sadece bu soyut sınıfları bilir. Gerçek implementasyonlar
Infrastructure katmanındadır ve uygulama başlarken main.py tarafından
Use Case'e enjekte edilir (Dependency Injection). Testlerde bunların yerine
mock sınıflar verilir.
"""

from abc import ABC, abstractmethod
from typing import List

from src.application.dtos import (
    Detection,
    ImageArray,
    LoadedImage,
    MaskArray,
    ObjectMetricDTO,
    OverlayItem,
    SavedPaths,
)


class IImageLoader(ABC):
    """Ham baytları decode edip 3 kanallı görüntüye çevirir. (cv2_service.py)"""

    @abstractmethod
    def load(self, data: bytes) -> LoadedImage:
        """
        1, 2 veya 4 kanallı görüntüleri 3 kanala (RGB) çevirir.
        Dosya decode edilemezse InvalidImageError fırlatır.
        """


class ISegmentationService(ABC):
    """Nesne tespiti ve maske üretimi. (yolo_service.py)"""

    @abstractmethod
    def segment(self, image: ImageArray) -> List[Detection]:
        """
        Görseldeki tüm tespitleri döner. Eşik filtrelemesi burada yapılmaz,
        domain kuralıdır. Maskeler orijinal görsel çözünürlüğünde olmalıdır.
        """


class IMeasurementService(ABC):
    """Maskedeki piksel sayısını hesaplar. (cv2_service.py)"""

    @abstractmethod
    def count_pixels(self, mask: MaskArray, image_width: int, image_height: int) -> int:
        """
        Maske görselle aynı boyutta değilse önce ölçekler, ardından Kural 3
        kontrolü için ensure_same_dimensions çağrılır. Ölçekleme başarısız olursa
        DimensionMismatchError fırlatır. Fiziksel birime (µm²) dönüşüm burada yapılmaz.
        """


class IVisualizationService(ABC):
    """Maskeleri ve kutuları görselin üzerine çizer. (cv2_service.py)"""

    @abstractmethod
    def draw(self, image: ImageArray, items: List[OverlayItem]) -> ImageArray:
        """Geçerli nesneleri yeşil, kenara değenleri kırmızı çizip yeni bir görsel döner."""


class IResultStorage(ABC):
    """İşlenmiş görseli ve metrikleri data/test_results klasörüne kaydeder. (cv2_service.py)"""

    @abstractmethod
    def save(
        self,
        source_name: str,
        annotated_image: ImageArray,
        metrics: List[ObjectMetricDTO],
    ) -> SavedPaths:
        """Görseli ve metrik CSV'sini kaydedip dosya yollarını döner."""
