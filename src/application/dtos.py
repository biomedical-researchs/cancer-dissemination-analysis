"""
Katmanlar arasında veri taşıyan nesneler (DTO). Kural içermezler.

Application katmanı numpy'ye bağımlı olmamalıdır. Bu yüzden görüntü ve maske
matrisleri için ImageArray / MaskArray takma adları kullanılır. Çalışma
zamanında bunlar Infrastructure katmanının ürettiği numpy dizileridir;
Application katmanı bu dizilerin içine bakmaz, sadece bir servisten alıp
diğerine iletir.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ImageArray = Any  # numpy.ndarray, şekil (H, W, 3), RGB
MaskArray = Any  # numpy.ndarray, şekil (H, W), bool veya 0/1


@dataclass(frozen=True)
class LoadedImage:
    """IImageLoader'ın döndüğü, 3 kanala çevrilmiş görüntü."""

    array: ImageArray
    width: int
    height: int


@dataclass(frozen=True)
class Detection:
    """ISegmentationService'in her tespit için döndüğü ham sonuç."""

    class_id: int  # YOLO sınıf indeksi, ObjectClass değerleriyle eşleşir
    confidence: float
    bounding_box: Tuple[int, int, int, int]  # x_min, y_min, x_max, y_max
    mask: MaskArray  # Orijinal görsel çözünürlüğünde maske


@dataclass(frozen=True)
class OverlayItem:
    """IVisualizationService'e çizilmesi için verilen tek bir nesne."""

    mask: MaskArray
    bounding_box: Tuple[int, int, int, int]
    label: str  # Örn: "#3" (tablodaki id ile eşleşir)
    is_edge: bool  # True ise kırmızı, False ise yeşil çizilir


@dataclass(frozen=True)
class ObjectMetricDTO:
    """Tek bir nesnenin arayüzde tabloya basılacak bilgileri."""

    id: int
    object_class: str  # "embryo" | "cell"
    confidence: float
    pixel_area: float
    area_um2: Optional[float]  # Kenara değen nesnelerde None
    is_edge: bool


@dataclass(frozen=True)
class SavedPaths:
    """IResultStorage'ın kaydettiği dosyaların yolları."""

    image_path: Path
    metrics_path: Path


@dataclass(frozen=True)
class AnalysisOutputDTO:
    """Use Case'in Presentation katmanına döndüğü tek paket."""

    annotated_image: ImageArray  # İşaretlenmiş görsel (RGB)
    objects: List[ObjectMetricDTO]  # Nesne bazlı tablo
    counts: Dict[str, int]  # Sınıf bazında geçerli nesne sayısı
    edge_count: int  # Kenara değen (ölçülmeyen) nesne sayısı
    average_area_um2: Dict[str, float]  # Sınıf bazında ortalama alan
    pixel_to_um_ratio: float  # Kullanılan kalibrasyon değeri
    saved_image_path: Path  # test_results içindeki görsel
    saved_metrics_path: Path  # test_results içindeki CSV
    inference_time_ms: float  # Model çalışma süresi
