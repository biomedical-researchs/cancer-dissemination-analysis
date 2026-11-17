"""
Domain varlıkları ve kuralları.

Bu dosya hiçbir dış kütüphaneye bağımlı değildir (numpy, cv2, ultralytics yok).
Kurallar:
    Kural 1 (Güven Skoru): Güven skoru eşiğin (varsayılan 0.70) altındaki nesneler domain'e giremez.
    Kural 2 (Pozitif Değerler): Alan ve piksel referans katsayısı 0'dan büyük olmalıdır.
    Kural 3 (Boyut Uyumu): Maske ile görselin boyutları aynı olmalıdır.
    Kural 4 (Edge Clipping): Görsel sınırına değen nesneler işaretlenir ama ölçülmez.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional, Tuple

from src.domain.exceptions import DimensionMismatchError, DomainRuleViolationError


class ObjectClass(Enum):
    """Modelin tanıdığı nesne sınıfları. Değerler YOLO sınıf indeksleriyle eşleşir."""

    EMBRYO = 0
    CELL = 1

    @property
    def label(self) -> str:
        """Arayüzde ve çıktı dosyalarında kullanılacak kısa ad ("embryo", "cell")."""
        return self.name.lower()


@dataclass(frozen=True)
class MeasurementSettings:
    """
    Ölçüm için kullanılacak referans değerleri tutan Value Object.
    frozen=True olduğu için çalışma sırasında değiştirilemez.
    """

    pixel_to_um_ratio: float  # 1 pikselin kaç mikrometreye denk geldiği
    confidence_threshold: float = 0.70  # Minimum YOLO güven skoru (config.py ile aynı)

    def __post_init__(self):
        # Kural 2
        if self.pixel_to_um_ratio <= 0:
            raise DomainRuleViolationError(
                "Fiziksel kural ihlali: Piksel dönüşüm oranı 0 veya negatif olamaz."
            )
        # Kural 1
        if not (0.0 < self.confidence_threshold <= 1.0):
            raise DomainRuleViolationError("Güven eşiği 0 ile 1 arasında olmalıdır.")

    def accepts(self, confidence: float) -> bool:
        """Kural 1: Güven skoru eşiğe eşit veya üstündeyse nesne kabul edilir."""
        return confidence >= self.confidence_threshold


@dataclass
class Cell:
    """
    Tespit edilen her bir nesneyi (embriyo veya hücre) temsil eden Entity.

    bounding_box hücrenin gerçek sınırı değil, maskeyi saran en küçük dikdörtgendir.
    Sadece kenar kontrolü (Kural 4) için kullanılır. Gerçek şekil maskededir ve
    maske infrastructure katmanında kalır; domain sadece maskedeki piksel sayısını bilir.
    """

    id: int
    object_class: ObjectClass
    confidence: float
    bounding_box: Tuple[int, int, int, int]  # x_min, y_min, x_max, y_max
    pixel_area: float  # Maskenin içindeki piksel sayısı

    def __post_init__(self):
        # Kural 1: skor anlamlı bir aralıkta olmalı
        if not (0.0 <= self.confidence <= 1.0):
            raise DomainRuleViolationError("Güven skoru 0 ile 1 arasında olmalıdır.")
        # Kural 2
        if self.pixel_area <= 0:
            raise DomainRuleViolationError("Fiziksel kural ihlali: Alan 0 veya negatif olamaz.")

        x_min, y_min, x_max, y_max = self.bounding_box
        if x_min > x_max or y_min > y_max:
            raise DomainRuleViolationError("Bounding box koordinatları geçersiz (min > max).")

    def is_touching_edge(self, image_width: int, image_height: int) -> bool:
        """
        Kural 4 (Edge Clipping): Kutu, görselin sınırlarından (0 veya boyut - 1)
        herhangi birine değiyorsa nesnenin tamamı mikroskoba girmemiştir.
        Piksel indeksleri 0'dan başladığı için sağ/alt sınır boyut - 1'dir.
        """
        x_min, y_min, x_max, y_max = self.bounding_box
        return (
            x_min <= 0
            or y_min <= 0
            or x_max >= image_width - 1
            or y_max >= image_height - 1
        )

    def get_physical_area(self, settings: MeasurementSettings) -> float:
        """
        Piksel alanını µm² cinsine çevirir. Dönüşüm dış servislere bırakılmaz.
        Alan olduğu için oranın karesi alınır: 1 px = X µm ise 1 px² = X² µm².
        """
        return self.pixel_area * (settings.pixel_to_um_ratio ** 2)


@dataclass
class AnalysisResult:
    """
    Bir görseldeki tüm nesneleri barındıran Aggregate Root.
    Nesneler yalnızca add_cell üzerinden eklenir; böylece Kural 1 atlanamaz.
    """

    image_width: int
    image_height: int
    cells: List[Cell] = field(default_factory=list)

    def __post_init__(self):
        if self.image_width <= 0 or self.image_height <= 0:
            raise DomainRuleViolationError("Görsel boyutları 0'dan büyük olmalıdır.")

    def add_cell(self, cell: Cell, settings: MeasurementSettings) -> bool:
        """
        Kural 1: Eşiğin altında kalan nesneler domain'e giremez.
        Nesne eklendiyse True, reddedildiyse False döner (çağıran taraf loglayabilsin diye).
        """
        if not settings.accepts(cell.confidence):
            return False
        self.cells.append(cell)
        return True

    def is_edge(self, cell: Cell) -> bool:
        return cell.is_touching_edge(self.image_width, self.image_height)

    @property
    def valid_cells(self) -> List[Cell]:
        """İstatistiklere dahil edilecek, sınıra değmeyen tam nesneler."""
        return [cell for cell in self.cells if not self.is_edge(cell)]

    @property
    def edge_cells(self) -> List[Cell]:
        """Ekranda çizilecek ama ölçüme katılmayacak kesik nesneler."""
        return [cell for cell in self.cells if self.is_edge(cell)]

    def cells_of(self, object_class: ObjectClass) -> List[Cell]:
        """Embriyo ve hücre istatistikleri karıştırılmaz; sınıf bazında geçerli nesneler."""
        return [cell for cell in self.valid_cells if cell.object_class == object_class]

    def calculate_average_area(
        self,
        settings: MeasurementSettings,
        object_class: Optional[ObjectClass] = None,
    ) -> float:
        """
        Ortalama alan (µm²) sadece geçerli (tam) nesneler üzerinden hesaplanır.
        object_class verilirse sadece o sınıfın ortalaması döner.
        Hesaplanacak nesne yoksa 0.0 döner.
        """
        cells = self.valid_cells if object_class is None else self.cells_of(object_class)
        if not cells:
            return 0.0
        total_area = sum(cell.get_physical_area(settings) for cell in cells)
        return total_area / len(cells)


def ensure_same_dimensions(
    mask_width: int, mask_height: int, image_width: int, image_height: int
) -> None:
    """
    Kural 3: Maske ile görselin boyutları aynı olmalıdır.
    Infrastructure katmanı maskeyi ölçekledikten sonra bu kontrolü çağırır;
    ölçekleme başarısız olduysa boyutlar tutmaz ve hata fırlatılır.
    """
    if (mask_width, mask_height) != (image_width, image_height):
        raise DimensionMismatchError(
            f"Maske boyutu ({mask_width}x{mask_height}) görsel boyutuyla "
            f"({image_width}x{image_height}) eşleşmiyor."
        )
