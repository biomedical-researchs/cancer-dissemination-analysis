"""
Projeye özgü hata türleri.

Tüm hatalar CellVisionBaseError'dan türer. Presentation katmanı bu sayede
"bizim" hatalarımızı tek bir except bloğunda yakalayıp kullanıcıya anlaşılır
bir mesaj gösterebilir; beklenmeyen hatalar ise ayrı ele alınır.
"""


class CellVisionBaseError(Exception):
    """Diğer tüm proje hatalarının atası."""


class InvalidImageError(CellVisionBaseError):
    """Yüklenen dosyanın uzantısı, boyutu veya içeriği kurallara uymuyorsa fırlatılır."""


class NoCellDetectedError(CellVisionBaseError):
    """Güven eşiği uygulandıktan sonra elde hiçbir nesne kalmazsa fırlatılır."""


class DimensionMismatchError(CellVisionBaseError):
    """Maske, görselle aynı boyuta ölçeklenemezse fırlatılır (Kural 3)."""


class DomainRuleViolationError(CellVisionBaseError):
    """Domain nesnelerinin kuralları ihlal edildiğinde fırlatılır (Kural 1, Kural 2)."""
