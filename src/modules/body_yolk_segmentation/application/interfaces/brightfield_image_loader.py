"""Port: read one brightfield image file without changing its pixel values."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class IBrightfieldImageLoader(ABC):
    """Returns a uint8 (H, W) or (H, W, 3) array, or raises ``InvalidImageError``.

    Must never rescale bit depth, resize, crop, or drop an alpha channel silently.
    """

    @abstractmethod
    def load(self, path: str) -> Any:
        """Read ``path`` and return its pixels."""
