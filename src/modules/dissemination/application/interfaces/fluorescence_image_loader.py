"""Port: read one fluorescence image without resizing it."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class IFluorescenceImageLoader(ABC):
    """Returns a 2-D intensity array of the selected channel; raises ``InvalidImageError``."""

    @abstractmethod
    def load(self, path: str, channel: str) -> Any:
        """Read ``path``; ``channel`` selects red / green / blue from colour files."""
