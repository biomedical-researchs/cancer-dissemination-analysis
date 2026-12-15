"""Early-stopping bookkeeping on a metric that should increase."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Optional

from src.modules.body_yolk_segmentation.domain.entities.body_yolk_segmentation_error import (
    BodyYolkSegmentationError,
)


@dataclass
class EarlyStoppingState:
    """Tracks the best value of a maximised validation metric.

    ``update`` returns True when the epoch improved on the best value by more than
    ``min_delta``; training should stop once ``epochs_without_improvement`` reaches
    ``patience``. The state is a plain dataclass so it can be stored in a
    checkpoint and restored after a disconnect.
    """

    patience: int
    min_delta: float = 0.0
    best_value: Optional[float] = None
    best_epoch: Optional[int] = None
    epochs_without_improvement: int = 0

    def __post_init__(self) -> None:
        if self.patience < 1:
            raise BodyYolkSegmentationError(f"patience must be >= 1, got {self.patience}")

    def update(self, value: float, epoch: int) -> bool:
        if value is None or math.isnan(value):
            raise BodyYolkSegmentationError(f"selection metric is undefined at epoch {epoch}")
        if self.best_value is None or value > self.best_value + self.min_delta:
            self.best_value, self.best_epoch, self.epochs_without_improvement = float(value), int(epoch), 0
            return True
        self.epochs_without_improvement += 1
        return False

    @property
    def should_stop(self) -> bool:
        return self.epochs_without_improvement >= self.patience

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "EarlyStoppingState":
        return cls(**data)
