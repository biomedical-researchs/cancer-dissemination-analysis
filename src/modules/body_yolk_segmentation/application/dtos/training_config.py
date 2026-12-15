"""Hyper-parameters and data settings of one Model 1 training run."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, fields
from typing import Tuple

from src.modules.body_yolk_segmentation.domain.entities.body_yolk_segmentation_error import (
    BodyYolkSegmentationError,
)


@dataclass(frozen=True)
class TrainingConfig:
    """Everything that defines a training run; stored in every checkpoint.

    ``fingerprint`` hashes the fields that change the optimisation problem, so a
    run directory can only be resumed with the configuration it was started with.
    Normalisation statistics must come from the TRAIN split only.
    """

    dataset_version: str
    split_version: str
    norm_mean: float
    norm_std: float
    seed: int = 20261214
    max_epochs: int = 50
    batch_size: int = 4
    learning_rate: float = 1e-4
    weight_decay: float = 1e-5
    early_stopping_patience: int = 10
    early_stopping_min_delta: float = 0.0
    use_amp: bool = True
    pad_divisor: int = 16
    in_channels: int = 1
    out_channels: int = 3
    unet_channels: Tuple[int, ...] = (16, 32, 64, 128, 256)
    unet_strides: Tuple[int, ...] = (2, 2, 2, 2)
    unet_num_res_units: int = 2
    unet_norm: str = "instance"
    unet_dropout: float = 0.0
    dice_include_background: bool = False
    lambda_dice: float = 1.0
    lambda_ce: float = 1.0
    flip_prob: float = 0.5
    affine_prob: float = 0.3
    rotate_degrees: float = 5.0
    scale_fraction: float = 0.10
    translate_px: Tuple[int, int] = (10, 40)
    intensity_prob: float = 0.3
    noise_prob: float = 0.15
    selection_metric: str = "val_fg_dice"

    def __post_init__(self) -> None:
        problems = []
        if self.norm_std <= 0:
            problems.append("norm_std must be > 0")
        if self.batch_size < 1 or self.max_epochs < 1:
            problems.append("batch_size and max_epochs must be >= 1")
        if self.learning_rate <= 0:
            problems.append("learning_rate must be > 0")
        if self.early_stopping_patience < 1:
            problems.append("early_stopping_patience must be >= 1")
        if self.in_channels != 1 or self.out_channels != 3:
            problems.append("Model 1 is defined as 1 input channel -> 3 output classes")
        if len(self.unet_channels) != len(self.unet_strides) + 1:
            problems.append("unet_channels must have exactly one more entry than unet_strides")
        down = 1
        for s in self.unet_strides:
            down *= s
        if self.pad_divisor % down:
            problems.append(f"pad_divisor {self.pad_divisor} must be a multiple of the total stride {down}")
        if self.selection_metric != "val_fg_dice":
            problems.append("selection_metric must be 'val_fg_dice'")
        if problems:
            raise BodyYolkSegmentationError("invalid TrainingConfig: " + "; ".join(problems))

    def to_dict(self) -> dict:
        data = asdict(self)
        for key, value in data.items():
            if isinstance(value, tuple):
                data[key] = list(value)
        return data

    @classmethod
    def from_dict(cls, data: dict) -> "TrainingConfig":
        known = {f.name for f in fields(cls)}
        unknown = set(data) - known
        if unknown:
            raise BodyYolkSegmentationError(f"unknown TrainingConfig fields: {sorted(unknown)}")
        kwargs = {k: tuple(v) if isinstance(v, list) else v for k, v in data.items()}
        return cls(**kwargs)

    def fingerprint(self) -> str:
        """SHA-256 of the full configuration (stable key order)."""
        payload = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()
