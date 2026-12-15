"""The validated Model 1 artifact that deployment must load, and nothing else."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple


@dataclass(frozen=True)
class ModelArtifactSpec:
    """Pinned identity and preprocessing of the deployed checkpoint.

    Every field is compared with the checkpoint file before it is used, so a
    different, retrained or modified checkpoint, or one with other preprocessing,
    is refused instead of silently changing results.
    """

    checkpoint_sha256: str
    run_id: str
    model_version: str
    preferred_model: str
    epoch: int
    config_fingerprint: str
    norm_mean: float
    norm_std: float
    pad_divisor: int = 16
    in_channels: int = 1
    out_channels: int = 3
    selection_metric: str = "val_fg_dice"
    model_name: str = "body_yolk_segmentation"
    allowed_devices: Tuple[str, ...] = ("cpu", "cuda")
