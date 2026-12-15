"""MONAI dictionary transforms for training (augmented) and evaluation (deterministic)."""

from __future__ import annotations

import math

import torch
from monai.transforms import (
    Compose,
    DivisiblePadd,
    EnsureTyped,
    NormalizeIntensityd,
    RandAdjustContrastd,
    RandAffined,
    RandFlipd,
    RandGaussianNoised,
    RandScaleIntensityd,
    RandShiftIntensityd,
)

from src.modules.body_yolk_segmentation.application.dtos.training_config import TrainingConfig

IMAGE, LABEL = "image", "label"


class SegmentationTransformFactory:
    """Input dict: ``image`` (1, H, W) uint8 0-255, ``label`` (1, H, W) uint8 {0, 1, 2}.

    Shared (train and eval): float32 -> (x - train_mean) / train_std -> symmetric
    zero padding (in normalised space) to a multiple of ``pad_divisor``.
    No resizing, so the aspect ratio is preserved.

    Train only:
        * spatial (image AND label, same random parameters): horizontal / vertical
          flips, small affine (rotation, isotropic-ish scale, translation) with
          bilinear interpolation for the image and NEAREST for the label;
        * intensity (image only): scale, shift, gamma, Gaussian noise.
    """

    def __init__(self, config: TrainingConfig) -> None:
        self._c = config

    def _base(self) -> list:
        c = self._c
        return [
            EnsureTyped(keys=[IMAGE, LABEL], data_type="tensor", dtype=torch.float32, track_meta=False),
            NormalizeIntensityd(keys=IMAGE, subtrahend=c.norm_mean, divisor=c.norm_std),
            DivisiblePadd(keys=[IMAGE, LABEL], k=c.pad_divisor, method="symmetric", mode="constant"),
        ]

    def build_eval(self) -> Compose:
        return Compose(self._base() + [EnsureTyped(keys=[IMAGE, LABEL], track_meta=False)])

    def build_train(self) -> Compose:
        c = self._c
        rad = math.radians(c.rotate_degrees)
        spatial = [
            RandFlipd(keys=[IMAGE, LABEL], prob=c.flip_prob, spatial_axis=1),  # anterior <-> posterior
            RandFlipd(keys=[IMAGE, LABEL], prob=c.flip_prob, spatial_axis=0),  # dorsal <-> ventral
            RandAffined(
                keys=[IMAGE, LABEL],
                prob=c.affine_prob,
                rotate_range=(rad,),
                scale_range=(c.scale_fraction, c.scale_fraction),
                translate_range=tuple(float(t) for t in c.translate_px),
                mode=("bilinear", "nearest"),
                padding_mode=("border", "zeros"),
            ),
        ]
        intensity = [
            RandScaleIntensityd(keys=IMAGE, factors=0.10, prob=c.intensity_prob),
            RandShiftIntensityd(keys=IMAGE, offsets=0.10, prob=c.intensity_prob),
            RandAdjustContrastd(keys=IMAGE, gamma=(0.8, 1.25), prob=c.intensity_prob),
            RandGaussianNoised(keys=IMAGE, prob=c.noise_prob, mean=0.0, std=0.05),
        ]
        return Compose(self._base() + spatial + intensity + [EnsureTyped(keys=[IMAGE, LABEL], track_meta=False)])
