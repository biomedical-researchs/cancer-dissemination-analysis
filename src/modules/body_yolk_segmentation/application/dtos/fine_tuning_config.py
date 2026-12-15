"""Settings of one controlled fine-tuning run that starts from an existing Model 1 checkpoint."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, fields

from src.modules.body_yolk_segmentation.domain.entities.body_yolk_segmentation_error import (
    BodyYolkSegmentationError,
)


@dataclass(frozen=True)
class FineTuningConfig:
    """What changes relative to the base run, and where the base weights come from.

    Only the optimisation schedule may differ from the base run's ``TrainingConfig``:
    ``initial_learning_rate`` replaces ``learning_rate``, ``max_additional_epochs``
    replaces ``max_epochs`` (epochs are counted from 1 in the new run directory) and
    ``early_stopping_patience`` replaces the base patience. Architecture, loss,
    seed, normalisation, padding and augmentation stay those of the base run
    (enforced by ``VerifyFineTuningCompatibilityUseCase.derive_training_config``).

    The optimiser is always a fresh AdamW (no optimiser state is taken over from
    the base run). ``ReduceLROnPlateau`` monitors the validation foreground Dice
    (mode ``max``); ``scheduler_threshold`` is absolute so that "improvement" means
    the same for the scheduler and for early stopping (``min_delta`` of the base
    config).

    ``min_improvement_over_base``: the fine-tuned model replaces the base model as
    the preferred checkpoint only if its validation foreground Dice exceeds the
    base model's by more than this value, both measured with the same inference
    path on the same validation images.
    """

    base_run_id: str
    base_checkpoint_sha256: str
    base_epoch: int
    initial_learning_rate: float = 3e-5
    min_learning_rate: float = 1e-7
    max_additional_epochs: int = 100
    early_stopping_patience: int = 25
    scheduler: str = "reduce_lr_on_plateau"
    scheduler_monitor: str = "val_fg_dice"
    scheduler_mode: str = "max"
    scheduler_factor: float = 0.5
    scheduler_patience: int = 5
    scheduler_threshold: float = 0.0
    scheduler_threshold_mode: str = "abs"
    scheduler_cooldown: int = 0
    optimizer: str = "adamw_fresh"
    min_improvement_over_base: float = 0.0

    def __post_init__(self) -> None:
        problems = []
        if not self.base_run_id:
            problems.append("base_run_id is required")
        if len(self.base_checkpoint_sha256) != 64:
            problems.append("base_checkpoint_sha256 must be a 64-character SHA-256 hex digest")
        if self.base_epoch < 1:
            problems.append("base_epoch must be >= 1")
        if not 0 < self.min_learning_rate <= self.initial_learning_rate:
            problems.append("need 0 < min_learning_rate <= initial_learning_rate")
        if self.max_additional_epochs < 1:
            problems.append("max_additional_epochs must be >= 1")
        if self.early_stopping_patience < 1:
            problems.append("early_stopping_patience must be >= 1")
        if self.scheduler != "reduce_lr_on_plateau":
            problems.append("only scheduler='reduce_lr_on_plateau' is supported")
        if self.scheduler_monitor != "val_fg_dice" or self.scheduler_mode != "max":
            problems.append("the scheduler must monitor val_fg_dice in mode 'max' (the selection metric)")
        if not 0 < self.scheduler_factor < 1:
            problems.append("scheduler_factor must be in (0, 1)")
        if self.scheduler_patience < 0 or self.scheduler_cooldown < 0:
            problems.append("scheduler_patience and scheduler_cooldown must be >= 0")
        if self.scheduler_threshold < 0 or self.scheduler_threshold_mode not in ("abs", "rel"):
            problems.append("scheduler_threshold must be >= 0 and scheduler_threshold_mode 'abs' or 'rel'")
        if self.optimizer != "adamw_fresh":
            problems.append("only optimizer='adamw_fresh' is supported")
        if self.min_improvement_over_base < 0:
            problems.append("min_improvement_over_base must be >= 0")
        if problems:
            raise BodyYolkSegmentationError("invalid FineTuningConfig: " + "; ".join(problems))

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "FineTuningConfig":
        unknown = set(data) - {f.name for f in fields(cls)}
        if unknown:
            raise BodyYolkSegmentationError(f"unknown FineTuningConfig fields: {sorted(unknown)}")
        return cls(**data)

    def fingerprint(self) -> str:
        """SHA-256 of the full fine-tuning configuration (stable key order)."""
        payload = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()
