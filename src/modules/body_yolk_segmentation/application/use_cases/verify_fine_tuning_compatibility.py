"""Checks that a base Model 1 checkpoint matches the data it is about to be fine-tuned on."""

from __future__ import annotations

import dataclasses
import math
from typing import Dict, List, Mapping, Optional

from src.modules.body_yolk_segmentation.application.dtos.compatibility_report import CompatibilityReport
from src.modules.body_yolk_segmentation.application.dtos.fine_tuning_config import FineTuningConfig
from src.modules.body_yolk_segmentation.application.dtos.training_config import TrainingConfig
from src.modules.body_yolk_segmentation.domain.entities.body_yolk_segmentation_error import (
    BodyYolkSegmentationError,
)


class VerifyFineTuningCompatibilityUseCase:
    """Compares the metadata stored in a ``best.pt`` with the facts of the current run.

    Nothing is modified. Each mismatch is reported as a violation:
        * the stored configuration reproduces the stored fingerprint;
        * selection metric, dataset version, dataset archive checksum, split
          version and split-file checksums are identical;
        * the train-only normalisation recomputed now equals the one the base
          model was trained with;
        * the checkpoint is the expected epoch and never used the test split.

    ``derive_training_config`` builds the fine-tuning ``TrainingConfig`` and
    guarantees that only the optimisation schedule differs from the base run.
    """

    ALLOWED_CHANGES = frozenset({"learning_rate", "max_epochs", "early_stopping_patience"})

    def __init__(self, norm_tolerance: float = 1e-3) -> None:
        self._norm_tolerance = norm_tolerance

    @staticmethod
    def base_config(checkpoint: Mapping) -> TrainingConfig:
        if "config" not in checkpoint:
            raise BodyYolkSegmentationError("checkpoint has no stored TrainingConfig")
        return TrainingConfig.from_dict(dict(checkpoint["config"]))

    def execute(self, checkpoint: Mapping, *, dataset_version: str, dataset_tar_sha256: str, split_version: str,
                split_file_sha256: Mapping[str, str], train_norm_mean: float, train_norm_std: float,
                expected_epoch: Optional[int] = None) -> CompatibilityReport:
        checked: List[str] = []
        violations: List[str] = []

        def check(name: str, ok: bool, message: str) -> None:
            checked.append(name)
            if not ok:
                violations.append(message)

        missing = [k for k in ("config", "config_fingerprint", "epoch") if k not in checkpoint]
        check("required_keys", not missing, f"checkpoint lacks {missing}")
        if missing:
            return CompatibilityReport(checked, violations)
        cfg = self.base_config(checkpoint)
        check("config_fingerprint", cfg.fingerprint() == checkpoint["config_fingerprint"],
              "stored config does not reproduce the stored config_fingerprint")
        check("selection_metric", checkpoint.get("selection_metric", cfg.selection_metric) == "val_fg_dice",
              f"selection metric {checkpoint.get('selection_metric')!r} != 'val_fg_dice'")
        for name, want in (("dataset_version", dataset_version), ("split_version", split_version)):
            got_cfg = getattr(cfg, name)
            got_top = checkpoint.get(name, got_cfg)
            check(name, got_cfg == want and got_top == want,
                  f"{name}: checkpoint {got_top!r} / config {got_cfg!r} != current {want!r}")
        check("dataset_tar_sha256", checkpoint.get("dataset_tar_sha256") == dataset_tar_sha256,
              f"dataset archive differs: checkpoint {checkpoint.get('dataset_tar_sha256')} != {dataset_tar_sha256}")
        stored_splits: Dict[str, str] = dict(checkpoint.get("split_file_sha256") or {})
        check("split_file_sha256", stored_splits == dict(split_file_sha256),
              f"split files differ: checkpoint {stored_splits} != current {dict(split_file_sha256)}")
        for name, got, want in (("norm_mean", train_norm_mean, cfg.norm_mean), ("norm_std", train_norm_std, cfg.norm_std)):
            check(name, math.isfinite(got) and abs(got - want) <= self._norm_tolerance,
                  f"train-only {name} {got:.4f} != {want:.4f} used by the base model")
        if expected_epoch is not None:
            check("epoch", int(checkpoint["epoch"]) == int(expected_epoch),
                  f"checkpoint epoch {checkpoint['epoch']} != expected {expected_epoch}")
        check("test_split_unused", checkpoint.get("test_split_used", False) is False,
              "base checkpoint records that the test split was used")
        return CompatibilityReport(checked, violations)

    @classmethod
    def changed_fields(cls, a: TrainingConfig, b: TrainingConfig) -> List[str]:
        return sorted(f.name for f in dataclasses.fields(a) if getattr(a, f.name) != getattr(b, f.name))

    @classmethod
    def derive_training_config(cls, base: TrainingConfig, fine_tuning: FineTuningConfig) -> TrainingConfig:
        derived = dataclasses.replace(base, learning_rate=fine_tuning.initial_learning_rate,
                                      max_epochs=fine_tuning.max_additional_epochs,
                                      early_stopping_patience=fine_tuning.early_stopping_patience)
        extra = set(cls.changed_fields(base, derived)) - cls.ALLOWED_CHANGES
        if extra:  # defensive: replace() above can only touch the allowed fields
            raise BodyYolkSegmentationError(f"fine-tuning may not change {sorted(extra)}")
        return derived
