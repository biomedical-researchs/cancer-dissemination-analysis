"""Fine-tuning configuration, base-checkpoint compatibility and paired model comparison (stdlib only)."""

import dataclasses
import math

import pytest

from src.modules.body_yolk_segmentation.application.dtos.fine_tuning_config import FineTuningConfig
from src.modules.body_yolk_segmentation.application.dtos.training_config import TrainingConfig
from src.modules.body_yolk_segmentation.application.use_cases.compare_paired_models import (
    ComparePairedModelsUseCase,
)
from src.modules.body_yolk_segmentation.application.use_cases.verify_fine_tuning_compatibility import (
    VerifyFineTuningCompatibilityUseCase,
)
from src.modules.body_yolk_segmentation.domain.entities.body_yolk_segmentation_error import (
    BodyYolkSegmentationError,
)

SHA = "a" * 64
SPLITS = {"train": "t" * 64, "val": "v" * 64, "test": "x" * 64}


def _base_cfg(**kw) -> TrainingConfig:
    base = dict(dataset_version="model1_lateral_v1", split_version="v1.1-uncertain-pairs",
                norm_mean=193.6598, norm_std=53.7949)
    base.update(kw)
    return TrainingConfig(**base)


def _ft(**kw) -> FineTuningConfig:
    base = dict(base_run_id="unet2d_v1", base_checkpoint_sha256=SHA, base_epoch=33)
    base.update(kw)
    return FineTuningConfig(**base)


def _checkpoint(cfg: TrainingConfig, **kw) -> dict:
    ck = {"epoch": 33, "config": cfg.to_dict(), "config_fingerprint": cfg.fingerprint(),
          "selection_metric": "val_fg_dice", "dataset_version": cfg.dataset_version,
          "split_version": cfg.split_version, "dataset_tar_sha256": SHA, "split_file_sha256": dict(SPLITS),
          "test_split_used": False}
    ck.update(kw)
    return ck


def _verify(ck: dict, **kw):
    facts = dict(dataset_version="model1_lateral_v1", dataset_tar_sha256=SHA, split_version="v1.1-uncertain-pairs",
                 split_file_sha256=SPLITS, train_norm_mean=193.65981, train_norm_std=53.79488, expected_epoch=33)
    facts.update(kw)
    return VerifyFineTuningCompatibilityUseCase().execute(ck, **facts)


def test_fine_tuning_defaults_match_specification() -> None:
    ft = _ft()
    assert (ft.initial_learning_rate, ft.min_learning_rate, ft.max_additional_epochs) == (3e-5, 1e-7, 100)
    assert (ft.scheduler_factor, ft.scheduler_patience, ft.early_stopping_patience) == (0.5, 5, 25)
    assert (ft.scheduler_monitor, ft.scheduler_mode, ft.optimizer) == ("val_fg_dice", "max", "adamw_fresh")
    assert FineTuningConfig.from_dict(ft.to_dict()) == ft
    assert dataclasses.replace(ft, scheduler_patience=6).fingerprint() != ft.fingerprint()


@pytest.mark.parametrize("bad", [dict(base_checkpoint_sha256="abc"), dict(min_learning_rate=1e-3),
                                 dict(scheduler_factor=1.0), dict(scheduler_monitor="val_loss"),
                                 dict(early_stopping_patience=0), dict(base_epoch=0), dict(base_run_id="")])
def test_fine_tuning_config_rejects_invalid_values(bad: dict) -> None:
    with pytest.raises(BodyYolkSegmentationError):
        _ft(**bad)


def test_derived_config_changes_only_the_optimisation_schedule() -> None:
    base = _base_cfg(max_epochs=50, early_stopping_patience=10)
    derived = VerifyFineTuningCompatibilityUseCase.derive_training_config(base, _ft())
    assert VerifyFineTuningCompatibilityUseCase.changed_fields(base, derived) == [
        "early_stopping_patience", "learning_rate", "max_epochs"]
    assert (derived.learning_rate, derived.max_epochs, derived.early_stopping_patience) == (3e-5, 100, 25)
    for name in ("seed", "batch_size", "norm_mean", "norm_std", "unet_channels", "lambda_dice", "lambda_ce",
                 "dice_include_background", "flip_prob", "affine_prob", "pad_divisor", "weight_decay"):
        assert getattr(derived, name) == getattr(base, name)
    assert derived.fingerprint() != base.fingerprint()


def test_compatibility_clean() -> None:
    report = _verify(_checkpoint(_base_cfg()))
    assert report.is_compatible, report.violations
    assert {"config_fingerprint", "split_file_sha256", "dataset_tar_sha256", "norm_mean", "epoch"} <= set(report.checked)


@pytest.mark.parametrize("ck_kw,facts_kw,expected", [
    (dict(config_fingerprint="0" * 64), {}, "config_fingerprint"),
    (dict(dataset_tar_sha256="b" * 64), {}, "dataset archive"),
    (dict(split_file_sha256={**SPLITS, "val": "w" * 64}), {}, "split files"),
    (dict(split_version="v1"), {}, "split_version"),
    ({}, dict(split_version="v1"), "split_version"),
    ({}, dict(dataset_version="other"), "dataset_version"),
    ({}, dict(train_norm_mean=190.0), "norm_mean"),
    ({}, dict(expected_epoch=34), "epoch"),
    (dict(test_split_used=True), {}, "test split"),
    (dict(selection_metric="val_loss"), {}, "selection metric"),
])
def test_compatibility_detects_mismatches(ck_kw, facts_kw, expected) -> None:
    report = _verify(_checkpoint(_base_cfg(), **ck_kw), **facts_kw)
    assert not report.is_compatible
    assert any(expected in v for v in report.violations), report.violations


def test_compatibility_reports_missing_metadata() -> None:
    report = _verify({"model": {}})
    assert not report.is_compatible and "lacks" in report.violations[0]


def test_paired_comparison_statistics_and_determinism() -> None:
    base = {f"s{i}": 0.80 + 0.001 * i for i in range(20)}
    cand = {s: v + 0.01 for s, v in base.items()}
    cand["s0"] = base["s0"] - 0.02          # one image gets worse
    cand["s1"] = base["s1"]                 # one tie
    uc = ComparePairedModelsUseCase(n_bootstrap=500, seed=1)
    r = uc.execute(base, cand, "dice_yolk")
    assert (r.n, r.n_better, r.n_worse, r.n_tied) == (20, 18, 1, 1)
    assert r.mean_diff == pytest.approx((18 * 0.01 - 0.02) / 20)
    assert r.ci_low <= r.mean_diff <= r.ci_high and r.sufficient_n
    assert r.sign_test_p == pytest.approx(ComparePairedModelsUseCase.sign_test_p(18, 1)) and r.sign_test_p < 0.001
    assert uc.execute(base, cand, "dice_yolk") == r


def test_paired_comparison_drops_undefined_and_flags_small_groups() -> None:
    base = {"a": 0.9, "b": None, "c": 0.7}
    cand = {"a": 0.95, "b": 0.8, "c": float("nan")}
    r = ComparePairedModelsUseCase(min_n=5, n_bootstrap=200).execute(base, cand, "dice_yolk", "manual")
    assert r.n == 1 and not r.sufficient_n and math.isnan(r.ci_low) and "descriptive" in r.note
    empty = ComparePairedModelsUseCase(n_bootstrap=200).execute({"a": None}, {"a": None}, "dice_yolk")
    assert empty.n == 0 and math.isnan(empty.mean_diff)


def test_paired_comparison_refuses_unpaired_inputs() -> None:
    with pytest.raises(BodyYolkSegmentationError):
        ComparePairedModelsUseCase(n_bootstrap=200).execute({"a": 0.9}, {"b": 0.9}, "dice_yolk")


def test_sign_test_and_preference_rule() -> None:
    assert ComparePairedModelsUseCase.sign_test_p(0, 0) == 1.0
    assert ComparePairedModelsUseCase.sign_test_p(5, 5) == 1.0
    assert ComparePairedModelsUseCase.sign_test_p(10, 0) == pytest.approx(2 / 2 ** 10)
    prefer = ComparePairedModelsUseCase.prefer_candidate
    assert prefer(0.9269, 0.9300) and not prefer(0.9269, 0.9269) and not prefer(0.93, 0.92)
    assert not prefer(0.9269, 0.9275, min_improvement=0.001)
    assert not prefer(0.9269, float("nan")) and not prefer(float("nan"), 0.95)
