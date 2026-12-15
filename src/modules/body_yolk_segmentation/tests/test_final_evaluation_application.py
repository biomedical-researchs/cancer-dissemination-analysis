"""Final evaluation: cluster-aware summaries and locked-selection verification (stdlib only)."""

import math

import pytest

from src.modules.body_yolk_segmentation.application.use_cases.summarize_clustered_metric import (
    SummarizeClusteredMetricUseCase,
)
from src.modules.body_yolk_segmentation.application.use_cases.verify_locked_selection import (
    VerifyLockedSelectionUseCase,
)
from src.modules.body_yolk_segmentation.domain.entities.body_yolk_segmentation_error import (
    BodyYolkSegmentationError,
)

SHA = "c" * 64
PATH = "/drive/runs/v1_ft-v2/best.pt"


def _clustered(n_clusters=8, per=10, spread=0.05):
    values, clusters = {}, {}
    for c in range(n_clusters):
        offset = (c - n_clusters / 2) * spread          # strong between-experiment differences
        for i in range(per):
            s = f"e{c}_i{i}"
            values[s], clusters[s] = 0.85 + offset + 0.001 * i, f"E{c}"
    return values, clusters


def test_descriptive_statistics() -> None:
    vals = {f"s{i}": float(i) for i in range(1, 12)}
    r = SummarizeClusteredMetricUseCase(n_bootstrap=200, min_clusters=2).execute(
        vals, {s: s for s in vals}, "dice", "yolk")
    assert (r.n, r.mean, r.median, r.minimum, r.maximum) == (11, 6.0, 6.0, 1.0, 11.0)
    assert (r.q1, r.q3) == (3.5, 8.5)
    assert r.sd == pytest.approx(3.3166, abs=1e-4)


def test_cluster_bootstrap_is_wider_than_image_bootstrap_for_clustered_data() -> None:
    values, clusters = _clustered()
    cl = SummarizeClusteredMetricUseCase(n_bootstrap=1000, min_clusters=5).execute(values, clusters, "dice", "yolk")
    img = SummarizeClusteredMetricUseCase(n_bootstrap=1000, min_clusters=5).execute(
        values, {s: s for s in values}, "dice", "yolk")
    assert cl.ci_method == "cluster_bootstrap" and cl.n_clusters == 8 and img.n_clusters == 80
    assert cl.ci_low <= cl.mean <= cl.ci_high
    assert (cl.ci_high - cl.ci_low) > 2 * (img.ci_high - img.ci_low)


def test_few_clusters_fall_back_to_image_bootstrap_with_warning() -> None:
    values, clusters = _clustered(n_clusters=3)
    r = SummarizeClusteredMetricUseCase(n_bootstrap=300, min_clusters=5).execute(values, clusters, "dice", median_ci=True)
    assert r.ci_method == "image_bootstrap" and "ignores clustering" in r.note
    assert r.median_ci_low <= r.median <= r.median_ci_high


def test_small_groups_undefined_values_and_determinism() -> None:
    uc = SummarizeClusteredMetricUseCase(n_bootstrap=300, min_n=10)
    small = uc.execute({"a": 0.9, "b": None, "c": float("nan"), "d": 0.7}, {k: "E" for k in "abcd"}, "hd95")
    assert (small.n, small.n_undefined, small.ci_method) == (2, 2, "none") and math.isnan(small.ci_low)
    empty = uc.execute({"a": None}, {"a": "E"}, "hd95")
    assert empty.n == 0 and math.isnan(empty.mean)
    values, clusters = _clustered()
    assert uc.execute(values, clusters, "dice", median_ci=True) == uc.execute(values, clusters, "dice", median_ci=True)
    with pytest.raises(BodyYolkSegmentationError):
        uc.execute({"a": 0.9}, {}, "dice")


def test_blank_cluster_labels_count_as_separate_images() -> None:
    vals = {f"s{i}": 0.8 + 0.01 * i for i in range(12)}
    r = SummarizeClusteredMetricUseCase(n_bootstrap=200).execute(vals, {s: "" for s in vals}, "dice")
    assert r.n_clusters == 12 and r.ci_method == "cluster_bootstrap"


def _preferred(**kw):
    p = {"preferred_model": "V2", "preferred_checkpoint": PATH, "preferred_checkpoint_sha256": SHA,
         "val_fg_dice": {"V1": 0.926988, "V2": 0.928182}, "val_dice_yolk": {"V1": 0.889427, "V2": 0.891750}}
    p.update(kw)
    return p


def _verify(preferred, **kw):
    args = dict(checkpoint_path=PATH, checkpoint_sha256=SHA,
                checkpoint={"run_id": "v1_ft-v2", "test_split_used": False, "selection_metric": "val_fg_dice"},
                base_run_id="v1", candidate_run_id="v1_ft-v2", expected_model="V2",
                expected_val={"val_fg_dice": {"V1": 0.926988, "V2": 0.928182}})
    args.update(kw)
    return VerifyLockedSelectionUseCase().execute(preferred, **args)


def test_locked_selection_clean() -> None:
    r = _verify(_preferred())
    assert r.is_compatible, r.violations


@pytest.mark.parametrize("pref_kw,kw,expected", [
    ({}, dict(checkpoint_sha256="d" * 64), "sha256"),
    ({}, dict(checkpoint_path="/drive/runs/v1/best.pt"), "path"),
    ({}, dict(checkpoint={"run_id": "v1", "test_split_used": False}), "run_id"),
    ({}, dict(checkpoint={"run_id": "v1_ft-v2", "test_split_used": True}), "test split"),
    ({}, dict(expected_model="V1"), "expected"),
    (dict(val_fg_dice={"V1": 0.93, "V2": 0.928182}), dict(expected_val=None), "implies V1"),
    ({}, dict(min_improvement=0.01), "implies V1"),
    (dict(preferred_model="V3"), dict(expected_model=None), "not V1 or V2"),
    ({}, dict(expected_val={"val_fg_dice": {"V2": 0.93}}), "recorded val_fg_dice V2"),
])
def test_locked_selection_detects_violations(pref_kw, kw, expected) -> None:
    r = _verify(_preferred(**pref_kw), **kw)
    assert not r.is_compatible
    assert any(expected in v for v in r.violations), r.violations


def test_locked_selection_v1_preferred_uses_base_run() -> None:
    p = _preferred(preferred_model="V1", val_fg_dice={"V1": 0.93, "V2": 0.92}, preferred_checkpoint="/drive/runs/v1/best.pt")
    r = _verify(p, checkpoint_path="/drive/runs/v1/best.pt", checkpoint={"run_id": "v1"}, expected_model="V1",
                expected_val=None)
    assert r.is_compatible, r.violations
