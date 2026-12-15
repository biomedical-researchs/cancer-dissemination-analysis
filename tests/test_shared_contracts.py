"""Shared inter-module contracts (standard library only; runs in CI)."""

import pytest

from src.shared.contracts.anatomical_label import AnatomicalLabel
from src.shared.contracts.anatomical_segmentation import AnatomicalSegmentation
from src.shared.contracts.model_provenance import ModelProvenance
from src.shared.contracts.quality_warning import QualityWarning
from src.shared.exceptions import AppBaseError, ContractViolationError, InvalidImageError, ModelArtifactError
from tests.fakes import Grid

SHA = "6ee00f337b5732053162206e860027526a8ff9cffd5b8520885a85bc58fb27c8"


def provenance(**kw):
    args = dict(model_name="body_yolk_segmentation", model_version="v2", checkpoint_sha256=SHA, run_id="r", device="cpu")
    args.update(kw)
    return ModelProvenance(**args)


def segmentation(label_rows, **kw):
    label = Grid(label_rows)
    args = dict(source="x.bmp", label_map=label, whole_body_mask=label > 0, yolk_mask=label == 2,
                body_excluding_yolk_mask=label == 1, height=len(label_rows), width=len(label_rows[0]),
                provenance=provenance())
    args.update(kw)
    return AnatomicalSegmentation(**args)


def test_exceptions_share_the_base():
    for cls in (InvalidImageError, ModelArtifactError, ContractViolationError):
        assert issubclass(cls, AppBaseError)


def test_label_values_match_model1_classes():
    assert [int(v) for v in AnatomicalLabel] == [0, 1, 2]


def test_provenance_requires_a_full_sha256():
    assert provenance().checkpoint_sha256 == SHA
    for bad in ("", SHA[:-1], SHA.upper(), "z" * 64):
        with pytest.raises(ContractViolationError):
            provenance(checkpoint_sha256=bad)


def test_quality_warning_severity_is_closed_set():
    assert QualityWarning("X", "critical", "m").severity == "critical"
    with pytest.raises(ContractViolationError):
        QualityWarning("X", "fatal", "m")
    with pytest.raises(ContractViolationError):
        QualityWarning("", "info", "m")


def test_segmentation_accepts_consistent_shapes_and_reports_critical():
    seg = segmentation([[0, 1, 2], [0, 1, 1]], warnings=(QualityWarning("A", "info", "m"),))
    assert not seg.has_critical_warning and seg.warning_codes() == ("A",)
    seg = segmentation([[0, 0]], warnings=(QualityWarning("WHOLE_BODY_EMPTY", "critical", "m"),))
    assert seg.has_critical_warning


def test_segmentation_rejects_masks_of_another_size():
    with pytest.raises(ContractViolationError, match="yolk_mask"):
        segmentation([[0, 1], [2, 0]], yolk_mask=Grid([[0, 1]]))
    with pytest.raises(ContractViolationError):
        segmentation([[0, 1]], height=2)
    with pytest.raises(ContractViolationError):
        segmentation([[0, 1]], warnings=("not a warning",))
