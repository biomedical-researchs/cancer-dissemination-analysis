"""Use case: confirm that a checkpoint is exactly the validated, pinned Model 1 artifact."""

from __future__ import annotations

from typing import List, Mapping, Optional

from src.modules.body_yolk_segmentation.application.dtos.compatibility_report import CompatibilityReport
from src.modules.body_yolk_segmentation.application.dtos.model_artifact_spec import ModelArtifactSpec
from src.modules.body_yolk_segmentation.application.dtos.training_config import TrainingConfig


class VerifyModelArtifactUseCase:
    """Compares the checkpoint's hash and metadata, ``preferred_checkpoint.json`` and, when
    present, ``evaluation_summary.json`` with the pinned specification.

    Nothing is loaded or modified here; the caller passes what it read.
    """

    def execute(self, spec: ModelArtifactSpec, *, checkpoint_sha256: str, checkpoint: Mapping,
                preferred: Mapping, evaluation_summary: Optional[Mapping] = None) -> CompatibilityReport:
        checked: List[str] = []
        violations: List[str] = []

        def check(name: str, ok: bool, message: str) -> None:
            checked.append(name)
            if not ok:
                violations.append(message)

        check("checkpoint_sha256", checkpoint_sha256 == spec.checkpoint_sha256,
              f"best.pt sha256 {checkpoint_sha256} != pinned {spec.checkpoint_sha256}")
        check("preferred_model", preferred.get("preferred_model") == spec.preferred_model,
              f"preferred_checkpoint.json names {preferred.get('preferred_model')!r}, expected {spec.preferred_model!r}")
        check("preferred_sha256", preferred.get("preferred_checkpoint_sha256") == spec.checkpoint_sha256,
              "preferred_checkpoint.json locks another checkpoint "
              f"({preferred.get('preferred_checkpoint_sha256')}) than the pinned one")
        for key, want in (("run_id", spec.run_id), ("model_version", spec.model_version),
                          ("config_fingerprint", spec.config_fingerprint), ("selection_metric", spec.selection_metric)):
            check(key, checkpoint.get(key) == want, f"checkpoint {key} {checkpoint.get(key)!r} != {want!r}")
        check("epoch", checkpoint.get("epoch") == spec.epoch, f"checkpoint epoch {checkpoint.get('epoch')!r} != {spec.epoch}")
        check("test_split_unused", checkpoint.get("test_split_used", False) is False,
              "checkpoint records that the test split was used for training or selection")

        cfg = checkpoint.get("config") or {}
        for key in ("norm_mean", "norm_std"):
            got = cfg.get(key)
            check(key, isinstance(got, (int, float)) and abs(float(got) - getattr(spec, key)) <= 1e-9,
                  f"preprocessing changed: config {key} {got!r} != validated {getattr(spec, key)}")
        for key in ("pad_divisor", "in_channels", "out_channels"):
            check(key, cfg.get(key) == getattr(spec, key),
                  f"config {key} {cfg.get(key)!r} != validated {getattr(spec, key)}")
        try:
            fingerprint = TrainingConfig.from_dict(dict(cfg)).fingerprint()
        except Exception as exc:  # malformed config -> report, do not crash
            fingerprint = f"<invalid config: {exc}>"
        check("config_consistent", fingerprint == checkpoint.get("config_fingerprint"),
              "stored config does not match its recorded fingerprint (edited checkpoint?)")

        if evaluation_summary is not None:
            model = evaluation_summary.get("model") or {}
            check("evaluation_sha256", model.get("checkpoint_sha256") == spec.checkpoint_sha256,
                  f"evaluation_summary.json evaluated another checkpoint ({model.get('checkpoint_sha256')})")
            check("evaluation_preferred_model", model.get("preferred_model") == spec.preferred_model,
                  f"evaluation_summary.json evaluated {model.get('preferred_model')!r}")
            check("evaluation_not_pipeline_test", evaluation_summary.get("pipeline_test") in (False, None),
                  "evaluation_summary.json comes from a pipeline test, not from the real evaluation")
        return CompatibilityReport(checked, violations)
