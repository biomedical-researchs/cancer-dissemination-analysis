"""Checks that the checkpoint about to be tested is exactly the one locked by model selection."""

from __future__ import annotations

import math
import os
from typing import List, Mapping, Optional

from src.modules.body_yolk_segmentation.application.dtos.compatibility_report import CompatibilityReport
from src.modules.body_yolk_segmentation.application.use_cases.compare_paired_models import (
    ComparePairedModelsUseCase,
)


class VerifyLockedSelectionUseCase:
    """Compares ``preferred_checkpoint.json`` (written by notebook 05) with the checkpoint file.

    Violations (nothing is modified):
        * preferred model is not V1 / V2, or not the expected one;
        * the checkpoint path or its SHA-256 differs from the locked one;
        * the checkpoint belongs to another run than the preferred model's run;
        * the recorded decision does not follow from the recorded validation
          values and the decision rule (``V2 > V1 + min_improvement``);
        * recorded validation values differ from the expected ones;
        * the checkpoint records test-split use or another selection metric.
    """

    def execute(self, preferred: Mapping, *, checkpoint_path: str, checkpoint_sha256: str, checkpoint: Mapping,
                base_run_id: str, candidate_run_id: str, min_improvement: float = 0.0,
                expected_model: Optional[str] = None, expected_val: Optional[Mapping[str, Mapping[str, float]]] = None,
                tolerance: float = 1e-5) -> CompatibilityReport:
        checked: List[str] = []
        violations: List[str] = []

        def check(name: str, ok: bool, message: str) -> None:
            checked.append(name)
            if not ok:
                violations.append(message)

        model = preferred.get("preferred_model")
        check("preferred_model", model in ("V1", "V2"), f"preferred_model {model!r} is not V1 or V2")
        if expected_model is not None:
            check("expected_model", model == expected_model, f"preferred_model {model!r} != expected {expected_model!r}")
        locked_path = str(preferred.get("preferred_checkpoint", ""))
        check("checkpoint_path", os.path.normpath(locked_path) == os.path.normpath(checkpoint_path),
              f"checkpoint path {checkpoint_path} != locked {locked_path}")
        check("checkpoint_sha256", preferred.get("preferred_checkpoint_sha256") == checkpoint_sha256,
              f"checkpoint sha256 {checkpoint_sha256} != locked {preferred.get('preferred_checkpoint_sha256')}")
        want_run = candidate_run_id if model == "V2" else base_run_id
        check("run_id", checkpoint.get("run_id") == want_run,
              f"checkpoint run_id {checkpoint.get('run_id')!r} != {want_run!r} (preferred {model})")
        fg = preferred.get("val_fg_dice") or {}
        v1, v2 = fg.get("V1", math.nan), fg.get("V2", math.nan)
        rule_says = "V2" if ComparePairedModelsUseCase.prefer_candidate(v1, v2, min_improvement) else "V1"
        check("decision_rule", rule_says == model,
              f"recorded val fg Dice V1 {v1} / V2 {v2} with min_improvement {min_improvement} implies {rule_says}, "
              f"but {model} is recorded")
        for metric, per_model in (expected_val or {}).items():
            recorded = preferred.get(metric) or {}
            for m, want in per_model.items():
                got = recorded.get(m, math.nan)
                check(f"{metric}_{m}", abs(float(got) - float(want)) <= tolerance,
                      f"recorded {metric} {m} {got} != expected {want}")
        check("test_split_unused", checkpoint.get("test_split_used", False) is False,
              "checkpoint records that the test split was used")
        check("selection_metric", checkpoint.get("selection_metric", "val_fg_dice") == "val_fg_dice",
              f"selection metric {checkpoint.get('selection_metric')!r} != 'val_fg_dice'")
        return CompatibilityReport(checked, violations)
