"""Loads the deployed Model 1 only after proving it is the pinned, validated checkpoint."""

from __future__ import annotations

import hashlib
import io
import json
import logging
import os
from typing import Optional, Tuple

import torch

from src.modules.body_yolk_segmentation.application.dtos.compatibility_report import CompatibilityReport
from src.modules.body_yolk_segmentation.application.dtos.model_artifact_spec import ModelArtifactSpec
from src.modules.body_yolk_segmentation.application.dtos.training_config import TrainingConfig
from src.modules.body_yolk_segmentation.application.use_cases.verify_model_artifact import VerifyModelArtifactUseCase
from src.modules.body_yolk_segmentation.infrastructure.monai_body_yolk_segmenter import MonaiBodyYolkSegmenter
from src.modules.body_yolk_segmentation.infrastructure.monai_unet_factory import MonaiUNetFactory
from src.shared.contracts.model_provenance import ModelProvenance
from src.shared.exceptions import ModelArtifactError

logger = logging.getLogger("cancer_dissemination_analysis.body_yolk_segmentation")


class VerifiedCheckpointLoader:
    """Model directory -> (inference adapter, provenance, verification report).

    The directory holds ``best.pt`` and ``preferred_checkpoint.json`` and, optionally,
    ``evaluation_summary.json``. The checkpoint is read once into memory, hashed,
    and deserialised from those same bytes (``weights_only=True``), so the hashed
    and the loaded bytes cannot differ. Nothing in the directory is written.

    The network is built and loaded exactly like ``MonaiBodyYolkSegmenter.from_checkpoint``
    (strict state-dict load); preprocessing and inference are that unchanged adapter.
    """

    CHECKPOINT = "best.pt"
    PREFERRED = "preferred_checkpoint.json"
    EVALUATION = "evaluation_summary.json"

    def __init__(self, spec: ModelArtifactSpec) -> None:
        self._spec = spec

    def resolve_device(self, device: str) -> torch.device:
        kind = str(device).split(":", 1)[0]
        if kind not in self._spec.allowed_devices:
            raise ModelArtifactError(f"device {device!r} is not supported; validated devices: "
                                     f"{', '.join(self._spec.allowed_devices)} (use 'cpu' on macOS)")
        if kind == "cuda" and not torch.cuda.is_available():
            raise ModelArtifactError("device 'cuda' requested but no CUDA GPU is available; use 'cpu'")
        return torch.device(device)

    @staticmethod
    def _read_json(path: str) -> dict:
        try:
            with open(path, encoding="utf-8") as fh:
                return json.load(fh)
        except (OSError, json.JSONDecodeError) as exc:
            raise ModelArtifactError(f"cannot read {path}: {exc}") from exc

    def load(self, model_dir: str, device: str = "cpu"
             ) -> Tuple[MonaiBodyYolkSegmenter, ModelProvenance, CompatibilityReport]:
        torch_device = self.resolve_device(device)
        ckpt_path = os.path.join(model_dir, self.CHECKPOINT)
        preferred_path = os.path.join(model_dir, self.PREFERRED)
        evaluation_path = os.path.join(model_dir, self.EVALUATION)
        for path in (ckpt_path, preferred_path):
            if not os.path.isfile(path):
                raise ModelArtifactError(f"required model file missing: {path}")

        with open(ckpt_path, "rb") as fh:
            data = fh.read()
        sha = hashlib.sha256(data).hexdigest()
        if sha != self._spec.checkpoint_sha256:   # refuse before deserialising an unknown file
            raise ModelArtifactError(f"{ckpt_path}: sha256 {sha} != pinned {self._spec.checkpoint_sha256}; "
                                     "this is not the validated Model 1 checkpoint")
        try:
            state = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
        except Exception as exc:
            raise ModelArtifactError(f"{ckpt_path}: cannot deserialise checkpoint ({exc})") from exc
        if not isinstance(state, dict) or "model" not in state or "config" not in state:
            raise ModelArtifactError(f"{ckpt_path}: not a Model 1 checkpoint (missing 'model' / 'config')")

        evaluation: Optional[dict] = self._read_json(evaluation_path) if os.path.isfile(evaluation_path) else None
        meta = {k: v for k, v in state.items() if k not in ("model", "optimizer", "scheduler", "rng_state")}
        report = VerifyModelArtifactUseCase().execute(
            self._spec, checkpoint_sha256=sha, checkpoint=meta, preferred=self._read_json(preferred_path),
            evaluation_summary=evaluation)
        if not report.is_compatible:
            raise ModelArtifactError("Model 1 artifact verification failed:\n  - " + "\n  - ".join(report.violations))
        if evaluation is None:
            logger.warning("%s not found: the held-out test evaluation is not cross-checked (checkpoint hash and "
                           "selection file were verified)", evaluation_path)

        config = TrainingConfig.from_dict(state["config"])
        model = MonaiUNetFactory().build_model(config)
        try:
            model.load_state_dict(state["model"], strict=True)
        except RuntimeError as exc:
            raise ModelArtifactError(f"weights do not fit the recorded architecture: {exc}") from exc
        keys = ("epoch", "selection_metric", "val_metrics", "config_fingerprint", "dataset_version",
                "split_version", "source_revision", "run_id")
        adapter_meta = {k: state[k] for k in keys if k in state}
        adapter_meta["checkpoint"] = ckpt_path
        segmenter = MonaiBodyYolkSegmenter(model, config, torch_device, adapter_meta)

        provenance = ModelProvenance(
            model_name=self._spec.model_name, model_version=self._spec.model_version, checkpoint_sha256=sha,
            run_id=str(state.get("run_id")), device=str(torch_device),
            details={"epoch": str(state.get("epoch")), "source_revision": str(state.get("source_revision", "")),
                     "split_version": str(state.get("split_version", "")),
                     "evaluation_summary_verified": "yes" if evaluation is not None else "missing",
                     "preprocessing": f"BT.601 gray, (x - {config.norm_mean}) / {config.norm_std}, "
                                      f"symmetric zero pad to /{config.pad_divisor}, fp32, arg-max, no post-processing"})
        logger.info("Model 1 verified: %s %s (sha256 %s..., epoch %s) on %s", self._spec.model_name,
                    self._spec.model_version, sha[:12], state.get("epoch"), torch_device)
        return segmenter, provenance, report
