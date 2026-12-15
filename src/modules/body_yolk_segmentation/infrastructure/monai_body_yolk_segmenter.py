"""Inference adapter: trained Model 1 checkpoint -> masks at the original resolution."""

from __future__ import annotations

from typing import Any, Optional

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from src.modules.body_yolk_segmentation.application.dtos.segmentation_result import SegmentationResult
from src.modules.body_yolk_segmentation.application.dtos.training_config import TrainingConfig
from src.modules.body_yolk_segmentation.application.interfaces.body_yolk_segmenter import IBodyYolkSegmenter
from src.modules.body_yolk_segmentation.domain.entities.body_yolk_segmentation_error import (
    BodyYolkSegmentationError,
)
from src.modules.body_yolk_segmentation.domain.entities.padding_plan import PaddingPlan
from src.modules.body_yolk_segmentation.domain.entities.segmentation_class import SegmentationClass
from src.modules.body_yolk_segmentation.infrastructure.monai_unet_factory import MonaiUNetFactory


class MonaiBodyYolkSegmenter(IBodyYolkSegmenter):
    """Reproduces the evaluation preprocessing exactly (train-split normalisation,
    symmetric zero padding in normalised space), runs the U-Net, takes the arg-max
    and crops the padding away, so every output is H x W of the input image.

    Inputs must be 8-bit (0-255) like the training data. Images from other
    microscopes may need a documented conversion to 8-bit first; performance on
    them is unknown until externally validated.
    """

    def __init__(self, model: torch.nn.Module, config: TrainingConfig,
                 device: Optional[torch.device] = None, metadata: Optional[dict] = None) -> None:
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device).eval()
        self.config = config
        self.metadata = dict(metadata or {})

    @classmethod
    def from_checkpoint(cls, path: str, device: Optional[torch.device] = None) -> "MonaiBodyYolkSegmenter":
        state = torch.load(path, map_location="cpu", weights_only=True)
        config = TrainingConfig.from_dict(state["config"])
        model = MonaiUNetFactory().build_model(config)
        model.load_state_dict(state["model"])
        meta = {k: state[k] for k in ("epoch", "selection_metric", "val_metrics", "config_fingerprint",
                                      "dataset_version", "split_version", "source_revision", "run_id") if k in state}
        meta["checkpoint"] = path
        return cls(model, config, device, meta)

    @staticmethod
    def to_grayscale(image: Any) -> np.ndarray:
        arr = np.asarray(image)
        if arr.dtype != np.uint8:
            raise BodyYolkSegmentationError(f"expected an 8-bit image (uint8), got {arr.dtype}")
        if arr.ndim == 3 and arr.shape[2] == 3:
            return np.asarray(Image.fromarray(arr).convert("L"))  # ITU-R BT.601, as in training
        if arr.ndim == 2:
            return arr
        raise BodyYolkSegmentationError(f"expected (H, W) or (H, W, 3), got {arr.shape}")

    def preprocess(self, gray: np.ndarray) -> torch.Tensor:
        """(H, W) uint8 -> (1, 1, H_pad, W_pad) float32, identical to the evaluation transforms."""
        plan = PaddingPlan.for_shape(gray.shape[0], gray.shape[1], self.config.pad_divisor)
        x = torch.from_numpy(gray.astype(np.float32))
        x = (x - self.config.norm_mean) / self.config.norm_std
        x = F.pad(x[None, None], (plan.left, plan.right, plan.top, plan.bottom), mode="constant", value=0.0)
        return x

    @torch.no_grad()
    def segment(self, image: Any, return_probabilities: bool = False) -> SegmentationResult:
        gray = self.to_grayscale(image)
        h, w = gray.shape
        plan = PaddingPlan.for_shape(h, w, self.config.pad_divisor)
        logits = self.model(self.preprocess(gray).to(self.device)).float()
        rs, cs = plan.crop_slices()
        logits = logits[0, :, rs, cs]
        label = logits.argmax(dim=0).to(torch.uint8).cpu().numpy()
        probs = torch.softmax(logits, dim=0).cpu().numpy().astype(np.float32) if return_probabilities else None
        return SegmentationResult(
            label_map=label,
            whole_body_mask=label > int(SegmentationClass.BACKGROUND),
            yolk_mask=label == int(SegmentationClass.YOLK),
            height=h, width=w, probabilities=probs, metadata=dict(self.metadata),
        )
