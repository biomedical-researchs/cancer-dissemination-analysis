"""MONAI 2D U-Net brightfield segmenter loading `shared/models/model1_best.pt`.

Why each preprocessing and postprocessing step exists:
    Model 1 was trained on lateral brightfield zebrafish images resized into a
    `(256, 1024)` box while keeping the fish's true aspect ratio:
        1. Rotated dark corner wedges (`<= 2`) are filled with the brightfield
           background median so artificial black corners do not look like tissue.
        2. Letterbox padding uses the median border intensity (ignoring dark
           pixels `<= 5`) so the padded canvas blends smoothly with the image.
        3. Robust `p1-p99` normalization scales intensities to `[0, 1]` matching
           the saved checkpoint's `per_image_robust_p1_p99_clip_0_1` setting.
        4. 2x Test-Time Augmentation (original + horizontal flip) averages both
           softmax predictions so head-left and head-right fish perform equally.
        5. Pixel-center exact unletterboxing maps the mask back to native `(H, W)`
           with zero half-pixel drift.
        6. Largest connected component cleanup removes corner scale bars and
           dust outside the fish, and keeps only the true yolk sac inside the body.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
from scipy import ndimage

from src.shared.domain.models import AnatomyMask
from src.shared.interfaces.anatomy_segmenter import AnatomySegmenterInterface

# The single local Model 1 checkpoint: `<repo>/shared/models/model1_best.pt`.
DEFAULT_MODEL1_CHECKPOINT = (
    Path(__file__).resolve().parents[4] / "shared" / "models" / "model1_best.pt"
)


class MonaiAnatomySegmenter(AnatomySegmenterInterface):
    """Segment zebrafish `body_mask` and `yolk_mask` using local Model 1 weights.

    The model loads lazily on the first `segment(...)` call and is reused after
    that, so one instance can serve many fish.
    """

    DEFAULT_TARGET_HW: tuple[int, int] = (256, 1024)
    DEFAULT_MODEL_KWARGS: dict[str, Any] = {
        "spatial_dims": 2,
        "in_channels": 1,
        "out_channels": 3,
        "channels": (32, 64, 128, 256, 512),
        "strides": (2, 2, 2, 2),
        "num_res_units": 2,
        "norm": "INSTANCE",
        "dropout": 0.1,
    }

    def __init__(
        self,
        checkpoint_path: Path | str = DEFAULT_MODEL1_CHECKPOINT,
        device: str | None = None,
    ) -> None:
        self._checkpoint_path = Path(checkpoint_path)
        self._requested_device = device
        self._model: Any = None
        self._device: Any = None
        self._target_h, self._target_w = self.DEFAULT_TARGET_HW
        self._p_low: float = 1.0
        self._p_high: float = 99.0
        self._norm_eps: float = 1e-4

    @staticmethod
    def _select_device(torch_module: Any, requested: str | None) -> Any:
        """Auto-detect `cuda`, `mps`, or `cpu` for local PyTorch inference."""
        if requested:
            return torch_module.device(requested)
        if torch_module.cuda.is_available():
            return torch_module.device("cuda")
        mps_backend = getattr(torch_module.backends, "mps", None)
        if mps_backend is not None and mps_backend.is_available():
            return torch_module.device("mps")
        return torch_module.device("cpu")

    def _ensure_loaded(self) -> None:
        """Load the checkpoint configuration and U-Net weights once on demand."""
        if self._model is not None:
            return

        if not self._checkpoint_path.is_file():
            raise FileNotFoundError(
                f"Model 1 checkpoint not found at '{self._checkpoint_path}'."
            )

        import torch
        from monai.networks.nets import UNet

        device = self._select_device(torch, self._requested_device)
        ckpt = torch.load(
            str(self._checkpoint_path),
            map_location=device,
            weights_only=False,
        )

        if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
            model_kwargs = dict(ckpt.get("model_kwargs", self.DEFAULT_MODEL_KWARGS))
            target_hw = ckpt.get("target_hw", list(self.DEFAULT_TARGET_HW))
            norm_cfg = ckpt.get("normalization", {})
            state_dict = ckpt["model_state_dict"]
        else:
            model_kwargs = dict(self.DEFAULT_MODEL_KWARGS)
            target_hw = list(self.DEFAULT_TARGET_HW)
            norm_cfg = {}
            state_dict = ckpt

        self._target_h = int(target_hw[0])
        self._target_w = int(target_hw[1])
        self._p_low = float(norm_cfg.get("p_low", 1.0))
        self._p_high = float(norm_cfg.get("p_high", 99.0))
        self._norm_eps = float(norm_cfg.get("eps", 1e-4))

        model = UNet(**model_kwargs).to(device)
        model.load_state_dict(state_dict)
        model.eval()

        self._device = device
        self._model = model

    @staticmethod
    def compute_border_median(image: np.ndarray, strip_px: int = 6) -> float:
        """Find median border brightness while ignoring dark padding (`<= 5`)."""
        h, w = image.shape[:2]
        s = max(1, min(strip_px, h // 4, w // 4))
        border_pixels = np.concatenate(
            [
                image[:s, :].ravel(),
                image[-s:, :].ravel(),
                image[s:-s, :s].ravel(),
                image[s:-s, -s:].ravel(),
            ]
        )
        dark_cutoff = (
            5.0
            if image.dtype == np.uint8 or float(image.max()) > 1.5
            else (5.0 / 255.0)
        )
        valid = border_pixels[border_pixels > dark_cutoff]
        if valid.size > 0:
            return float(np.median(valid))
        return float(np.median(border_pixels))

    @classmethod
    def clean_dark_border_wedges(cls, brightfield: np.ndarray) -> np.ndarray:
        """Fill rotated pure-black (`<= 2`) corner wedges with border median."""
        cleaned = brightfield.copy()
        very_dark = cleaned <= 2
        if not np.any(very_dark):
            return cleaned

        labeled, _ = ndimage.label(very_dark)
        border_labels = (
            set(
                np.unique(
                    np.concatenate(
                        [
                            labeled[0, :],
                            labeled[-1, :],
                            labeled[:, 0],
                            labeled[:, -1],
                        ]
                    )
                )
            )
            - {0}
        )
        if border_labels:
            wedge_mask = np.isin(labeled, list(border_labels))
            if float(wedge_mask.mean()) < 0.06:
                med = cls.compute_border_median(cleaned)
                fill_val = int(round(med)) if cleaned.dtype == np.uint8 else med
                cleaned[wedge_mask] = fill_val
        return cleaned

    @classmethod
    def letterbox_to_target(
        cls,
        image: np.ndarray,
        target_h: int,
        target_w: int,
    ) -> tuple[np.ndarray, dict[str, int]]:
        """Resize keeping aspect ratio and pad with border median to `(target_h, target_w)`."""
        orig_h, orig_w = image.shape[:2]
        scale = min(float(target_h) / float(orig_h), float(target_w) / float(orig_w))
        new_h = min(target_h, max(1, int(round(orig_h * scale))))
        new_w = min(target_w, max(1, int(round(orig_w * scale))))

        if new_h == orig_h and new_w == orig_w:
            resized = image.copy()
        else:
            interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
            resized = cv2.resize(image, (new_w, new_h), interpolation=interp)

        pad_val = cls.compute_border_median(image)
        pad_top = (target_h - new_h) // 2
        pad_bottom = target_h - new_h - pad_top
        pad_left = (target_w - new_w) // 2
        pad_right = target_w - new_w - pad_left

        fill_value = int(round(pad_val)) if image.dtype == np.uint8 else float(pad_val)
        padded = cv2.copyMakeBorder(
            resized,
            pad_top,
            pad_bottom,
            pad_left,
            pad_right,
            borderType=cv2.BORDER_CONSTANT,
            value=fill_value,
        )
        meta = {
            "orig_h": int(orig_h),
            "orig_w": int(orig_w),
            "new_h": int(new_h),
            "new_w": int(new_w),
            "pad_top": int(pad_top),
            "pad_left": int(pad_left),
        }
        return padded, meta

    def normalize_p1_p99(self, image: np.ndarray) -> np.ndarray:
        """Scale brightfield intensities robustly between `p1` and `p99` into `[0, 1]`."""
        if image.dtype == np.uint8 or float(image.max()) > 1.5:
            img01 = image.astype(np.float32) / 255.0
        else:
            img01 = image.astype(np.float32)

        p_low_val, p_high_val = np.percentile(img01, [self._p_low, self._p_high])
        denom = max(float(p_high_val - p_low_val), self._norm_eps)
        scaled = np.clip((img01 - float(p_low_val)) / denom, 0.0, 1.0)
        return scaled.astype(np.float32)

    def _predict_2x_tta(self, norm_letterboxed: np.ndarray) -> np.ndarray:
        """Run original + horizontal-flip forward passes and average softmax probabilities."""
        import torch

        x_orig = torch.from_numpy(norm_letterboxed[None, None, :, :]).to(self._device)
        x_flip = torch.flip(x_orig, dims=[3])
        batch = torch.cat([x_orig, x_flip], dim=0)

        with torch.no_grad():
            logits = self._model(batch)
            probs = torch.softmax(logits, dim=1)

        probs_orig = probs[0]
        probs_unflipped = torch.flip(probs[1], dims=[2])
        avg_probs = 0.5 * (probs_orig + probs_unflipped)
        return avg_probs.float().cpu().numpy()

    @staticmethod
    def resize_mask_pixel_center_exact(
        mask: np.ndarray,
        dst_h: int,
        dst_w: int,
    ) -> np.ndarray:
        """Resize a discrete label mask using exact pixel-center coordinate mapping."""
        src_h, src_w = mask.shape[:2]
        if src_h == dst_h and src_w == dst_w:
            return mask.copy()

        yi = np.clip(
            np.floor(
                (np.arange(dst_h, dtype=np.float64) + 0.5) * (src_h / float(dst_h))
            ).astype(np.int64),
            0,
            src_h - 1,
        )
        xi = np.clip(
            np.floor(
                (np.arange(dst_w, dtype=np.float64) + 0.5) * (src_w / float(dst_w))
            ).astype(np.int64),
            0,
            src_w - 1,
        )
        return mask[yi[:, None], xi[None, :]].astype(mask.dtype)

    @classmethod
    def unletterbox_prediction(
        cls,
        probs_3hw: np.ndarray,
        meta: dict[str, int],
    ) -> np.ndarray:
        """Remove letterbox padding and map predicted classes back to native `(H, W)`."""
        pt, pl = meta["pad_top"], meta["pad_left"]
        nh, nw = meta["new_h"], meta["new_w"]
        oh, ow = meta["orig_h"], meta["orig_w"]

        pred_lb = np.argmax(probs_3hw, axis=0).astype(np.uint8)
        cropped = pred_lb[pt : pt + nh, pl : pl + nw]
        return cls.resize_mask_pixel_center_exact(cropped, oh, ow)

    @staticmethod
    def _largest_component(binary_mask: np.ndarray) -> np.ndarray:
        """Keep only the single largest 8-connected foreground region."""
        if not np.any(binary_mask):
            return np.zeros_like(binary_mask, dtype=bool)
        structure = np.ones((3, 3), dtype=np.int32)
        labeled, num_features = ndimage.label(binary_mask, structure=structure)
        if num_features == 0:
            return np.zeros_like(binary_mask, dtype=bool)
        counts = np.bincount(labeled.ravel())
        counts[0] = 0
        largest_id = int(np.argmax(counts))
        return (labeled == largest_id).astype(bool)

    @classmethod
    def postprocess_anatomy(cls, raw_class_mask: np.ndarray) -> AnatomyMask:
        """Keep largest whole fish, fill internal holes, and isolate largest yolk inside it."""
        whole_raw = raw_class_mask > 0
        if not np.any(whole_raw):
            empty = np.zeros_like(raw_class_mask, dtype=bool)
            return AnatomyMask(body_mask=empty, yolk_mask=empty.copy())

        whole_largest = cls._largest_component(whole_raw)
        whole_clean = ndimage.binary_fill_holes(whole_largest).astype(bool)

        yolk_candidates = (raw_class_mask == 2) & whole_clean
        if np.any(yolk_candidates):
            yolk_largest = cls._largest_component(yolk_candidates)
            yolk_clean = (
                ndimage.binary_fill_holes(yolk_largest).astype(bool) & whole_clean
            )
        else:
            yolk_clean = np.zeros_like(whole_clean, dtype=bool)

        # Class 1 in Model 1 is body excluding yolk; union(body, yolk) == whole_fish_mask.
        body_clean = whole_clean & (~yolk_clean)
        return AnatomyMask(body_mask=body_clean, yolk_mask=yolk_clean)

    def segment(self, brightfield: np.ndarray) -> AnatomyMask:
        """Segment zebrafish body and yolk masks from a 2D brightfield image."""
        bf = np.asarray(brightfield)
        if bf.ndim != 2 or bf.size == 0:
            raise ValueError(
                f"Expected a non-empty 2D brightfield image, got shape {bf.shape}."
            )

        self._ensure_loaded()
        bf_clean = self.clean_dark_border_wedges(bf)
        bf_lb, meta = self.letterbox_to_target(
            bf_clean, target_h=self._target_h, target_w=self._target_w
        )
        bf_norm = self.normalize_p1_p99(bf_lb)
        probs = self._predict_2x_tta(bf_norm)
        raw_mask = self.unletterbox_prediction(probs, meta)
        return self.postprocess_anatomy(raw_mask)
