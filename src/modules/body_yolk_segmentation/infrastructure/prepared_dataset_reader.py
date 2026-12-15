"""Reads the prepared, versioned Model 1 dataset (notebook 03 output)."""

from __future__ import annotations

import csv
import hashlib
import os
from typing import Dict, Iterable, List

import numpy as np
from PIL import Image

from src.modules.body_yolk_segmentation.application.dtos.near_duplicate_pair import NearDuplicatePair
from src.modules.body_yolk_segmentation.application.dtos.split_sample import SplitSample
from src.modules.body_yolk_segmentation.domain.entities.body_yolk_segmentation_error import (
    BodyYolkSegmentationError,
)


class PreparedDatasetReader:
    """Access to ``<root>/manifest.csv``, ``splits/*.csv``, ``duplicates.csv`` and the PNG pairs."""

    def __init__(self, root: str) -> None:
        if not os.path.isfile(os.path.join(root, "manifest.csv")):
            raise BodyYolkSegmentationError(f"not a prepared dataset (manifest.csv missing): {root}")
        self.root = root

    @staticmethod
    def read_csv(path: str) -> List[Dict[str, str]]:
        with open(path, newline="", encoding="utf-8") as f:
            return [dict(r) for r in csv.DictReader(f)]

    @staticmethod
    def sha256_file(path: str) -> str:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                h.update(block)
        return h.hexdigest()

    def manifest(self) -> List[Dict[str, str]]:
        return self.read_csv(os.path.join(self.root, "manifest.csv"))

    @staticmethod
    def to_split_samples(rows: Iterable[Dict[str, str]]) -> List[SplitSample]:
        keys = ("group_id", "fish_key", "experiment", "date_iso", "source_image_sha256", "image_sha256", "mask_sha256")
        return [SplitSample(stem=r["stem"], split=r["split"], **{k: (r.get(k) or "").strip() for k in keys})
                for r in rows]

    def near_duplicate_pairs(self, decisions: Dict[frozenset, str]) -> List[NearDuplicatePair]:
        path = os.path.join(self.root, "duplicates.csv")
        if not os.path.isfile(path):
            raise BodyYolkSegmentationError(f"duplicates.csv missing in {self.root}")

        def as_float(v: str) -> float:
            try:
                return float(v)
            except (TypeError, ValueError):
                return float("nan")

        return [NearDuplicatePair(a=r["a"], b=r["b"], verdict=r["verdict"].strip(),
                                  cross_group=str(r.get("cross_group", "")).strip().lower() == "true",
                                  ncc_fish_region=as_float(r.get("ncc_fish_region")),
                                  mask_iou=as_float(r.get("mask_iou")),
                                  decision=decisions.get(frozenset((r["a"], r["b"])), ""))
                for r in self.read_csv(path)]

    def load_samples(self, rows: Iterable[Dict[str, str]], verify_checksums: bool = True) -> List[dict]:
        """Load image / mask PNGs into memory as writable (1, H, W) uint8 arrays (MONAI channel-first)."""
        out = []
        for r in rows:
            img_path, mask_path = os.path.join(self.root, r["image"]), os.path.join(self.root, r["mask"])
            if verify_checksums:
                if self.sha256_file(img_path) != r["image_sha256"]:
                    raise BodyYolkSegmentationError(f"image checksum mismatch: {r['stem']}")
                if self.sha256_file(mask_path) != r["mask_sha256"]:
                    raise BodyYolkSegmentationError(f"mask checksum mismatch: {r['stem']}")
            # np.array (not np.asarray) copies the pixels: arrays exported by Pillow are read-only, and
            # torch.as_tensor in the MONAI transforms warns "The given NumPy array is not writable".
            with Image.open(img_path) as im:
                if im.mode != "L":
                    raise BodyYolkSegmentationError(f"image is not 8-bit grayscale: {r['stem']} ({im.mode})")
                image = np.array(im, dtype=np.uint8)
            with Image.open(mask_path) as im:
                mask = np.array(im, dtype=np.uint8)
            h, w = int(r["height"]), int(r["width"])
            if image.shape != (h, w) or mask.shape != (h, w):
                raise BodyYolkSegmentationError(f"shape mismatch for {r['stem']}: {image.shape} {mask.shape} vs {(h, w)}")
            if mask.max() > 2:
                raise BodyYolkSegmentationError(f"unexpected mask values in {r['stem']}")
            out.append({"stem": r["stem"], "image": image[None], "label": mask[None], "height": h, "width": w})
        return out
